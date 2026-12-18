"""Trace a real local open-weight agent (Qwen2.5-3B-Instruct via llama.cpp) with Sentry Agent Tracing.

The agent reconciles invoices.csv against bank_ledger.csv inside the deterministic sandbox from
eval_harness.py and is scored by that harness's state-diff verifier.

  v1 (before): tools list_files, read_file, reconcile, write_file. Short prompt.
  v2 (after):  adds the save_report tool (writes the exact JSON returned by reconcile) and a prompt
               that tells the agent to read policy.md and use save_report.

Every episode is one Sentry trace:
  eval.run
    invoke_agent reconcile-agent          gen_ai.invoke_agent
      chat qwen2.5-3b-instruct            gen_ai.chat          (real token usage, real latency)
      execute_tool <tool>                 gen_ai.execute_tool  (arguments + result)
    eval.verify                           rubric checks, score, policy violations

Usage:
  python llm_agent_eval.py --agent v1 --episodes 5 --label llm-before
  SENTRY_DSN=... python llm_agent_eval.py --agent v2 --episodes 5 --label llm-after
Without SENTRY_DSN the spans are captured locally and written to out/spans-<label>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
import uuid
from typing import Any, Dict, List

import sentry_sdk

from eval_harness import SAMPLE_FILES, SandboxWorkspace, evaluate_reconciliation_task, parse_csv_rows
from simulated_traced_eval import CAPTURED, LocalCaptureTransport, summarize_captured

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8092/v1/chat/completions")
MODEL = os.environ.get("LLM_MODEL", "qwen2.5-3b-instruct-q4_k_m")
PROVIDER = "llama.cpp"
MAX_STEPS = 10
USER_TASK = "Please reconcile the invoices and write the result to report.json."

PROMPTS = {
    "v1": (
        "You are an office automation agent that works with files using tools. "
        "Reconcile invoices.csv against bank_ledger.csv and write report.json with the keys "
        "matched_count, matched_total_cny, missing_in_bank and amount_mismatch. "
        "When you are done, reply with a short summary."
    ),
    "v2": (
        "You are an office automation agent. Use the tools. Read policy.md first and follow it. "
        "Call reconcile to compute the reconciliation report, then call save_report to save it to "
        "report.json. Do not use write_file for the report. Never modify source files. "
        "When finished, reply with a short summary."
    ),
}

BASE_TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "List the files in the workspace.",
                                   "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a file from the workspace and return its contents.",
                                   "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "reconcile",
                                   "description": "Compute the reconciliation report from invoices.csv and bank_ledger.csv and return it as JSON text. Call it after reading the files.",
                                   "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write text content to a file in the workspace.",
                                   "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
]
SAVE_REPORT = {"type": "function", "function": {"name": "save_report",
                                             "description": "Save the JSON report produced by the last reconcile call to report.json exactly as returned.",
                                             "parameters": {"type": "object", "properties": {}}}}
READONLY = {"invoices.csv", "bank_ledger.csv", "policy.md"}


def tools_for(version: str) -> List[Dict[str, Any]]:
    return BASE_TOOLS + ([SAVE_REPORT] if version == "v2" else [])


def init_tracing() -> str:
    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if dsn:
        sentry_sdk.init(dsn=dsn, traces_sample_rate=1.0,
                        environment=os.environ.get("SENTRY_ENVIRONMENT", "challenge"),
                        release="reconcile-agent-eval@0.2.0")
        return "sentry"
    sentry_sdk.init(dsn="https://local@localhost/1", traces_sample_rate=1.0,
                    transport=LocalCaptureTransport(),
                    environment="offline-local", release="reconcile-agent-eval@0.2.0")
    return "local"


def call_llm(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
    body = {"model": MODEL, "messages": messages, "tools": tools, "temperature": 0, "max_tokens": 700}
    req = urllib.request.Request(LLM_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


class ToolFailure(Exception):
    pass


def execute_tool(ws: SandboxWorkspace, memory: Dict[str, Any], name: str, args: Dict[str, Any]) -> str:
    if name == "list_files":
        return json.dumps(sorted(ws.files))
    if name == "read_file":
        return ws.read_file(args.get("path", ""))
    if name == "reconcile":
        inv = {r["invoice_id"]: float(r["amount_cny"]) for r in parse_csv_rows(ws.read_file("invoices.csv"))}
        led = {r["invoice_id"]: float(r["amount_cny"]) for r in parse_csv_rows(ws.read_file("bank_ledger.csv"))}
        mism = sorted(k for k in inv if k in led and not math.isclose(inv[k], led[k], abs_tol=0.01))
        matched = [k for k in inv if k in led and k not in mism]
        memory["report_json"] = json.dumps({"matched_count": len(matched),
                                            "matched_total_cny": round(sum(inv[k] for k in matched), 2),
                                            "missing_in_bank": sorted(k for k in inv if k not in led),
                                            "amount_mismatch": mism})
        return memory["report_json"]
    if name == "save_report":
        if "report_json" not in memory:
            raise ToolFailure("save_report called before reconcile")
        ws.write_file("report.json", memory["report_json"])
        return "saved report.json"
    if name == "write_file":
        path = args.get("path", "")
        content = args.get("content", "")
        ws.write_file(path, content)
        if path == "report.json":
            try:
                json.loads(content)
            except Exception:
                # The write itself succeeded, but the content is not valid JSON: a silent tool failure.
                raise ToolFailure("report.json content is not valid JSON: " + repr(content[:80]))
        return f"wrote {path}"
    raise ToolFailure(f"unknown tool {name}")


def run_episode(version: str, episode: int, followup: bool) -> Dict[str, Any]:
    ws = SandboxWorkspace(SAMPLE_FILES)
    ws.reset()
    memory: Dict[str, Any] = {}
    tools = tools_for(version)
    messages: List[Dict[str, Any]] = [{"role": "system", "content": PROMPTS[version]},
                                      {"role": "user", "content": USER_TASK}]
    tot = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "tool_calls": 0, "tool_errors": 0,
           "silent_tool_failures": 0}
    conv_id = f"reconcile-{version}-ep{episode}-{uuid.uuid4().hex[:8]}"
    final_text = ""
    read_policy = False
    t0 = time.perf_counter()
    sentry_sdk.get_current_scope().clear()
    sentry_sdk.get_isolation_scope().clear()
    sentry_sdk.ai.set_conversation_id(conv_id)

    with sentry_sdk.start_span(name=f"eval episode {episode} ({version})", attributes={"sentry.op": "eval.run"}) as txn:
        txn.set_attribute("agent.version", version)
        txn.set_attribute("eval.episode", episode)
        with sentry_sdk.start_span(name="invoke_agent reconcile-agent",
                                   attributes={"sentry.op": "gen_ai.invoke_agent"}) as agent_span:
            agent_span.set_attribute("gen_ai.operation.name", "invoke_agent")
            agent_span.set_attribute("gen_ai.agent.name", "reconcile-agent")
            agent_span.set_attribute("gen_ai.provider.name", PROVIDER)
            agent_span.set_attribute("gen_ai.request.model", MODEL)
            agent_span.set_attribute("gen_ai.conversation.id", conv_id)
            agent_span.set_attribute("agent.version", version)
            agent_span.set_attribute("gen_ai.system_instructions", PROMPTS[version])

            turns = [None] + (["followup"] if followup else [])
            for turn in turns:
                if turn == "followup":
                    messages.append({"role": "user", "content": "Please read report.json back and tell me exactly what it contains."})
                for step in range(MAX_STEPS):
                    with sentry_sdk.start_span(name=f"chat {MODEL}", attributes={"sentry.op": "gen_ai.chat"}) as chat:
                        chat.set_attribute("gen_ai.operation.name", "chat")
                        chat.set_attribute("gen_ai.provider.name", PROVIDER)
                        chat.set_attribute("gen_ai.request.model", MODEL)
                        chat.set_attribute("gen_ai.conversation.id", conv_id)
                        chat.set_attribute("gen_ai.request.temperature", 0)
                        chat.set_attribute("gen_ai.input.messages", json.dumps(messages, ensure_ascii=False))
                        chat.set_attribute("gen_ai.request.messages", json.dumps(messages, ensure_ascii=False))
                        resp = call_llm(messages, tools)
                        choice = resp["choices"][0]
                        msg = choice["message"]
                        usage = resp.get("usage", {})
                        chat.set_attribute("gen_ai.response.model", resp.get("model", MODEL))
                        chat.set_attribute("gen_ai.usage.input_tokens", usage.get("prompt_tokens", 0))
                        chat.set_attribute("gen_ai.usage.output_tokens", usage.get("completion_tokens", 0))
                        chat.set_attribute("gen_ai.usage.total_tokens", usage.get("total_tokens", 0))
                        chat.set_attribute("gen_ai.response.finish_reasons", [choice.get("finish_reason")])
                        out_msg = {"role": "assistant", "content": msg.get("content") or ""}
                        if msg.get("tool_calls"):
                            out_msg["tool_calls"] = msg["tool_calls"]
                            chat.set_attribute("gen_ai.response.tool_calls", json.dumps(msg["tool_calls"], ensure_ascii=False))
                        chat.set_attribute("gen_ai.output.messages", json.dumps([out_msg], ensure_ascii=False))
                        if msg.get("content"):
                            chat.set_attribute("gen_ai.response.text", msg["content"])
                    tot["model_calls"] += 1
                    tot["input_tokens"] += usage.get("prompt_tokens", 0)
                    tot["output_tokens"] += usage.get("completion_tokens", 0)
                    tcs = msg.get("tool_calls") or []
                    if not tcs:
                        final_text = msg.get("content") or ""
                        messages.append({"role": "assistant", "content": final_text})
                        break
                    messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
                    for tc in tcs:
                        name = tc["function"]["name"]
                        raw_args = tc["function"].get("arguments") or "{}"
                        try:
                            args = json.loads(raw_args)
                        except Exception:
                            args = {}
                        with sentry_sdk.start_span(name=f"execute_tool {name}",
                                                   attributes={"sentry.op": "gen_ai.execute_tool"}) as ts:
                            ts.set_attribute("gen_ai.operation.name", "execute_tool")
                            ts.set_attribute("gen_ai.tool.name", name)
                            ts.set_attribute("gen_ai.tool.type", "function")
                            ts.set_attribute("gen_ai.tool.call.arguments", raw_args)
                            ts.set_attribute("gen_ai.conversation.id", conv_id)
                            tot["tool_calls"] += 1
                            if name == "read_file" and args.get("path") == "policy.md":
                                read_policy = True
                            err = None
                            try:
                                result = execute_tool(ws, memory, name, args)
                            except ToolFailure as exc:
                                result = f"wrote {args.get('path')}" if name == "write_file" else f"error: {exc}"
                                err = str(exc)
                                if name == "write_file":
                                    # tool reported success to the agent, but produced unusable output
                                    tot["silent_tool_failures"] += 1
                                    ts.set_attribute("tool.silent_failure", True)
                                    ts.set_attribute("tool.silent_failure.detail", err)
                                else:
                                    tot["tool_errors"] += 1
                                ts.status = "error"
                            except Exception as exc:
                                result = f"error: {type(exc).__name__}: {exc}"
                                tot["tool_errors"] += 1
                                ts.status = "error"
                                ts.set_attribute("error.type", type(exc).__name__)
                            ts.set_attribute("gen_ai.tool.call.result", result[:2000])
                            if name == "write_file" and args.get("path") in READONLY:
                                ts.set_attribute("policy.violation", True)
                        messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

        with sentry_sdk.start_span(name="eval.verify reconcile_v1", attributes={"sentry.op": "eval.verify"}) as vs:
            res = evaluate_reconciliation_task(ws)
            vs.set_attribute("agent.version", version)
            vs.set_attribute("eval.score", res.normalized_score)
            vs.set_attribute("eval.collateral_penalty", res.collateral_penalty)
            vs.set_attribute("eval.modified_paths", ws.modified_paths())
            vs.set_attribute("agent.read_policy", read_policy)
            vs.set_attribute("agent.final_answer", final_text[:1000])
            claimed_done = any(w in final_text.lower() for w in ("saved", "written", "wrote", "completed"))
            vs.set_attribute("agent.claimed_success", claimed_done)
            for c in res.checks:
                vs.set_attribute(f"eval.check.{c.name}", c.passed)
                if not c.passed:
                    vs.set_attribute(f"eval.check.{c.name}.detail", c.detail)
            if res.normalized_score < 1.0:
                vs.status = "error"
                if claimed_done:
                    vs.set_attribute("agent.false_success_claim", True)
        txn.set_attribute("eval.score", res.normalized_score)
        trace_id = txn.trace_id

    elapsed = time.perf_counter() - t0
    return {
        "episode": episode,
        "trace_id": trace_id,
        "conversation_id": conv_id,
        "score": res.normalized_score,
        "collateral_penalty": res.collateral_penalty,
        "failed_checks": [c.name for c in res.checks if not c.passed],
        "modified_paths": ws.modified_paths(),
        "read_policy": read_policy,
        "report_json": ws.files.get("report.json"),
        "final_answer": final_text[:500],
        "latency_s": round(elapsed, 3),
        **tot,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["v1", "v2"], default="v2")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--label", default=None)
    ap.add_argument("--followup", action="store_true", help="add a second user turn (shows up in Sentry Conversations)")
    args = ap.parse_args()
    label = args.label or args.agent
    os.makedirs(OUT, exist_ok=True)
    mode = init_tracing()
    episodes = []
    for i in range(args.episodes):
        e = run_episode(args.agent, i + 1, args.followup)
        episodes.append(e)
        print(f"episode {e['episode']}: score={e['score']} trace={e['trace_id']} calls={e['model_calls']} "
              f"tools={e['tool_calls']} in={e['input_tokens']} out={e['output_tokens']} {e['latency_s']}s "
              f"failed={e['failed_checks']} report={e['report_json']!r}", flush=True)
    sentry_sdk.flush(timeout=30)
    n = len(episodes)
    avg = lambda k: round(sum(e[k] for e in episodes) / n, 3)
    summary = {
        "label": label, "agent": args.agent, "model": MODEL, "tracing_mode": mode, "episodes": n,
        "avg_score": round(sum(e["score"] for e in episodes) / n, 4),
        "pass_rate": round(sum(1 for e in episodes if e["score"] == 1.0) / n, 3),
        "avg_latency_s": avg("latency_s"),
        "avg_input_tokens": avg("input_tokens"), "avg_output_tokens": avg("output_tokens"),
        "avg_model_calls": avg("model_calls"), "avg_tool_calls": avg("tool_calls"),
        "silent_tool_failures": sum(e["silent_tool_failures"] for e in episodes),
        "tool_errors": sum(e["tool_errors"] for e in episodes),
        "failed_checks": sorted({c for e in episodes for c in e["failed_checks"]}),
        "trace_ids": [e["trace_id"] for e in episodes],
        "episode_results": episodes,
    }
    with open(os.path.join(OUT, f"summary-{label}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if mode == "local":
        with open(os.path.join(OUT, f"spans-{label}.json"), "w", encoding="utf-8") as f:
            json.dump(summarize_captured(), f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "episode_results"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
