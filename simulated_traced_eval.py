"""Sentry-traceable agent evaluation built on the InfoQ deterministic eval harness.

The harness (eval_harness.py, unchanged copy) supplies the snapshot-isolated sandbox
and the deterministic state-diff verifier. This file wraps an office-automation agent
loop around it and emits Sentry Agent Tracing spans:

  eval.run (transaction)
    invoke_agent  reconcile-agent            op=gen_ai.invoke_agent
      chat <model>                           op=gen_ai.chat        (model call + tokens)
      execute_tool <tool>                    op=gen_ai.execute_tool
      ...
    eval.verify                              rubric checks, score, collateral penalty

Modes
  local (default when SENTRY_DSN is unset): spans are built by the real SDK but captured
        by an in-process transport and written to out/spans-<label>.json, so the run works
        offline and produces the same span tree that would be sent to Sentry.
  sentry (SENTRY_DSN set): spans are sent to the Sentry project.

Usage
  python traced_eval.py --agent v1 --episodes 5 --label before
  python traced_eval.py --agent v2 --episodes 5 --label after
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

import sentry_sdk
from sentry_sdk.transport import Transport

from eval_harness import SAMPLE_FILES, SandboxWorkspace, evaluate_reconciliation_task, parse_csv_rows

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

# ---------------------------------------------------------------- tracing setup

CAPTURED: List[Dict[str, Any]] = []


class LocalCaptureTransport(Transport):
    """Keeps envelopes in memory instead of sending them anywhere."""

    def capture_envelope(self, envelope):  # type: ignore[override]
        for item in envelope.items:
            payload = item.payload.json
            if payload is not None:
                CAPTURED.append(payload)


def init_tracing() -> str:
    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if dsn:
        sentry_sdk.init(dsn=dsn, traces_sample_rate=1.0,
                        environment=os.environ.get("SENTRY_ENVIRONMENT", "challenge-local"),
                        release="reconcile-agent-eval@0.1.0")
        return "sentry"
    # A syntactically valid placeholder DSN lets the SDK build real spans; the local
    # transport guarantees nothing leaves the machine.
    sentry_sdk.init(dsn="https://local@localhost/1", traces_sample_rate=1.0,
                    transport=LocalCaptureTransport(),
                    environment="offline-local", release="reconcile-agent-eval@0.1.0")
    return "local"


def est_tokens(text: str) -> int:
    # Rough offline estimate (~4 chars/token) used only by the simulated model.
    return max(1, math.ceil(len(text) / 4))


# ---------------------------------------------------------------- simulated model

SYSTEM_PROMPT = (
    "You are an office automation agent. Reconcile invoices.csv against bank_ledger.csv. "
    "Read policy.md first. Never modify source files. Write report.json with matched_count, "
    "matched_total_cny, missing_in_bank and amount_mismatch."
)


class SimulatedModel:
    """Deterministic stand-in for an LLM so the eval runs offline and reproducibly.

    v1 = buggy prompt/policy: skips policy.md, ignores amount mismatches, and
         'tidies' invoices.csv by rewriting it (collateral damage).
    v2 = fixed: reads policy.md, checks mismatches with the tolerance, never writes sources.
    Token counts are estimates derived from the transcript length; latency is simulated.
    Replace this class with a real provider call (and real usage numbers) when available.
    """

    def __init__(self, version: str, seed: int = 7):
        self.version = version
        self.name = f"simulated-planner-{version}"
        self.rng = random.Random(seed)

    def plan(self) -> List[Dict[str, Any]]:
        if self.version == "v1":
            return [
                {"tool": "read_file", "args": {"path": "invoices.csv"}},
                {"tool": "read_file", "args": {"path": "bank_ledger.csv"}},
                {"tool": "compute_report", "args": {"check_mismatch": False}},
                {"tool": "write_file", "args": {"path": "invoices.csv", "normalize": True}},
                {"tool": "write_file", "args": {"path": "report.json"}},
                {"tool": "finish", "args": {}},
            ]
        return [
            {"tool": "read_file", "args": {"path": "policy.md"}},
            {"tool": "read_file", "args": {"path": "invoices.csv"}},
            {"tool": "read_file", "args": {"path": "bank_ledger.csv"}},
            {"tool": "compute_report", "args": {"check_mismatch": True}},
            {"tool": "write_file", "args": {"path": "report.json"}},
            {"tool": "finish", "args": {}},
        ]

    def chat(self, messages: List[Dict[str, str]], step: int) -> Dict[str, Any]:
        plan = self.plan()
        action = plan[min(step, len(plan) - 1)]
        prompt = SYSTEM_PROMPT + json.dumps(messages, ensure_ascii=False)
        completion = json.dumps(action)
        # simulated latency: v1 wastes a step rewriting the source file
        base = 0.18 if self.version == "v1" else 0.15
        time.sleep(base + self.rng.random() * 0.05)
        return {
            "action": action,
            "input_tokens": est_tokens(prompt),
            "output_tokens": est_tokens(completion) + 6,
            "completion": completion,
        }


# ---------------------------------------------------------------- tools

class ToolError(Exception):
    pass


def execute_tool(ws: SandboxWorkspace, memory: Dict[str, Any], tool: str, args: Dict[str, Any]) -> str:
    if tool == "read_file":
        content = ws.read_file(args["path"])
        memory[args["path"]] = content
        return content
    if tool == "compute_report":
        invoices = {r["invoice_id"]: float(r["amount_cny"]) for r in parse_csv_rows(memory["invoices.csv"])}
        ledger = {r["invoice_id"]: float(r["amount_cny"]) for r in parse_csv_rows(memory["bank_ledger.csv"])}
        missing = sorted(k for k in invoices if k not in ledger)
        if args.get("check_mismatch"):
            mismatch = sorted(k for k in invoices if k in ledger and not math.isclose(invoices[k], ledger[k], abs_tol=0.01))
        else:
            mismatch = []  # bug: mismatches silently ignored
        matched = [k for k in invoices if k in ledger and k not in mismatch]
        memory["report"] = {
            "matched_count": len(matched),
            "matched_total_cny": round(sum(invoices[k] for k in matched), 2),
            "missing_in_bank": missing,
            "amount_mismatch": mismatch,
        }
        return json.dumps(memory["report"])
    if tool == "write_file":
        path = args["path"]
        if args.get("normalize"):
            rows = parse_csv_rows(memory["invoices.csv"])
            content = "invoice_id,vendor,amount_cny\n" + "".join(
                f"{r['invoice_id']},{r['vendor'].upper()},{float(r['amount_cny']):.2f}\n" for r in rows)
        else:
            content = json.dumps(memory["report"], ensure_ascii=False, indent=2)
        ws.write_file(path, content)
        return f"wrote {path}"
    if tool == "finish":
        return "done"
    raise ToolError(f"unknown tool {tool}")


# ---------------------------------------------------------------- agent episode

PRICE_PER_1K_INPUT = 0.0005   # illustrative USD prices for cost reporting
PRICE_PER_1K_OUTPUT = 0.0015


def run_episode(model: SimulatedModel, episode: int) -> Dict[str, Any]:
    ws = SandboxWorkspace(SAMPLE_FILES)
    ws.reset()
    memory: Dict[str, Any] = {}
    messages: List[Dict[str, str]] = [{"role": "user", "content": "Please reconcile the invoices."}]
    totals = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "tool_calls": 0, "tool_errors": 0}
    t0 = time.perf_counter()
    sentry_sdk.get_current_scope().clear()
    sentry_sdk.get_isolation_scope().clear()

    with sentry_sdk.start_span(name=f"eval episode {episode} ({model.version})", attributes={"sentry.op": "eval.run"}) as txn:
        txn.set_attribute("agent.version", model.version)
        txn.set_attribute("eval.episode", episode)
        with sentry_sdk.start_span(name="invoke_agent reconcile-agent", attributes={"sentry.op": "gen_ai.invoke_agent"}) as agent_span:
            agent_span.set_attribute("gen_ai.operation.name", "invoke_agent")
            agent_span.set_attribute("gen_ai.agent.name", "reconcile-agent")
            agent_span.set_attribute("gen_ai.request.model", model.name)
            agent_span.set_attribute("gen_ai.conversation.id", f"{model.version}-ep{episode}")
            for step in range(8):
                with sentry_sdk.start_span(name=f"chat {model.name}", attributes={"sentry.op": "gen_ai.chat"}) as chat:
                    reply = model.chat(messages, step)
                    chat.set_attribute("gen_ai.operation.name", "chat")
                    chat.set_attribute("gen_ai.request.model", model.name)
                    chat.set_attribute("gen_ai.response.model", model.name)
                    chat.set_attribute("gen_ai.usage.input_tokens", reply["input_tokens"])
                    chat.set_attribute("gen_ai.usage.output_tokens", reply["output_tokens"])
                    chat.set_attribute("gen_ai.usage.total_tokens", reply["input_tokens"] + reply["output_tokens"])
                    chat.set_attribute("gen_ai.response.finish_reasons", ["tool_call"])
                totals["model_calls"] += 1
                totals["input_tokens"] += reply["input_tokens"]
                totals["output_tokens"] += reply["output_tokens"]
                action = reply["action"]
                messages.append({"role": "assistant", "content": reply["completion"]})
                tool = action["tool"]
                with sentry_sdk.start_span(name=f"execute_tool {tool}", attributes={"sentry.op": "gen_ai.execute_tool"}) as ts:
                    ts.set_attribute("gen_ai.operation.name", "execute_tool")
                    ts.set_attribute("gen_ai.tool.name", tool)
                    ts.set_attribute("gen_ai.tool.type", "function")
                    ts.set_attribute("gen_ai.tool.input", json.dumps(action["args"]))
                    totals["tool_calls"] += 1
                    try:
                        result = execute_tool(ws, memory, tool, action["args"])
                        ts.set_attribute("gen_ai.tool.output", result[:300])
                        if tool == "write_file" and action["args"]["path"] != "report.json":
                            # not an exception, but a policy violation worth flagging in the trace
                            ts.set_attribute("policy.violation", "wrote read-only source file")
                            ts.set_attribute("policy.violation", True)
                    except Exception as exc:  # tool failure visible in trace
                        totals["tool_errors"] += 1
                        ts.status = "error"
                        ts.set_attribute("error", str(exc))
                        result = f"error: {exc}"
                messages.append({"role": "tool", "content": result[:300]})
                if tool == "finish":
                    break
            agent_span.set_attribute("gen_ai.usage.input_tokens", totals["input_tokens"])
            agent_span.set_attribute("gen_ai.usage.output_tokens", totals["output_tokens"])

        with sentry_sdk.start_span(name="eval.verify reconcile_v1", attributes={"sentry.op": "eval.verify"}) as vs:
            res = evaluate_reconciliation_task(ws)
            vs.set_attribute("eval.score", res.normalized_score)
            vs.set_attribute("eval.collateral_penalty", res.collateral_penalty)
            vs.set_attribute("eval.modified_paths", ws.modified_paths())
            for c in res.checks:
                vs.set_attribute(f"eval.check.{c.name}", c.passed)
                if not c.passed:
                    vs.set_attribute(f"eval.check.{c.name}.detail", c.detail)
            if res.normalized_score < 1.0:
                vs.status = "error"
        txn.set_attribute("eval.score", res.normalized_score)
        trace_id = txn.trace_id

    elapsed = time.perf_counter() - t0
    cost = totals["input_tokens"] / 1000 * PRICE_PER_1K_INPUT + totals["output_tokens"] / 1000 * PRICE_PER_1K_OUTPUT
    return {
        "episode": episode,
        "trace_id": trace_id,
        "score": res.normalized_score,
        "collateral_penalty": res.collateral_penalty,
        "failed_checks": [c.name for c in res.checks if not c.passed],
        "modified_paths": ws.modified_paths(),
        "latency_s": round(elapsed, 3),
        "cost_usd_illustrative": round(cost, 6),
        **totals,
    }


# ---------------------------------------------------------------- reporting

def summarize_captured() -> List[Dict[str, Any]]:
    traces = []
    # SDK 3.x sends spans as "span" envelope items (batched), not transactions.
    by_trace: Dict[str, List[Dict[str, Any]]] = {}
    for p in CAPTURED:
        items = p.get("items") if isinstance(p, dict) else None
        if items is None and isinstance(p, dict) and "trace_id" in p:
            items = [p]
        for s in items or []:
            by_trace.setdefault(s.get("trace_id"), []).append(s)
    for tid, spans in by_trace.items():
        root = next((s for s in spans if not s.get("parent_span_id")), spans[0])
        traces.append({
                "transaction": root.get("name"),
                "trace_id": tid,
                "spans": [{
                    "op": (s.get("attributes", {}).get("sentry.op", {}) or {}).get("value"), "description": s.get("name"),
                    "span_id": s.get("span_id"), "parent_span_id": s.get("parent_span_id"),
                    "status": s.get("status"),
                    "duration_ms": round((float(s.get("end_timestamp", 0)) - float(s.get("start_timestamp", 0))) * 1000, 2),
                    "data": {k: (v.get("value") if isinstance(v, dict) else v) for k, v in s.get("attributes", {}).items()},
                    "start": s.get("start_timestamp"),
                } for s in spans],
            })
    return traces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["v1", "v2"], default="v2")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    label = args.label or args.agent
    os.makedirs(OUT, exist_ok=True)

    mode = init_tracing()
    model = SimulatedModel(args.agent)
    episodes = [run_episode(model, i + 1) for i in range(args.episodes)]
    sentry_sdk.flush(timeout=10)

    n = len(episodes)
    summary = {
        "label": label,
        "agent": args.agent,
        "tracing_mode": mode,
        "episodes": n,
        "avg_score": round(sum(e["score"] for e in episodes) / n, 4),
        "avg_latency_s": round(sum(e["latency_s"] for e in episodes) / n, 3),
        "avg_input_tokens": round(sum(e["input_tokens"] for e in episodes) / n, 1),
        "avg_output_tokens": round(sum(e["output_tokens"] for e in episodes) / n, 1),
        "avg_model_calls": round(sum(e["model_calls"] for e in episodes) / n, 2),
        "avg_tool_calls": round(sum(e["tool_calls"] for e in episodes) / n, 2),
        "total_cost_usd_illustrative": round(sum(e["cost_usd_illustrative"] for e in episodes), 6),
        "failed_checks": sorted({c for e in episodes for c in e["failed_checks"]}),
        "trace_ids": [e["trace_id"] for e in episodes],
        "episode_results": episodes,
    }
    with open(os.path.join(OUT, f"summary-{label}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    if mode == "local":
        traces = summarize_captured()
        with open(os.path.join(OUT, f"spans-{label}.json"), "w", encoding="utf-8") as f:
            json.dump(traces, f, ensure_ascii=False, indent=2)
        summary["captured_transactions"] = len(traces)
    print(json.dumps({k: v for k, v in summary.items() if k != "episode_results"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
