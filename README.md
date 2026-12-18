# Sentry Agent Tracing Challenge — Reconciliation Agent Eval

Traceable evaluation loop for an office-automation agent that reconciles \`invoices.csv\` against \`bank_ledger.csv\` and writes \`report.json\`.

Instrumented with [Sentry Agent Tracing](https://docs.sentry.io/) (\`gen_ai.chat\`, \`gen_ai.execute_tool\`, \`gen_ai.invoke_agent\`) plus an \`eval.verify\` span for rubric scores.

## Model

Runs against a local OpenAI-compatible endpoint (default: Qwen2.5-3B-Instruct Q4_K_M via llama.cpp on \`http://127.0.0.1:8092\`).

\`\`\`bash
export LLM_URL=http://127.0.0.1:8092/v1/chat/completions
export LLM_MODEL=qwen2.5-3b-instruct-q4_k_m
export SENTRY_DSN=  # optional; without it, spans stay local under out/
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python llm_agent_eval.py --agent v1 --episodes 5 --label llm-before
.venv/bin/python llm_agent_eval.py --agent v2 --episodes 5 --label llm-after
.venv/bin/python llm_agent_eval.py --agent v1 --episodes 2 --label llm-before-followup --followup
.venv/bin/python llm_agent_eval.py --agent v2 --episodes 2 --label llm-after-followup --followup
\`\`\`

Never commit a real \`SENTRY_DSN\`. Keep it in the environment only.

## What the traces show

- **v1**: silent \`write_file\` failures (empty content) → invalid JSON report → score 0; false success claims in the final answer.
- **v2**: \`save_report\` tool + stricter prompt → correct report → score 1.0; fewer tool calls and lower latency.

This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02) (\`#sentrychallenge\`).
