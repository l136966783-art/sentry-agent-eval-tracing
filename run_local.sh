#!/usr/bin/env bash
# Local run script. Without SENTRY_DSN it runs fully offline and writes span trees to out/.
# With SENTRY_DSN exported it sends the same traces to the Sentry project.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q sentry-sdk
fi
export SENTRY_AGENT_HINTS=0
echo "== harness unit tests =="
.venv/bin/python -m unittest test_eval_harness 2>&1 | tail -3
echo "== before fix: agent v1 =="
.venv/bin/python traced_eval.py --agent v1 --episodes 5 --label before
echo "== after fix: agent v2 =="
.venv/bin/python traced_eval.py --agent v2 --episodes 5 --label after
.venv/bin/python compare.py | tee out/comparison.md
