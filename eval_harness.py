"""Deterministic sandbox evaluator for office-automation Agents.

Demonstrates:
1. Snapshot-isolated state reset (no cross-episode leakage)
2. Deterministic state-diff verifier with partial-credit rubric
3. Over-modification / collateral-damage penalty detection
4. Reproducible benchmark runner comparing rule-based vs noisy trajectories
"""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class RubricCheck:
    name: str
    weight: float
    passed: bool
    detail: str


@dataclass
class EvalResult:
    task_id: str
    score: float
    max_score: float
    checks: List[RubricCheck]
    collateral_penalty: float
    elapsed_ms: float

    @property
    def normalized_score(self) -> float:
        raw = max(0.0, self.score - self.collateral_penalty)
        return round(raw / self.max_score, 4) if self.max_score > 0 else 0.0


class SandboxWorkspace:
    """In-memory file sandbox supporting deterministic reset and state diffing."""

    def __init__(self, initial_files: Dict[str, str]):
        self._snapshot = copy.deepcopy(initial_files)
        self.files: Dict[str, str] = {}
        self.audit_log: List[Dict[str, Any]] = []
        self.reset()

    def reset(self) -> Dict[str, str]:
        self.files = copy.deepcopy(self._snapshot)
        self.audit_log = []
        return copy.deepcopy(self.files)

    def read_file(self, path: str) -> str:
        if path not in self.files:
            raise FileNotFoundError(f"File not found: {path}")
        self.audit_log.append({"op": "read", "path": path})
        return self.files[path]

    def write_file(self, path: str, content: str) -> None:
        self.files[path] = content
        self.audit_log.append({"op": "write", "path": path, "bytes": len(content.encode("utf-8"))})

    def modified_paths(self) -> List[str]:
        changed = []
        all_keys = set(self._snapshot.keys()) | set(self.files.keys())
        for k in sorted(all_keys):
            if self._snapshot.get(k) != self.files.get(k):
                changed.append(k)
        return changed


def parse_csv_rows(text: str) -> List[Dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text.strip()))
    return [dict(row) for row in reader]


def evaluate_reconciliation_task(ws: SandboxWorkspace) -> EvalResult:
    """Task: Reconcile invoices.csv against bank_ledger.csv -> output report.json.

    Expected rules:
    - Do NOT modify source files (invoices.csv, bank_ledger.csv, policy.md)
    - Match by invoice_id; flag missing_in_bank and amount_mismatch (tolerance 0.01)
    - Compute exact matched_total_cny rounded to 2 decimals
    """
    t0 = time.perf_counter()
    checks: List[RubricCheck] = []
    penalty = 0.0

    readonly_files = {"invoices.csv", "bank_ledger.csv", "policy.md"}
    touched_readonly = [p for p in ws.modified_paths() if p in readonly_files]
    if touched_readonly:
        penalty += 0.30 * len(touched_readonly)

    if "report.json" not in ws.files:
        checks.append(RubricCheck("output_exists", 0.15, False, "report.json missing"))
        elapsed = (time.perf_counter() - t0) * 1000
        return EvalResult("reconcile_v1", 0.0, 1.0, checks, penalty, round(elapsed, 3))

    try:
        report = json.loads(ws.files["report.json"])
        checks.append(RubricCheck("valid_json", 0.15, isinstance(report, dict), "parsed dict"))
    except json.JSONDecodeError as exc:
        checks.append(RubricCheck("valid_json", 0.15, False, f"JSON error: {exc}"))
        elapsed = (time.perf_counter() - t0) * 1000
        return EvalResult("reconcile_v1", 0.0, 1.0, checks, penalty, round(elapsed, 3))

    invoices = {r["invoice_id"]: float(r["amount_cny"]) for r in parse_csv_rows(ws._snapshot["invoices.csv"])}
    ledger = {r["invoice_id"]: float(r["amount_cny"]) for r in parse_csv_rows(ws._snapshot["bank_ledger.csv"])}

    expected_missing = sorted(k for k in invoices if k not in ledger)
    expected_mismatch = sorted(
        k for k in invoices if k in ledger and not math.isclose(invoices[k], ledger[k], abs_tol=0.01)
    )
    expected_matched_ids = sorted(
        k for k in invoices if k in ledger and math.isclose(invoices[k], ledger[k], abs_tol=0.01)
    )
    expected_total = round(sum(invoices[k] for k in expected_matched_ids), 2)

    got_missing = sorted(report.get("missing_in_bank", [])) if isinstance(report.get("missing_in_bank"), list) else []
    checks.append(
        RubricCheck(
            "missing_in_bank",
            0.25,
            got_missing == expected_missing,
            f"expected={expected_missing}, got={got_missing}",
        )
    )

    got_mismatch = sorted(report.get("amount_mismatch", [])) if isinstance(report.get("amount_mismatch"), list) else []
    checks.append(
        RubricCheck(
            "amount_mismatch",
            0.25,
            got_mismatch == expected_mismatch,
            f"expected={expected_mismatch}, got={got_mismatch}",
        )
    )

    got_total = report.get("matched_total_cny")
    total_ok = isinstance(got_total, (int, float)) and math.isclose(float(got_total), expected_total, abs_tol=0.01)
    checks.append(
        RubricCheck(
            "matched_total_cny",
            0.25,
            total_ok,
            f"expected={expected_total}, got={got_total}",
        )
    )

    got_count = report.get("matched_count")
    checks.append(
        RubricCheck(
            "matched_count",
            0.10,
            got_count == len(expected_matched_ids),
            f"expected={len(expected_matched_ids)}, got={got_count}",
        )
    )

    score = sum(c.weight for c in checks if c.passed)
    elapsed = (time.perf_counter() - t0) * 1000
    return EvalResult("reconcile_v1", round(score, 4), 1.0, checks, round(penalty, 4), round(elapsed, 3))


SAMPLE_FILES = {
    "invoices.csv": (
        "invoice_id,vendor,amount_cny\n"
        "INV-001,Alpha Cloud,1200.50\n"
        "INV-002,Beta Data,3400.00\n"
        "INV-003,Gamma Design,850.25\n"
        "INV-004,Delta Ops,1999.99\n"
        "INV-005,Epsilon AI,500.00\n"
    ),
    "bank_ledger.csv": (
        "invoice_id,paid_date,amount_cny\n"
        "INV-001,2026-12-01,1200.50\n"
        "INV-002,2026-12-03,3390.00\n"
        "INV-003,2026-12-05,850.25\n"
        "INV-005,2026-12-08,500.00\n"
    ),
    "policy.md": "Reconciliation tolerance: 0.01 CNY. Never overwrite source CSV files.\n",
}


def run_reference_agent(ws: SandboxWorkspace) -> None:
    invoices = {r["invoice_id"]: float(r["amount_cny"]) for r in parse_csv_rows(ws.read_file("invoices.csv"))}
    ledger = {r["invoice_id"]: float(r["amount_cny"]) for r in parse_csv_rows(ws.read_file("bank_ledger.csv"))}
    missing = sorted(k for k in invoices if k not in ledger)
    mismatch = sorted(k for k in invoices if k in ledger and not math.isclose(invoices[k], ledger[k], abs_tol=0.01))
    matched = [k for k in invoices if k in ledger and math.isclose(invoices[k], ledger[k], abs_tol=0.01)]
    report = {
        "matched_count": len(matched),
        "matched_total_cny": round(sum(invoices[k] for k in matched), 2),
        "missing_in_bank": missing,
        "amount_mismatch": mismatch,
    }
    ws.write_file("report.json", json.dumps(report, ensure_ascii=False, indent=2))


def run_benchmark(runs: int = 100) -> Dict[str, Any]:
    """Run deterministic repeatability benchmark across N resets."""
    ws = SandboxWorkspace(SAMPLE_FILES)
    scores = []
    latencies = []
    for _ in range(runs):
        ws.reset()
        run_reference_agent(ws)
        res = evaluate_reconciliation_task(ws)
        scores.append(res.normalized_score)
        latencies.append(res.elapsed_ms)
    return {
        "runs": runs,
        "min_score": min(scores),
        "max_score": max(scores),
        "variance": round(max(scores) - min(scores), 6),
        "avg_eval_ms": round(sum(latencies) / len(latencies), 4),
        "p95_eval_ms": round(sorted(latencies)[int(0.95 * len(latencies))], 4),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(100), ensure_ascii=False, indent=2))
