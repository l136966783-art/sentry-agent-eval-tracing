import json
import unittest
from eval_harness import (
    SAMPLE_FILES,
    SandboxWorkspace,
    evaluate_reconciliation_task,
    run_benchmark,
    run_reference_agent,
)


class TestDeterministicEvaluator(unittest.TestCase):
    def setUp(self):
        self.ws = SandboxWorkspace(SAMPLE_FILES)

    def test_reference_agent_gets_full_score(self):
        run_reference_agent(self.ws)
        res = evaluate_reconciliation_task(self.ws)
        self.assertEqual(res.normalized_score, 1.0)
        self.assertEqual(res.collateral_penalty, 0.0)

    def test_reset_eliminates_state_leakage(self):
        run_reference_agent(self.ws)
        self.assertIn("report.json", self.ws.files)
        self.ws.reset()
        self.assertNotIn("report.json", self.ws.files)
        self.assertEqual(self.ws.modified_paths(), [])

    def test_missing_output_scores_zero(self):
        res = evaluate_reconciliation_task(self.ws)
        self.assertEqual(res.normalized_score, 0.0)

    def test_invalid_json_scores_zero(self):
        self.ws.write_file("report.json", "{bad json")
        res = evaluate_reconciliation_task(self.ws)
        self.assertEqual(res.normalized_score, 0.0)

    def test_partial_credit_when_mismatch_missed(self):
        self.ws.write_file(
            "report.json",
            json.dumps({
                "matched_count": 3,
                "matched_total_cny": 2550.75,
                "missing_in_bank": ["INV-004"],
                "amount_mismatch": [],
            }),
        )
        res = evaluate_reconciliation_task(self.ws)
        self.assertAlmostEqual(res.normalized_score, 0.75, places=4)

    def test_collateral_penalty_when_source_modified(self):
        run_reference_agent(self.ws)
        # Agent accidentally overwrites source CSV
        self.ws.write_file("invoices.csv", "corrupted")
        res = evaluate_reconciliation_task(self.ws)
        self.assertEqual(res.collateral_penalty, 0.3)
        self.assertAlmostEqual(res.normalized_score, 0.7, places=4)

    def test_float_tolerance_passes_within_0_01(self):
        self.ws.write_file(
            "report.json",
            json.dumps({
                "matched_count": 3,
                "matched_total_cny": 2550.754,
                "missing_in_bank": ["INV-004"],
                "amount_mismatch": ["INV-002"],
            }),
        )
        res = evaluate_reconciliation_task(self.ws)
        self.assertEqual(res.normalized_score, 1.0)

    def test_benchmark_100_runs_zero_variance(self):
        stats = run_benchmark(100)
        self.assertEqual(stats["min_score"], 1.0)
        self.assertEqual(stats["max_score"], 1.0)
        self.assertEqual(stats["variance"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
