"""Unit tests for six-mode parity probe, fault-replay orchestrator, and tracemalloc bench."""

from __future__ import annotations

import unittest

from cocoa_roast_pyrazine.flavor_parity_probe import (
    FlavorParityProber,
    generate_synthetic_roast_lot,
)


class TestFlavorParityProbe(unittest.TestCase):
    """Verify six-mode bit-identical parity, full fault replay, and O(N) memory benchmark."""

    def test_six_mode_parity_all_modes_bit_identical(self) -> None:
        prober = FlavorParityProber()
        report = prober.run_six_mode_parity(micro_batch_size=3)
        self.assertTrue(report.all_modes_identical)
        self.assertEqual(report.mismatches, ())
        self.assertEqual(set(report.modes.keys()), {"single", "micro", "full", "shuffled", "sharded", "padded"})
        digests = {snap.canonical_digest for snap in report.modes.values()}
        self.assertEqual(len(digests), 1)

    def test_six_mode_parity_holds_with_over_alkalized_quarantine_pot(self) -> None:
        rows = generate_synthetic_roast_lot(count=20, lot_id="LOT-QA", seed=77, include_over_alkali_pot=True)
        prober = FlavorParityProber()
        report = prober.run_six_mode_parity(rows=rows, micro_batch_size=4)
        self.assertTrue(report.all_modes_identical)
        self.assertEqual(report.modes["full"].gate_status, "QUARANTINED_ISOLATED")
        self.assertEqual(report.modes["padded"].weights_after, report.modes["single"].weights_after)

    def test_fault_replay_passes_all_fencing_and_retraction_checks(self) -> None:
        prober = FlavorParityProber()
        report = prober.run_fault_replay()
        self.assertTrue(report.passed)
        self.assertTrue(report.parity_identical)
        self.assertTrue(report.checks["idempotent_replay"])
        self.assertTrue(report.checks["lot_key_conflict_rejected"])
        self.assertTrue(report.checks["late_pot_retraction"])
        self.assertTrue(report.checks["rollback_wipes_staged_grads"])
        self.assertTrue(report.checks["rollback_clears_quarantine"])
        self.assertTrue(report.checks["rollback_fences_stale_writers"])

    def test_tracemalloc_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        prober = FlavorParityProber()
        bench = prober.run_benchmark(items=120, batches=6)
        self.assertEqual(bench.items, 120)
        self.assertEqual(bench.batches, 6)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_latency_ms, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertLess(bench.peak_memory_kib, 16384.0)
        self.assertEqual(len(bench.final_digest), 64)

    def test_synthetic_generator_is_deterministic_for_same_seed(self) -> None:
        a = generate_synthetic_roast_lot(count=10, seed=909)
        b = generate_synthetic_roast_lot(count=10, seed=909)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 10)

    def test_report_serialization_produces_json_ready_dicts(self) -> None:
        prober = FlavorParityProber()
        parity_dict = prober.run_six_mode_parity(generate_synthetic_roast_lot(count=8)).to_dict()
        fault_dict = prober.run_fault_replay().to_dict()
        bench_dict = prober.run_benchmark(items=40, batches=4).to_dict()
        self.assertIn("modes", parity_dict)
        self.assertIn("checks", fault_dict)
        self.assertIn("peak_memory_kib", bench_dict)


if __name__ == "__main__":
    unittest.main()
