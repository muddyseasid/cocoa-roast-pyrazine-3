"""Unit tests for cross-batch astringency drift gate and pot quarantine."""

from __future__ import annotations

from decimal import Decimal
import math
import unittest

from cocoa_roast_pyrazine.alkali_shard_merge import MergedShardReduction, PotSummaryMetric
from cocoa_roast_pyrazine.astringent_gate import (
    AstringencyGateConfig,
    AstringentDriftGate,
    GateEpochFenceError,
    stable_confidence_weights,
)


class TestAstringentGate(unittest.TestCase):
    """Verify overflow/underflow-safe normalization, quarantine, drift alerts, and rollback."""

    def _reduction_with_pots(self, epoch: int, pot_scores: dict[str, float]) -> MergedShardReduction:
        metrics = {
            pot: PotSummaryMetric(pot, 4, Decimal(str(score)), Decimal("42.0"), Decimal("1.5"))
            for pot, score in pot_scores.items()
        }
        zeros = (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"))
        return MergedShardReduction(epoch, 4 * len(pot_scores), zeros, zeros, Decimal("1.5"), metrics, f"d-{epoch}")

    def test_stable_confidence_weights_survive_extreme_positive_and_negative_scores(self) -> None:
        high = stable_confidence_weights({"POT-A1": 1500.0, "POT-B2": 1499.0, "POT-C3": 1498.0})
        low = stable_confidence_weights({"POT-A1": -1500.0, "POT-B2": -1501.0, "POT-C3": -1502.0})
        self.assertAlmostEqual(sum(high.values()), 1.0, places=12)
        self.assertAlmostEqual(sum(low.values()), 1.0, places=12)
        for key in ("POT-A1", "POT-B2", "POT-C3"):
            self.assertAlmostEqual(high[key], low[key], places=12)
            self.assertTrue(math.isfinite(high[key]))

    def test_outlier_over_alkalized_pot_is_quarantined_and_zero_weighted(self) -> None:
        gate = AstringentDriftGate(AstringencyGateConfig(hard_astringency_limit=6.5), initial_epoch=0)
        red = self._reduction_with_pots(0, {"POT-A1": 1.2, "POT-B2": 1.3, "POT-C3": 1.4, "POT-D4": 9.8})
        dec = gate.evaluate_reduction(red, advance_epoch_to=1)
        self.assertEqual(dec.status, "QUARANTINED_ISOLATED")
        self.assertIn("POT-D4", dec.quarantined_pots)
        self.assertEqual(dec.pot_entries["POT-D4"].confidence_weight, 0.0)
        healthy_sum = sum(dec.pot_entries[p].confidence_weight for p in ("POT-A1", "POT-B2", "POT-C3"))
        self.assertAlmostEqual(healthy_sum, 1.0, places=10)

    def test_cross_batch_astringency_drift_triggers_alert(self) -> None:
        gate = AstringentDriftGate(AstringencyGateConfig(drift_delta_limit=1.2, hard_astringency_limit=10.0), initial_epoch=0)
        d0 = gate.evaluate_reduction(self._reduction_with_pots(0, {"POT-A1": 1.0, "POT-B2": 1.1}), advance_epoch_to=1)
        self.assertFalse(d0.drift_alert)
        d1 = gate.evaluate_reduction(self._reduction_with_pots(1, {"POT-A1": 3.8, "POT-B2": 3.9}), advance_epoch_to=2)
        self.assertTrue(d1.drift_alert)
        self.assertEqual(d1.status, "DRIFT_ALERT")

    def test_all_pots_quarantined_returns_degraded_status_without_zero_division(self) -> None:
        gate = AstringentDriftGate(AstringencyGateConfig(hard_astringency_limit=5.0), initial_epoch=0)
        dec = gate.evaluate_reduction(self._reduction_with_pots(0, {"POT-A1": 8.0, "POT-B2": 9.0}), advance_epoch_to=1)
        self.assertEqual(dec.status, "ALL_POTS_QUARANTINED")
        self.assertTrue(math.isfinite(dec.consensus_astringency))
        self.assertEqual(len(dec.quarantined_pots), 2)

    def test_empty_reduction_handled_cleanly(self) -> None:
        gate = AstringentDriftGate(initial_epoch=0)
        dec = gate.evaluate_reduction(self._reduction_with_pots(0, {}), advance_epoch_to=1)
        self.assertEqual(dec.status, "EMPTY")
        self.assertEqual(dec.consensus_astringency, 0.0)

    def test_stale_epoch_fenced_and_rollback_wipes_quarantine(self) -> None:
        gate = AstringentDriftGate(AstringencyGateConfig(hard_astringency_limit=6.0), initial_epoch=0)
        snap0 = gate.snapshot_state()
        gate.evaluate_reduction(self._reduction_with_pots(0, {"POT-A1": 1.0, "POT-B2": 1.1, "POT-D4": 8.5}), advance_epoch_to=1)
        self.assertIn("POT-D4", gate.quarantined_pots)
        with self.assertRaises(GateEpochFenceError):
            gate.evaluate_reduction(self._reduction_with_pots(0, {"POT-A1": 1.0}))

        gate.reset_to_epoch(0, snap0)
        self.assertEqual(gate.recipe_epoch, 0)
        self.assertEqual(gate.quarantined_pots, ())

    def test_invalid_confidence_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            stable_confidence_weights({"POT-A1": 1.0}, temperature=0.0)
        with self.assertRaises(ValueError):
            stable_confidence_weights({"POT-A1": math.nan}, temperature=1.0)


if __name__ == "__main__":
    unittest.main()
