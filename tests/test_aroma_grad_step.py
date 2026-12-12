"""Unit tests for exponential-decay gradient accumulation, L2 clipping, and epoch fencing."""

from __future__ import annotations

from decimal import Decimal
import unittest

from cocoa_roast_pyrazine.alkali_shard_merge import MergedShardReduction
from cocoa_roast_pyrazine.aroma_grad_step import (
    AromaGradStepper,
    AromaStepConfig,
    EpochFenceError,
    clip_l2_decimal,
    l2_norm_decimal,
)


class TestAromaGradStep(unittest.TestCase):
    """Verify exponential decay, L2 clipping, staging parity, epoch fencing, and rollback wipe."""

    def _reduction(self, epoch: int, grad: tuple[str, ...], count: int = 4) -> MergedShardReduction:
        g_mean = tuple(Decimal(x) for x in grad)
        g_sum = tuple(v * Decimal(count) for v in g_mean)
        return MergedShardReduction(
            recipe_epoch=epoch,
            sample_count=count,
            grad_sum=g_sum,  # type: ignore[arg-type]
            grad_mean=g_mean,  # type: ignore[arg-type]
            mean_squared_error=Decimal("1.25"),
            pot_metrics={},
            canonical_digest=f"dig-{epoch}-{count}",
        )

    def test_exponential_decay_velocity_and_weight_update(self) -> None:
        cfg = AromaStepConfig(
            learning_rate=Decimal("0.1"),
            decay_beta=Decimal("0.5"),
            max_grad_norm=Decimal("100.0"),
            l2_weight_decay=Decimal("0"),
        )
        init_w = (Decimal("1"), Decimal("2"), Decimal("3"), Decimal("4"), Decimal("10"))
        stepper = AromaGradStepper(config=cfg, initial_weights=init_w, initial_epoch=0)
        res = stepper.apply_reduction(self._reduction(0, ("2", "0", "0", "0", "0")))
        self.assertEqual(res.to_epoch, 1)
        self.assertEqual(res.velocity_after[0], Decimal("1.000000000000"))
        self.assertEqual(res.weights_after[0], Decimal("0.900000000000"))

    def test_l2_clipping_caps_exploding_gradients(self) -> None:
        vec = (Decimal("30"), Decimal("40"), Decimal("0"), Decimal("0"), Decimal("0"))
        clipped, raw_norm, clipped_norm, was_clipped = clip_l2_decimal(vec, max_norm=Decimal("5"))
        self.assertTrue(was_clipped)
        self.assertEqual(raw_norm, Decimal("50"))
        self.assertEqual(clipped_norm.quantize(Decimal("1E-12")), Decimal("5.000000000000"))
        self.assertEqual(l2_norm_decimal(clipped).quantize(Decimal("1E-12")), Decimal("5.000000000000"))

    def test_staged_micro_batches_match_single_full_reduction(self) -> None:
        cfg = AromaStepConfig(learning_rate=Decimal("0.02"), decay_beta=Decimal("0.75"))
        s_staged = AromaGradStepper(config=cfg, initial_epoch=0)
        s_direct = AromaGradStepper(config=cfg, initial_epoch=0)

        r1 = self._reduction(0, ("1.5", "-0.5", "0.25", "0.75", "2.0"), count=2)
        r2 = self._reduction(0, ("0.5", "1.5", "-0.25", "0.25", "0.0"), count=2)
        s_staged.stage_reduction("mb-1", r1)
        s_staged.stage_reduction("mb-2", r2)
        res_staged = s_staged.commit_staged(expected_epoch=0)

        combined = self._reduction(0, ("1.0", "0.5", "0.0", "0.5", "1.0"), count=4)
        res_direct = s_direct.apply_reduction(combined)
        self.assertEqual(res_staged.weights_after, res_direct.weights_after)
        self.assertEqual(res_staged.velocity_after, res_direct.velocity_after)

    def test_stale_epoch_reduction_is_fenced(self) -> None:
        stepper = AromaGradStepper(initial_epoch=2)
        stale = self._reduction(1, ("1", "1", "1", "1", "1"))
        with self.assertRaises(EpochFenceError):
            stepper.stage_reduction("stale-1", stale)
        with self.assertRaises(EpochFenceError):
            stepper.apply_reduction(stale)

    def test_rollback_atomically_wipes_staged_micro_gradients(self) -> None:
        stepper = AromaGradStepper(initial_epoch=0)
        snap0 = stepper.snapshot_state()
        stepper.apply_reduction(self._reduction(0, ("1.0", "0.5", "0.2", "0.1", "0.4")))
        stepper.stage_reduction("uncommitted-e1", self._reduction(1, ("3.0", "3.0", "3.0", "3.0", "3.0")))
        self.assertEqual(stepper.staged_count, 1)

        restored = stepper.reset_to_epoch(snap0.recipe_epoch, snap0.weights, snap0.velocity, snap0.step_count)
        self.assertEqual(restored.recipe_epoch, 0)
        self.assertEqual(restored.staged_count, 0)
        self.assertEqual(stepper.weights, snap0.weights)
        with self.assertRaises(ValueError):
            stepper.commit_staged(expected_epoch=0)

    def test_zero_sample_staged_commit_stays_finite(self) -> None:
        stepper = AromaGradStepper(initial_epoch=0)
        stepper.stage_reduction("empty-mb", self._reduction(0, ("0", "0", "0", "0", "0"), count=0))
        res = stepper.commit_staged(expected_epoch=0)
        self.assertEqual(res.sample_count, 0)
        self.assertEqual(res.to_epoch, 1)

    def test_invalid_hyperparameters_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            AromaGradStepper(AromaStepConfig(decay_beta=Decimal("1.0")))
        with self.assertRaises(ValueError):
            AromaGradStepper(AromaStepConfig(learning_rate=Decimal("0")))


if __name__ == "__main__":
    unittest.main()
