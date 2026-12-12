"""Unit tests for balanced pairwise Decimal(prec=28) shard merge and retraction."""

from __future__ import annotations

from decimal import Decimal
import random
import unittest

from cocoa_roast_pyrazine.alkali_shard_merge import (
    AlkaliShardMerger,
    reduce_pairwise_decimal,
)
from cocoa_roast_pyrazine.nibs_roast_slice import (
    CanonicalRoastKey,
    CleanedRoastSample,
    partition_by_pot,
)
from cocoa_roast_pyrazine.pyrazine_shift_norm import PyrazineShiftNormalizer


class TestAlkaliShardMerge(unittest.TestCase):
    """Verify bit-identical pairwise merge across batchings, shuffles, shards, and retractions."""

    def _build_normalized(self, count: int = 12):
        pots = ("POT-A1", "POT-B2", "POT-C3")
        origins = ("ghana_forastero", "ecuador_arriba")
        cleaned = [
            CleanedRoastSample(
                key=CanonicalRoastKey(pots[i % 3], origins[i % 2], i + 1),
                lot_id="LOT-M3",
                event_ts=float(100 + i),
                k2co3_pct=2.0 + (i % 4) * 0.35,
                moisture_pct=5.2 + (i % 3) * 0.8,
                pot_temp_c=130.0 + i * 0.7,
                dwell_sec=960.0 + i * 25.0,
                pyrazine_ppm=46.0 - i * 0.4,
            )
            for i in range(count)
        ]
        norm = PyrazineShiftNormalizer(initial_epoch=0)
        return cleaned, norm.normalize_batch(cleaned, recipe_epoch=0)

    def test_pairwise_decimal_sum_exact_for_mixed_magnitude_series(self) -> None:
        vals = [Decimal("1E15"), Decimal("0.123456789012"), Decimal("-1E15"), Decimal("0.876543210988")]
        total = reduce_pairwise_decimal(vals, precision=28)
        self.assertEqual(total, Decimal("1.000000000000"))

    def test_single_micro_full_and_shuffled_shards_produce_bit_identical_digest(self) -> None:
        _, samples = self._build_normalized(15)
        weights = (Decimal("-1.2"), Decimal("0.5"), Decimal("1.4"), Decimal("0.8"), Decimal("40.0"))
        merger = AlkaliShardMerger()

        full_red = merger.merge_shards([merger.build_shard("full", samples, weights, 0)], recipe_epoch=0)
        single_shards = [merger.build_shard(f"s-{i}", [s], weights, 0) for i, s in enumerate(samples)]
        single_red = merger.merge_shards(single_shards, recipe_epoch=0)

        shuffled = list(samples)
        random.Random(42).shuffle(shuffled)
        micro_shards = [merger.build_shard(f"m-{i}", shuffled[i : i + 4], weights, 0) for i in range(0, len(shuffled), 4)]
        micro_red = merger.merge_shards(micro_shards, recipe_epoch=0)

        self.assertEqual(full_red.canonical_digest, single_red.canonical_digest)
        self.assertEqual(full_red.canonical_digest, micro_red.canonical_digest)
        self.assertEqual(full_red.grad_mean, single_red.grad_mean)
        self.assertEqual(full_red.grad_mean, micro_red.grad_mean)

    def test_pot_sharded_merge_matches_full_batch_merge(self) -> None:
        cleaned, samples = self._build_normalized(12)
        weights = (Decimal("-1.2"), Decimal("0.5"), Decimal("1.4"), Decimal("0.8"), Decimal("40.0"))
        merger = AlkaliShardMerger()
        norm = PyrazineShiftNormalizer(initial_epoch=0)

        full_red = merger.merge_shards([merger.build_shard("full", samples, weights, 0)], recipe_epoch=0)
        pot_shards = [
            merger.build_shard(f"pot-{p}", norm.normalize_batch(recs, 0), weights, 0)
            for p, recs in partition_by_pot(cleaned).items()
        ]
        sharded_red = merger.merge_shards(pot_shards, recipe_epoch=0)
        self.assertEqual(full_red.canonical_digest, sharded_red.canonical_digest)
        self.assertEqual(full_red.pot_metrics, sharded_red.pot_metrics)

    def test_late_pot_retraction_delta_reconciles_exact_grad_sum(self) -> None:
        _, samples = self._build_normalized(12)
        weights = (Decimal("-1.2"), Decimal("0.5"), Decimal("1.4"), Decimal("0.8"), Decimal("40.0"))
        merger = AlkaliShardMerger()
        shard = merger.build_shard("lot", samples, weights, 0)

        before = merger.merge_shards([shard], recipe_epoch=0)
        delta = merger.retract_pot([shard], roaster_pot="POT-C3", recipe_epoch=0)

        self.assertEqual(delta.retracted_count, 4)
        self.assertEqual(delta.updated_reduction.sample_count, 8)
        self.assertNotIn("POT-C3", delta.updated_reduction.pot_metrics)
        for dim in range(5):
            reconstructed = delta.updated_reduction.grad_sum[dim] + delta.removed_grad_sum[dim]
            self.assertEqual(reconstructed.quantize(Decimal("1E-18")), before.grad_sum[dim].quantize(Decimal("1E-18")))

    def test_empty_shard_merge_returns_zero_reduction(self) -> None:
        merger = AlkaliShardMerger()
        empty = merger.merge_shards([], recipe_epoch=0)
        self.assertEqual(empty.sample_count, 0)
        self.assertEqual(empty.grad_mean, (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")))
        self.assertEqual(len(empty.canonical_digest), 64)

    def test_mismatched_shard_epoch_raises_value_error(self) -> None:
        _, samples = self._build_normalized(3)
        weights = (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), Decimal("40"))
        merger = AlkaliShardMerger()
        shard = merger.build_shard("old", samples, weights, recipe_epoch=0)
        with self.assertRaises(ValueError):
            merger.merge_shards([shard], recipe_epoch=1)

    def test_invalid_weight_dimension_raises_value_error(self) -> None:
        _, samples = self._build_normalized(2)
        merger = AlkaliShardMerger()
        with self.assertRaises(ValueError):
            merger.build_shard("bad", samples, (Decimal("1"), Decimal("2")), recipe_epoch=0)


if __name__ == "__main__":
    unittest.main()
