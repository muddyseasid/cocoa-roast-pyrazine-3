"""Balanced pairwise Decimal(prec=28) merge and late-pot retraction service."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from typing import Dict, Iterable, List, Sequence, Tuple

from cocoa_roast_pyrazine.alkali_shard_merge.contracts import (
    GRAD_DIM,
    MergedShardReduction,
    PotSummaryMetric,
    RetractionDelta,
    SampleGradEntry,
    ShardMergeConfig,
    ShardPartitionState,
)
from cocoa_roast_pyrazine.nibs_roast_slice.contracts import CanonicalRoastKey
from cocoa_roast_pyrazine.pyrazine_shift_norm.contracts import NormalizedRoastSample

ZERO_GRAD: Tuple[Decimal, Decimal, Decimal, Decimal, Decimal] = (
    Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")
)


def reduce_pairwise_decimal(values: Sequence[Decimal], precision: int = 28) -> Decimal:
    """Deterministic balanced pairwise tree summation in Decimal."""
    if not values:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = precision
        level = list(values)
        while len(level) > 1:
            nxt = [level[i] + level[i + 1] for i in range(0, len(level) - 1, 2)]
            if len(level) % 2 == 1:
                nxt.append(level[-1])
            level = nxt
        return level[0]


def _reduce_grad_vectors(
    vectors: Sequence[Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]], precision: int
) -> Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
    if not vectors:
        return ZERO_GRAD
    cols = [reduce_pairwise_decimal([v[d] for v in vectors], precision=precision) for d in range(GRAD_DIM)]
    return (cols[0], cols[1], cols[2], cols[3], cols[4])


class AlkaliShardMerger:
    """Computes and merges canonical per-sample gradients via balanced pairwise Decimal trees."""

    def __init__(self, config: ShardMergeConfig | None = None) -> None:
        self._config = config or ShardMergeConfig()

    @property
    def config(self) -> ShardMergeConfig:
        return self._config

    def build_shard(
        self,
        shard_id: str,
        samples: Sequence[NormalizedRoastSample],
        base_weights: Sequence[Decimal],
        recipe_epoch: int,
    ) -> ShardPartitionState:
        """Compute canonical per-sample gradient entries for one shard or micro-batch."""
        if len(base_weights) != GRAD_DIM:
            raise ValueError(f"base_weights must have length {GRAD_DIM}")
        weights = tuple(Decimal(str(w)) for w in base_weights)
        entries: Dict[CanonicalRoastKey, SampleGradEntry] = {}

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            two = Decimal("2")
            for s in sorted(samples, key=lambda rec: rec.key):
                f0, f1, f2, f3 = s.features
                pred = weights[0] * f0 + weights[1] * f1 + weights[2] * f2 + weights[3] * f3 + weights[4]
                res = pred - s.target_pyrazine
                grad = (two * res * f0, two * res * f1, two * res * f2, two * res * f3, two * res)
                k2_ex = max(Decimal("0"), s.raw_k2co3_pct - self._config.ideal_k2co3_pct)
                t_ex = max(Decimal("0"), s.raw_pot_temp_c - self._config.ideal_pot_temp_c)
                ret_pen = max(Decimal("0"), Decimal("50") - s.target_pyrazine)
                astr = k2_ex * Decimal("2.5") + t_ex * Decimal("0.12") + ret_pen * Decimal("0.08")
                entries[s.key] = SampleGradEntry(s.key, s.lot_id, grad, res * res, pred, s.target_pyrazine, astr)

        return ShardPartitionState(shard_id, int(recipe_epoch), tuple(entries[k] for k in sorted(entries)))

    def merge_shards(
        self,
        shards: Iterable[ShardPartitionState],
        recipe_epoch: int,
        excluded_pots: Iterable[str] = (),
    ) -> MergedShardReduction:
        """Merge arbitrary shards over canonical sorted keys using balanced pairwise Decimal sums."""
        excluded = {pot.strip().upper() for pot in excluded_pots}
        canonical_map: Dict[CanonicalRoastKey, SampleGradEntry] = {}
        for shard in shards:
            if shard.recipe_epoch != int(recipe_epoch):
                raise ValueError(f"shard '{shard.shard_id}' epoch {shard.recipe_epoch} != expected {recipe_epoch}")
            for entry in shard.entries:
                if entry.key.roaster_pot not in excluded:
                    canonical_map[entry.key] = entry
        ordered = [canonical_map[k] for k in sorted(canonical_map)]
        return self._reduce_ordered_entries(ordered, int(recipe_epoch), tuple(sorted(excluded)))

    def retract_pot(
        self,
        shards: Sequence[ShardPartitionState],
        roaster_pot: str,
        recipe_epoch: int,
        already_excluded: Iterable[str] = (),
    ) -> RetractionDelta:
        """Compute exact removed gradient delta for a late-retracted pot and updated reduction."""
        target_pot = roaster_pot.strip().upper()
        prior = {p.strip().upper() for p in already_excluded}
        pot_map: Dict[CanonicalRoastKey, SampleGradEntry] = {}
        for shard in shards:
            if shard.recipe_epoch != int(recipe_epoch):
                raise ValueError(f"shard '{shard.shard_id}' epoch {shard.recipe_epoch} != expected {recipe_epoch}")
            for entry in shard.entries:
                if entry.key.roaster_pot == target_pot and target_pot not in prior:
                    pot_map[entry.key] = entry
        ordered_pot = [pot_map[k] for k in sorted(pot_map)]
        removed_sum = _reduce_grad_vectors([e.grad_vector for e in ordered_pot], self._config.decimal_precision)
        updated = self.merge_shards(shards, recipe_epoch=recipe_epoch, excluded_pots=prior | {target_pot})
        return RetractionDelta(target_pot, len(ordered_pot), removed_sum, updated)

    def _reduce_ordered_entries(
        self,
        ordered: Sequence[SampleGradEntry],
        recipe_epoch: int,
        retracted_pots: Tuple[str, ...],
    ) -> MergedShardReduction:
        count = len(ordered)
        if count == 0:
            digest = self._compute_digest(recipe_epoch, 0, ZERO_GRAD, Decimal("0"), retracted_pots)
            return MergedShardReduction(recipe_epoch, 0, ZERO_GRAD, ZERO_GRAD, Decimal("0"), {}, digest, retracted_pots)

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            grad_sum = _reduce_grad_vectors([e.grad_vector for e in ordered], self._config.decimal_precision)
            denom = Decimal(count)
            grad_mean = tuple(self._quantize(grad_sum[i] / denom) for i in range(GRAD_DIM))
            total_sq = reduce_pairwise_decimal([e.squared_error for e in ordered], self._config.decimal_precision)
            mean_sq = self._quantize(total_sq / denom)

            buckets: Dict[str, List[SampleGradEntry]] = {}
            for entry in ordered:
                buckets.setdefault(entry.key.roaster_pot, []).append(entry)

            pot_metrics: Dict[str, PotSummaryMetric] = {}
            for pot in sorted(buckets):
                b = buckets[pot]
                p_den = Decimal(len(b))
                a_sum = reduce_pairwise_decimal([e.astringency_score for e in b], self._config.decimal_precision)
                p_sum = reduce_pairwise_decimal([e.target_pyrazine for e in b], self._config.decimal_precision)
                m_sum = reduce_pairwise_decimal([e.squared_error for e in b], self._config.decimal_precision)
                pot_metrics[pot] = PotSummaryMetric(
                    pot, len(b), self._quantize(a_sum / p_den), self._quantize(p_sum / p_den), self._quantize(m_sum / p_den)
                )

            digest = self._compute_digest(recipe_epoch, count, grad_mean, mean_sq, retracted_pots)  # type: ignore[arg-type]
            return MergedShardReduction(
                recipe_epoch, count, grad_sum, grad_mean, mean_sq, pot_metrics, digest, retracted_pots  # type: ignore[arg-type]
            )

    def _quantize(self, value: Decimal) -> Decimal:
        return value.quantize(self._config.quantize_exponent, rounding=ROUND_HALF_EVEN)

    def _compute_digest(
        self,
        recipe_epoch: int,
        sample_count: int,
        grad_mean: Tuple[Decimal, Decimal, Decimal, Decimal, Decimal],
        mean_sq_err: Decimal,
        retracted_pots: Tuple[str, ...],
    ) -> str:
        payload = {
            "recipe_epoch": recipe_epoch,
            "sample_count": sample_count,
            "grad_mean": [str(v) for v in grad_mean],
            "mean_squared_error": str(mean_sq_err),
            "retracted_pots": list(retracted_pots),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
