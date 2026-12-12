"""Contracts for canonical balanced pairwise Decimal shard merging."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Tuple

from cocoa_roast_pyrazine.nibs_roast_slice.contracts import CanonicalRoastKey

GRAD_DIM = 5  # 4 normalized features + 1 bias term


@dataclass(frozen=True)
class ShardMergeConfig:
    """Configuration for exact balanced pairwise Decimal reduction."""

    decimal_precision: int = 28
    quantize_exponent: Decimal = Decimal("1E-12")
    ideal_k2co3_pct: Decimal = Decimal("2.40")
    ideal_pot_temp_c: Decimal = Decimal("134.00")


@dataclass(frozen=True)
class SampleGradEntry:
    """Canonical per-sample gradient contribution and roast diagnostics."""

    key: CanonicalRoastKey
    lot_id: str
    grad_vector: Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]
    squared_error: Decimal
    prediction: Decimal
    target_pyrazine: Decimal
    astringency_score: Decimal


@dataclass(frozen=True)
class ShardPartitionState:
    """Intermediate shard holding canonically keyed gradient entries."""

    shard_id: str
    recipe_epoch: int
    entries: Tuple[SampleGradEntry, ...]

    @property
    def sample_count(self) -> int:
        """Return number of samples stored in this shard."""
        return len(self.entries)


@dataclass(frozen=True)
class PotSummaryMetric:
    """Aggregated per-pot pyrazine and astringency summary."""

    roaster_pot: str
    sample_count: int
    mean_astringency: Decimal
    mean_target_pyrazine: Decimal
    mean_squared_error: Decimal


@dataclass(frozen=True)
class MergedShardReduction:
    """Bit-identical merged reduction over canonically sorted roast samples."""

    recipe_epoch: int
    sample_count: int
    grad_sum: Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]
    grad_mean: Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]
    mean_squared_error: Decimal
    pot_metrics: Dict[str, PotSummaryMetric] = field(default_factory=dict)
    canonical_digest: str = ""
    retracted_pots: Tuple[str, ...] = ()

    def grad_mean_strings(self) -> Tuple[str, ...]:
        """Return string-formatted mean gradient components."""
        return tuple(str(val) for val in self.grad_mean)


@dataclass(frozen=True)
class RetractionDelta:
    """Exact gradient delta removed when a late roaster pot is retracted."""

    roaster_pot: str
    retracted_count: int
    removed_grad_sum: Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]
    updated_reduction: MergedShardReduction
