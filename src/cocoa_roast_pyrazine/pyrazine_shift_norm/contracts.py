"""Contracts for Winsorized-anchor shift-invariant cocoa feature normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Tuple

from cocoa_roast_pyrazine.nibs_roast_slice.contracts import CanonicalRoastKey

FEATURE_NAMES: Tuple[str, ...] = (
    "k2co3_pct",
    "moisture_pct",
    "pot_temp_c",
    "dwell_sec",
)


@dataclass(frozen=True)
class ShiftNormConfig:
    """Configuration for Winsorized-anchor centering and zero-variance guards."""

    winsor_fraction: float = 0.10
    min_scale_floor: Decimal = Decimal("1E-9")
    decimal_precision: int = 28
    z_clip_bound: Decimal = Decimal("8.0")


@dataclass(frozen=True)
class OriginFeatureMoments:
    """Offset-invariant shifted moments for one feature within a bean origin."""

    feature_name: str
    sample_count: int
    winsor_anchor: Decimal
    mean_offset: Decimal
    variance: Decimal
    scale: Decimal
    zero_variance_guarded: bool
    empty_origin_guarded: bool

    def effective_mean(self) -> Decimal:
        """Return full mean reconstructed from anchor plus offset."""
        return self.winsor_anchor + self.mean_offset

    def to_dict(self) -> Dict[str, object]:
        """Serialize moments to JSON-compatible primitive strings."""
        return {
            "feature_name": self.feature_name,
            "sample_count": self.sample_count,
            "winsor_anchor": str(self.winsor_anchor),
            "mean_offset": str(self.mean_offset),
            "variance": str(self.variance),
            "scale": str(self.scale),
            "zero_variance_guarded": self.zero_variance_guarded,
            "empty_origin_guarded": self.empty_origin_guarded,
        }


@dataclass(frozen=True)
class OriginScalingProfile:
    """Calibration profile for all roast features of a single bean origin."""

    bean_origin: str
    recipe_epoch: int
    sample_count: int
    moments: Dict[str, OriginFeatureMoments] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Serialize profile for epoch ledger snapshots."""
        return {
            "bean_origin": self.bean_origin,
            "recipe_epoch": self.recipe_epoch,
            "sample_count": self.sample_count,
            "moments": {
                name: self.moments[name].to_dict() for name in sorted(self.moments)
            },
        }


@dataclass(frozen=True)
class NormalizedRoastSample:
    """Canonical sample with high-precision normalized features and target."""

    key: CanonicalRoastKey
    lot_id: str
    event_ts: float
    recipe_epoch: int
    features: Tuple[Decimal, Decimal, Decimal, Decimal]
    target_pyrazine: Decimal
    raw_k2co3_pct: Decimal
    raw_pot_temp_c: Decimal
    raw_dwell_sec: Decimal


@dataclass(frozen=True)
class ShiftNormSnapshot:
    """Serializable snapshot of all origin profiles at a recipe epoch."""

    recipe_epoch: int
    profiles: Dict[str, OriginScalingProfile]
