"""Data contracts for multi-pot cocoa nibs alkalizing and roasting telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True, order=True)
class CanonicalRoastKey:
    """Deterministic ordering key across pots, bean origins, and sample sequence."""

    roaster_pot: str
    bean_origin: str
    sample_seq: int

    def as_tuple(self) -> Tuple[str, str, int]:
        """Return tuple representation suitable for canonical sorting."""
        return (self.roaster_pot, self.bean_origin, self.sample_seq)

    def as_string(self) -> str:
        """Return stable string key for hashing and persistence."""
        return f"{self.roaster_pot}|{self.bean_origin}|{self.sample_seq:08d}"


@dataclass(frozen=True)
class RoastTelemetryRow:
    """Raw sensor reading from an alkalizing and roasting cocoa nibs pot."""

    roaster_pot: str
    bean_origin: str
    sample_seq: int
    event_ts: float
    k2co3_pct: float
    moisture_pct: float
    pot_temp_c: float
    dwell_sec: float
    pyrazine_ppm: float
    lot_id: str = "LOT-001"
    is_padding: bool = False


@dataclass(frozen=True)
class CleanedRoastSample:
    """Validated, causally eligible, non-padded roast telemetry sample."""

    key: CanonicalRoastKey
    lot_id: str
    event_ts: float
    k2co3_pct: float
    moisture_pct: float
    pot_temp_c: float
    dwell_sec: float
    pyrazine_ppm: float

    def feature_map(self) -> Dict[str, float]:
        """Return named feature dictionary for downstream normalization."""
        return {
            "k2co3_pct": self.k2co3_pct,
            "moisture_pct": self.moisture_pct,
            "pot_temp_c": self.pot_temp_c,
            "dwell_sec": self.dwell_sec,
        }


@dataclass(frozen=True)
class SliceRejection:
    """Diagnostic record for a filtered telemetry row."""

    key_hint: str
    reason: str
    event_ts: float


@dataclass(frozen=True)
class RoastSlicePolicy:
    """Causal cutoff and physical bounds governing telemetry eligibility."""

    cutoff_ts: float
    min_k2co3_pct: float = 0.0
    max_k2co3_pct: float = 12.0
    min_moisture_pct: float = 0.0
    max_moisture_pct: float = 40.0
    min_dwell_sec: float = 0.0
    max_dwell_sec: float = 7200.0
    deduplicate_keys: bool = True


@dataclass(frozen=True)
class RoastSliceReport:
    """Outcome of slicing and sanitizing a raw telemetry micro-batch."""

    accepted: Tuple[CleanedRoastSample, ...]
    rejections: Tuple[SliceRejection, ...]
    padding_dropped: int = 0
    causal_dropped: int = 0
    sentinel_dropped: int = 0
    duplicate_dropped: int = 0
    pot_counts: Dict[str, int] = field(default_factory=dict)
