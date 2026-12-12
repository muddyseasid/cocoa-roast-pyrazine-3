"""Contracts for over-alkalized astringency drift monitoring and pot quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


class GateEpochFenceError(RuntimeError):
    """Raised when a drift gate evaluation arrives with a stale recipe epoch."""


@dataclass(frozen=True)
class AstringencyGateConfig:
    """Thresholds for astringency drift detection, confidence scaling, and quarantine."""

    hard_astringency_limit: float = 6.5
    robust_mad_multiplier: float = 3.5
    drift_delta_limit: float = 1.75
    confidence_temperature: float = 1.0
    min_mad_floor: float = 0.25
    history_window: int = 8


@dataclass(frozen=True)
class PotConfidenceEntry:
    """Per-pot astringency score, quarantine flag, and normalized confidence weight."""

    roaster_pot: str
    mean_astringency: float
    mean_target_pyrazine: float
    quarantined: bool
    quarantine_reason: str
    confidence_weight: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize entry for API responses and epoch snapshots."""
        return {
            "roaster_pot": self.roaster_pot,
            "mean_astringency": round(self.mean_astringency, 8),
            "mean_target_pyrazine": round(self.mean_target_pyrazine, 8),
            "quarantined": self.quarantined,
            "quarantine_reason": self.quarantine_reason,
            "confidence_weight": round(self.confidence_weight, 10),
        }


@dataclass(frozen=True)
class AstringencyGateDecision:
    """Result of cross-batch astringency drift evaluation at one recipe epoch."""

    recipe_epoch: int
    status: str
    consensus_astringency: float
    baseline_astringency: float
    drift_delta: float
    drift_alert: bool
    quarantined_pots: Tuple[str, ...]
    pot_entries: Dict[str, PotConfidenceEntry] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Serialize gate decision to JSON-compatible dictionary."""
        return {
            "recipe_epoch": self.recipe_epoch,
            "status": self.status,
            "consensus_astringency": round(self.consensus_astringency, 8),
            "baseline_astringency": round(self.baseline_astringency, 8),
            "drift_delta": round(self.drift_delta, 8),
            "drift_alert": self.drift_alert,
            "quarantined_pots": list(self.quarantined_pots),
            "pot_entries": {
                pot: self.pot_entries[pot].to_dict() for pot in sorted(self.pot_entries)
            },
        }
