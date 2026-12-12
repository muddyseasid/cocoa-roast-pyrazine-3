"""Contracts for exponential-decay pyrazine retention gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, Tuple

GradTuple = Tuple[Decimal, Decimal, Decimal, Decimal, Decimal]


class EpochFenceError(RuntimeError):
    """Raised when a gradient operation carries a stale or mismatched recipe epoch."""


@dataclass(frozen=True)
class AromaStepConfig:
    """Hyperparameters for exponential-decay micro-batch weight updates."""

    learning_rate: Decimal = Decimal("0.015")
    decay_beta: Decimal = Decimal("0.80")
    max_grad_norm: Decimal = Decimal("5.0")
    l2_weight_decay: Decimal = Decimal("0.001")
    decimal_precision: int = 28
    quantize_exponent: Decimal = Decimal("1E-12")


@dataclass(frozen=True)
class StagedMicroGrad:
    """Uncommitted micro-batch gradient held in staging before epoch commit."""

    stage_id: str
    recipe_epoch: int
    sample_count: int
    grad_sum: GradTuple
    canonical_digest: str


@dataclass(frozen=True)
class GradientStepState:
    """Committed weight and exponential-decay velocity state at a recipe epoch."""

    recipe_epoch: int
    weights: GradTuple
    velocity: GradTuple
    step_count: int
    staged_count: int

    def to_dict(self) -> Dict[str, object]:
        """Serialize gradient state to JSON-compatible structure."""
        return {
            "recipe_epoch": self.recipe_epoch,
            "weights": [str(v) for v in self.weights],
            "velocity": [str(v) for v in self.velocity],
            "step_count": self.step_count,
            "staged_count": self.staged_count,
        }


@dataclass(frozen=True)
class AromaStepResult:
    """Outcome of applying one committed exponential-decay gradient step."""

    from_epoch: int
    to_epoch: int
    sample_count: int
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    weights_before: GradTuple
    weights_after: GradTuple
    velocity_after: GradTuple
    mean_grad: GradTuple
