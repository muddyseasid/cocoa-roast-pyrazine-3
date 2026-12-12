"""Exponential-decay micro-batch gradient step with epoch fencing and rollback wipe."""

from cocoa_roast_pyrazine.aroma_grad_step.contracts import (
    AromaStepConfig,
    AromaStepResult,
    EpochFenceError,
    GradientStepState,
    StagedMicroGrad,
)
from cocoa_roast_pyrazine.aroma_grad_step.service import (
    AromaGradStepper,
    clip_l2_decimal,
    l2_norm_decimal,
)

__all__ = [
    "AromaGradStepper",
    "AromaStepConfig",
    "AromaStepResult",
    "EpochFenceError",
    "GradientStepState",
    "StagedMicroGrad",
    "clip_l2_decimal",
    "l2_norm_decimal",
]
