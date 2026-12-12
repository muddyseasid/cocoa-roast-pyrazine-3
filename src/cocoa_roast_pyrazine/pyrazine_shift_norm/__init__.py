"""Winsorized-anchor shift-invariant normalization for cocoa roast telemetry."""

from cocoa_roast_pyrazine.pyrazine_shift_norm.contracts import (
    FEATURE_NAMES,
    NormalizedRoastSample,
    OriginFeatureMoments,
    OriginScalingProfile,
    ShiftNormConfig,
    ShiftNormSnapshot,
)
from cocoa_roast_pyrazine.pyrazine_shift_norm.service import (
    PyrazineShiftNormalizer,
    compute_winsorized_moments,
)

__all__ = [
    "FEATURE_NAMES",
    "NormalizedRoastSample",
    "OriginFeatureMoments",
    "OriginScalingProfile",
    "PyrazineShiftNormalizer",
    "ShiftNormConfig",
    "ShiftNormSnapshot",
    "compute_winsorized_moments",
]
