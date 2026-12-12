"""Six-mode parity verification, fault-replay, and bounded-memory benchmarking."""

from cocoa_roast_pyrazine.flavor_parity_probe.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityProbeReport,
)
from cocoa_roast_pyrazine.flavor_parity_probe.service import (
    FlavorParityProber,
    generate_synthetic_roast_lot,
)

__all__ = [
    "BenchmarkReport",
    "FaultReplayReport",
    "FlavorParityProber",
    "ModeExecutionSnapshot",
    "ParityProbeReport",
    "generate_synthetic_roast_lot",
]
