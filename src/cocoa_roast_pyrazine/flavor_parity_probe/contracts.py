"""Contracts for six-mode parity probing, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class ModeExecutionSnapshot:
    """Deterministic output fingerprint captured for one execution mode."""

    mode: str
    sample_count: int
    canonical_digest: str
    grad_mean: Tuple[str, ...]
    weights_after: Tuple[str, ...]
    gate_status: str
    consensus_astringency: float

    def to_dict(self) -> Dict[str, object]:
        """Serialize mode snapshot to JSON-compatible dictionary."""
        return {
            "mode": self.mode,
            "sample_count": self.sample_count,
            "canonical_digest": self.canonical_digest,
            "grad_mean": list(self.grad_mean),
            "weights_after": list(self.weights_after),
            "gate_status": self.gate_status,
            "consensus_astringency": round(self.consensus_astringency, 8),
        }


@dataclass(frozen=True)
class ParityProbeReport:
    """Aggregated comparison across single, micro, full, shuffled, sharded, and padded modes."""

    all_modes_identical: bool
    baseline_digest: str
    modes: Dict[str, ModeExecutionSnapshot] = field(default_factory=dict)
    mismatches: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        """Serialize parity report to JSON-compatible dictionary."""
        return {
            "all_modes_identical": self.all_modes_identical,
            "baseline_digest": self.baseline_digest,
            "mismatches": list(self.mismatches),
            "modes": {name: self.modes[name].to_dict() for name in sorted(self.modes)},
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification report covering parity, fencing, retraction, and rollback checks."""

    passed: bool
    parity_identical: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Serialize fault-replay report to JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "parity_identical": self.parity_identical,
            "checks": dict(sorted(self.checks.items())),
            "details": self.details,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, P95 latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    final_digest: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize benchmark report to JSON-compatible dictionary."""
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "final_digest": self.final_digest,
        }
