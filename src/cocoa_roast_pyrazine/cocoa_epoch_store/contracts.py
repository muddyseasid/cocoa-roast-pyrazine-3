"""Contracts and exceptions for the SQLite WAL cocoa epoch ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


class OptimisticConcurrencyError(RuntimeError):
    """Raised when a commit or rollback fails optimistic generation verification."""


class LotKeyConflictError(RuntimeError):
    """Raised when a lot_key is resubmitted with a different payload digest."""


class EpochNotFoundError(KeyError):
    """Raised when requesting or rolling back to a non-existent epoch."""


class RetractionConflictError(RuntimeError):
    """Raised when attempting to retract an unknown lot or duplicate pot."""


@dataclass(frozen=True)
class EpochCheckpoint:
    """Committed recipe epoch snapshot persisted in SQLite and optional JSON mirror."""

    epoch_id: int
    generation: int
    weights: Tuple[str, ...]
    velocity: Tuple[str, ...]
    step_count: int
    norm_state: Dict[str, object]
    gate_state: Dict[str, object]
    digest: str
    created_at: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "epoch_id": self.epoch_id, "generation": self.generation,
            "weights": list(self.weights), "velocity": list(self.velocity),
            "step_count": self.step_count, "norm_state": self.norm_state,
            "gate_state": self.gate_state, "digest": self.digest, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class LotCommitRecord:
    """Committed roast lot metadata keyed idempotently by lot_key."""

    lot_key: str
    epoch_id: int
    generation: int
    payload_hash: str
    sample_count: int
    merged_grad: Tuple[str, ...]
    status: str
    created_at: str


@dataclass(frozen=True)
class PotRetractionRecord:
    """Persisted record of a late-arriving roaster pot retraction."""

    retraction_id: int
    lot_key: str
    roaster_pot: str
    epoch_id: int
    retracted_count: int
    delta_grad: Tuple[str, ...]
    reason: str
    created_at: str


@dataclass(frozen=True)
class CommitOutcome:
    """Return object for commit_lot indicating fresh write vs idempotent replay."""

    checkpoint: EpochCheckpoint
    commit: LotCommitRecord
    idempotent_replay: bool


@dataclass(frozen=True)
class LedgerStateSummary:
    """Current active head state and counts across ledger tables."""

    active_epoch: int
    generation: int
    committed_lots: int
    rolled_back_lots: int
    retracted_pots: int
    journal_mode: str
    checkpoint: EpochCheckpoint
