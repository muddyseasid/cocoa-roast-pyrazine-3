"""SQLite WAL ledger and atomic JSON snapshot mirror for cocoa roast epochs."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Iterator, Mapping, Sequence, Tuple

from cocoa_roast_pyrazine.cocoa_epoch_store.contracts import (
    CommitOutcome,
    EpochCheckpoint,
    EpochNotFoundError,
    LedgerStateSummary,
    LotCommitRecord,
    LotKeyConflictError,
    OptimisticConcurrencyError,
    PotRetractionRecord,
    RetractionConflictError,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), active_epoch INTEGER NOT NULL, generation INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS cocoa_epochs (epoch_id INTEGER PRIMARY KEY, generation INTEGER NOT NULL, weights_json TEXT NOT NULL, velocity_json TEXT NOT NULL, step_count INTEGER NOT NULL, norm_state_json TEXT NOT NULL, gate_state_json TEXT NOT NULL, digest TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS pyrazine_commits (lot_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, generation INTEGER NOT NULL, payload_hash TEXT NOT NULL, sample_count INTEGER NOT NULL, merged_grad_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS retracted_pots (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, lot_key TEXT NOT NULL, roaster_pot TEXT NOT NULL, epoch_id INTEGER NOT NULL, retracted_count INTEGER NOT NULL, delta_grad_json TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL, UNIQUE(lot_key, roaster_pot));"
)


def write_atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write JSON atomically via sibling temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "wb") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class CocoaEpochStore:
    """Transactional SQLite WAL store with optimistic epoch locks and JSON mirror."""

    def __init__(self, db_path: str | Path = ":memory:", snapshot_path: str | Path | None = None) -> None:
        self._db_path = str(db_path)
        self._snapshot_path = Path(snapshot_path) if snapshot_path is not None else None
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        mode_row = cur.execute("PRAGMA journal_mode=WAL;").fetchone()
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA busy_timeout=5000;")
        cur.executescript(SCHEMA_SQL)
        self._journal_mode = str(mode_row[0]) if mode_row else "memory"

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    @property
    def snapshot_path(self) -> Path | None:
        return self._snapshot_path

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            yield cur
            cur.execute("COMMIT;")
        except Exception:
            if self._conn.in_transaction:
                cur.execute("ROLLBACK;")
            raise

    def ensure_genesis(
        self, weights: Sequence[str], velocity: Sequence[str],
        norm_state: Mapping[str, object], gate_state: Mapping[str, object], digest: str = "genesis",
    ) -> EpochCheckpoint:
        """Initialize epoch 0 idempotently if ledger is empty."""
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT active_epoch FROM ledger_meta WHERE singleton_id = 1;").fetchone()
            if row is not None:
                active = int(row["active_epoch"])
            else:
                active = 0
                cur.execute("INSERT INTO ledger_meta (singleton_id, active_epoch, generation) VALUES (1, 0, 1);")
                cur.execute(
                    "INSERT INTO cocoa_epochs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                    (0, 1, json.dumps(list(weights)), json.dumps(list(velocity)), 0, json.dumps(dict(norm_state), sort_keys=True), json.dumps(dict(gate_state), sort_keys=True), digest, _utc_now()),
                )
        ckpt = self.get_checkpoint(active)
        self._mirror_snapshot(ckpt)
        return ckpt

    def commit_lot(
        self, lot_key: str, payload_hash: str, expected_generation: int, new_epoch_id: int,
        sample_count: int, merged_grad: Sequence[str], weights: Sequence[str], velocity: Sequence[str],
        step_count: int, norm_state: Mapping[str, object], gate_state: Mapping[str, object], digest: str,
    ) -> CommitOutcome:
        """Atomically persist a committed lot with idempotency and optimistic generation lock."""
        replay_outcome: CommitOutcome | None = None
        with self._immediate_tx() as cur:
            existing = cur.execute("SELECT * FROM pyrazine_commits WHERE lot_key = ?;", (lot_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) != payload_hash:
                    raise LotKeyConflictError(f"lot_key '{lot_key}' payload hash conflict")
                commit_rec = self._to_commit(existing)
                ckpt_row = cur.execute("SELECT * FROM cocoa_epochs WHERE epoch_id = ?;", (commit_rec.epoch_id,)).fetchone()
                if ckpt_row is None:
                    raise EpochNotFoundError(f"epoch {commit_rec.epoch_id} missing")
                replay_outcome = CommitOutcome(self._to_checkpoint(ckpt_row), commit_rec, idempotent_replay=True)
            else:
                meta = cur.execute("SELECT generation FROM ledger_meta WHERE singleton_id = 1;").fetchone()
                if meta is None or int(meta["generation"]) != int(expected_generation):
                    curr = None if meta is None else int(meta["generation"])
                    raise OptimisticConcurrencyError(f"generation mismatch: expected {expected_generation}, current {curr}")
                next_gen, now = int(meta["generation"]) + 1, _utc_now()
                cur.execute(
                    "INSERT OR REPLACE INTO cocoa_epochs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);",
                    (int(new_epoch_id), next_gen, json.dumps(list(weights)), json.dumps(list(velocity)), int(step_count), json.dumps(dict(norm_state), sort_keys=True), json.dumps(dict(gate_state), sort_keys=True), digest, now),
                )
                cur.execute(
                    "INSERT INTO pyrazine_commits VALUES (?, ?, ?, ?, ?, ?, 'committed', ?);",
                    (lot_key, int(new_epoch_id), next_gen, payload_hash, int(sample_count), json.dumps(list(merged_grad)), now),
                )
                cur.execute("UPDATE ledger_meta SET active_epoch = ?, generation = ? WHERE singleton_id = 1;", (int(new_epoch_id), next_gen))

        if replay_outcome is not None:
            return replay_outcome
        ckpt, commit_rec = self.get_checkpoint(int(new_epoch_id)), self.get_commit(lot_key)
        assert commit_rec is not None
        self._mirror_snapshot(ckpt)
        return CommitOutcome(ckpt, commit_rec, idempotent_replay=False)

    def record_retraction(
        self, lot_key: str, roaster_pot: str, retracted_count: int,
        delta_grad: Sequence[str], reason: str = "late_pot_retraction",
    ) -> PotRetractionRecord:
        """Persist a late pot retraction delta against an active committed lot."""
        pot = roaster_pot.strip().upper()
        with self._immediate_tx() as cur:
            row = cur.execute("SELECT epoch_id, status FROM pyrazine_commits WHERE lot_key = ?;", (lot_key,)).fetchone()
            if row is None or str(row["status"]) != "committed":
                raise RetractionConflictError(f"cannot retract pot '{pot}': lot_key '{lot_key}' inactive")
            if cur.execute("SELECT 1 FROM retracted_pots WHERE lot_key = ? AND roaster_pot = ?;", (lot_key, pot)).fetchone():
                raise RetractionConflictError(f"pot '{pot}' already retracted for lot_key '{lot_key}'")
            now, epoch_id = _utc_now(), int(row["epoch_id"])
            cur.execute(
                "INSERT INTO retracted_pots (lot_key, roaster_pot, epoch_id, retracted_count, delta_grad_json, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?);",
                (lot_key, pot, epoch_id, int(retracted_count), json.dumps(list(delta_grad)), reason, now),
            )
            ret_id = int(cur.lastrowid)
        return PotRetractionRecord(ret_id, lot_key, pot, epoch_id, int(retracted_count), tuple(str(v) for v in delta_grad), reason, now)

    def rollback_to_epoch(self, target_epoch: int, expected_generation: int | None = None) -> EpochCheckpoint:
        """Roll back active pointer to target_epoch, fencing commits and bumping generation."""
        with self._immediate_tx() as cur:
            meta = cur.execute("SELECT generation FROM ledger_meta WHERE singleton_id = 1;").fetchone()
            if meta is None:
                raise EpochNotFoundError("ledger not initialized")
            curr_gen = int(meta["generation"])
            if expected_generation is not None and curr_gen != int(expected_generation):
                raise OptimisticConcurrencyError(f"rollback generation mismatch: expected {expected_generation}, current {curr_gen}")
            if cur.execute("SELECT 1 FROM cocoa_epochs WHERE epoch_id = ?;", (int(target_epoch),)).fetchone() is None:
                raise EpochNotFoundError(f"target epoch {target_epoch} not found")
            next_gen = curr_gen + 1
            cur.execute("UPDATE pyrazine_commits SET status = 'rolled_back' WHERE epoch_id > ?;", (int(target_epoch),))
            cur.execute("DELETE FROM cocoa_epochs WHERE epoch_id > ?;", (int(target_epoch),))
            cur.execute("UPDATE cocoa_epochs SET generation = ? WHERE epoch_id = ?;", (next_gen, int(target_epoch)))
            cur.execute("UPDATE ledger_meta SET active_epoch = ?, generation = ? WHERE singleton_id = 1;", (int(target_epoch), next_gen))
        ckpt = self.get_checkpoint(int(target_epoch))
        self._mirror_snapshot(ckpt)
        return ckpt

    def get_checkpoint(self, epoch_id: int) -> EpochCheckpoint:
        row = self._conn.execute("SELECT * FROM cocoa_epochs WHERE epoch_id = ?;", (int(epoch_id),)).fetchone()
        if row is None:
            raise EpochNotFoundError(f"epoch {epoch_id} not found")
        return self._to_checkpoint(row)

    def get_commit(self, lot_key: str) -> LotCommitRecord | None:
        row = self._conn.execute("SELECT * FROM pyrazine_commits WHERE lot_key = ?;", (lot_key,)).fetchone()
        return None if row is None else self._to_commit(row)

    def list_retractions(self, lot_key: str | None = None) -> Tuple[PotRetractionRecord, ...]:
        sql = "SELECT * FROM retracted_pots ORDER BY retraction_id ASC;" if lot_key is None else "SELECT * FROM retracted_pots WHERE lot_key = ? ORDER BY retraction_id ASC;"
        rows = self._conn.execute(sql, () if lot_key is None else (lot_key,)).fetchall()
        return tuple(
            PotRetractionRecord(int(r["retraction_id"]), str(r["lot_key"]), str(r["roaster_pot"]), int(r["epoch_id"]), int(r["retracted_count"]), tuple(json.loads(r["delta_grad_json"])), str(r["reason"]), str(r["created_at"]))
            for r in rows
        )

    def get_state_summary(self) -> LedgerStateSummary:
        meta = self._conn.execute("SELECT active_epoch, generation FROM ledger_meta WHERE singleton_id = 1;").fetchone()
        if meta is None:
            raise EpochNotFoundError("ledger genesis not initialized")
        active_epoch, generation = int(meta["active_epoch"]), int(meta["generation"])
        committed = int(self._conn.execute("SELECT COUNT(*) FROM pyrazine_commits WHERE status = 'committed';").fetchone()[0])
        rolled_back = int(self._conn.execute("SELECT COUNT(*) FROM pyrazine_commits WHERE status = 'rolled_back';").fetchone()[0])
        retracted = int(self._conn.execute("SELECT COUNT(*) FROM retracted_pots;").fetchone()[0])
        return LedgerStateSummary(active_epoch, generation, committed, rolled_back, retracted, self._journal_mode, self.get_checkpoint(active_epoch))

    def _mirror_snapshot(self, checkpoint: EpochCheckpoint) -> None:
        if self._snapshot_path is not None:
            write_atomic_json(self._snapshot_path, checkpoint.to_dict())

    def _to_checkpoint(self, row: sqlite3.Row) -> EpochCheckpoint:
        return EpochCheckpoint(
            int(row["epoch_id"]), int(row["generation"]),
            tuple(str(v) for v in json.loads(row["weights_json"])),
            tuple(str(v) for v in json.loads(row["velocity_json"])),
            int(row["step_count"]), json.loads(row["norm_state_json"]),
            json.loads(row["gate_state_json"]), str(row["digest"]), str(row["created_at"]),
        )

    def _to_commit(self, row: sqlite3.Row) -> LotCommitRecord:
        return LotCommitRecord(
            str(row["lot_key"]), int(row["epoch_id"]), int(row["generation"]), str(row["payload_hash"]),
            int(row["sample_count"]), tuple(str(v) for v in json.loads(row["merged_grad_json"])),
            str(row["status"]), str(row["created_at"]),
        )
