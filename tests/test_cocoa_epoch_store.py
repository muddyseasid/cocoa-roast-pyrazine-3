"""Unit tests for SQLite WAL cocoa epoch store and atomic JSON snapshot mirror."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from cocoa_roast_pyrazine.cocoa_epoch_store import (
    CocoaEpochStore,
    EpochNotFoundError,
    LotKeyConflictError,
    OptimisticConcurrencyError,
    RetractionConflictError,
)


class TestCocoaEpochStore(unittest.TestCase):
    """Verify WAL mode, optimistic locks, idempotency, conflict, retraction, and rollback."""

    def _init_store(self, db_path: str | Path = ":memory:", snapshot_path: str | Path | None = None) -> CocoaEpochStore:
        store = CocoaEpochStore(db_path=db_path, snapshot_path=snapshot_path)
        store.ensure_genesis(
            weights=["-1.25", "0.6", "1.8", "0.95", "42.0"],
            velocity=["0", "0", "0", "0", "0"],
            norm_state={"recipe_epoch": 0, "profiles": {}},
            gate_state={"recipe_epoch": 0, "history": [], "quarantined": {}},
        )
        return store

    def test_wal_journal_mode_and_atomic_json_snapshot_mirror_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "cocoa.sqlite3"
            snap_file = Path(tmp) / "head_snapshot.json"
            store = self._init_store(db_file, snap_file)
            try:
                self.assertEqual(store.journal_mode.lower(), "wal")
                self.assertTrue(snap_file.exists())
                snap = json.loads(snap_file.read_text(encoding="utf-8"))
                self.assertEqual(snap["epoch_id"], 0)
                self.assertEqual(snap["generation"], 1)
            finally:
                store.close()

    def test_idempotent_lot_replay_returns_cached_commit_without_bumping_generation(self) -> None:
        store = self._init_store()
        try:
            first = store.commit_lot(
                "LOT-01", "hash-a", 1, 1, 12, ["0.1", "0.2", "0.3", "0.4", "0.5"],
                ["-1.2", "0.5", "1.7", "0.9", "41.9"], ["0.1", "0.1", "0.1", "0.1", "0.1"],
                1, {"recipe_epoch": 1}, {"recipe_epoch": 1}, "dig-1",
            )
            replay = store.commit_lot(
                "LOT-01", "hash-a", first.checkpoint.generation, 1, 12, ["0.1", "0.2", "0.3", "0.4", "0.5"],
                ["-1.2", "0.5", "1.7", "0.9", "41.9"], ["0.1", "0.1", "0.1", "0.1", "0.1"],
                1, {"recipe_epoch": 1}, {"recipe_epoch": 1}, "dig-1",
            )
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(store.get_state_summary().generation, 2)
        finally:
            store.close()

    def test_lot_key_conflict_raises_when_payload_hash_differs(self) -> None:
        store = self._init_store()
        try:
            store.commit_lot("LOT-01", "hash-orig", 1, 1, 8, ["0"] * 5, ["1"] * 5, ["0"] * 5, 1, {}, {}, "d1")
            with self.assertRaises(LotKeyConflictError):
                store.commit_lot("LOT-01", "hash-tampered", 2, 2, 8, ["0"] * 5, ["1"] * 5, ["0"] * 5, 2, {}, {}, "d2")
        finally:
            store.close()

    def test_optimistic_concurrency_lock_blocks_stale_generation(self) -> None:
        store = self._init_store()
        try:
            store.commit_lot("LOT-01", "h1", 1, 1, 6, ["0"] * 5, ["1"] * 5, ["0"] * 5, 1, {}, {}, "d1")
            with self.assertRaises(OptimisticConcurrencyError):
                store.commit_lot("LOT-02", "h2", 1, 2, 6, ["0"] * 5, ["1"] * 5, ["0"] * 5, 2, {}, {}, "d2")
        finally:
            store.close()

    def test_late_pot_retraction_persists_and_blocks_duplicates(self) -> None:
        store = self._init_store()
        try:
            store.commit_lot("LOT-01", "h1", 1, 1, 12, ["0.1"] * 5, ["1"] * 5, ["0"] * 5, 1, {}, {}, "d1")
            rec = store.record_retraction("LOT-01", "pot-d4", 4, ["0.05"] * 5, reason="over_alkali")
            self.assertEqual(rec.roaster_pot, "POT-D4")
            self.assertEqual(len(store.list_retractions("LOT-01")), 1)
            with self.assertRaises(RetractionConflictError):
                store.record_retraction("LOT-01", "POT-D4", 4, ["0.05"] * 5)
            with self.assertRaises(RetractionConflictError):
                store.record_retraction("LOT-UNKNOWN", "POT-A1", 2, ["0"] * 5)
        finally:
            store.close()

    def test_version_rollback_supersedes_future_commits_and_bumps_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_file = Path(tmp) / "snap.json"
            store = self._init_store(Path(tmp) / "db.sqlite3", snap_file)
            try:
                c1 = store.commit_lot("LOT-01", "h1", 1, 1, 8, ["0"] * 5, ["2"] * 5, ["0.1"] * 5, 1, {}, {}, "d1")
                c2 = store.commit_lot("LOT-02", "h2", c1.checkpoint.generation, 2, 8, ["0"] * 5, ["3"] * 5, ["0.2"] * 5, 2, {}, {}, "d2")
                restored = store.rollback_to_epoch(1, expected_generation=c2.checkpoint.generation)
                self.assertEqual(restored.epoch_id, 1)
                self.assertEqual(restored.generation, c2.checkpoint.generation + 1)
                self.assertEqual(store.get_commit("LOT-02").status, "rolled_back")
                self.assertEqual(store.get_state_summary().rolled_back_lots, 1)
                self.assertEqual(json.loads(snap_file.read_text(encoding="utf-8"))["epoch_id"], 1)
            finally:
                store.close()

    def test_rollback_missing_epoch_or_stale_generation_raises(self) -> None:
        store = self._init_store()
        try:
            with self.assertRaises(EpochNotFoundError):
                store.rollback_to_epoch(99)
            with self.assertRaises(OptimisticConcurrencyError):
                store.rollback_to_epoch(0, expected_generation=999)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
