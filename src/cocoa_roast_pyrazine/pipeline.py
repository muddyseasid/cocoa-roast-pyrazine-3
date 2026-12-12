"""End-to-end orchestration pipeline for cocoa roast pyrazine retention alignment."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import threading
from typing import Dict, Mapping, Sequence

from cocoa_roast_pyrazine.alkali_shard_merge.contracts import ShardMergeConfig, ShardPartitionState
from cocoa_roast_pyrazine.alkali_shard_merge.service import AlkaliShardMerger
from cocoa_roast_pyrazine.aroma_grad_step.contracts import AromaStepConfig
from cocoa_roast_pyrazine.aroma_grad_step.service import AromaGradStepper
from cocoa_roast_pyrazine.astringent_gate.contracts import AstringencyGateConfig
from cocoa_roast_pyrazine.astringent_gate.service import AstringentDriftGate
from cocoa_roast_pyrazine.cocoa_epoch_store.service import CocoaEpochStore
from cocoa_roast_pyrazine.flavor_parity_probe.service import (
    FlavorParityProber,
    generate_synthetic_roast_lot,
)
from cocoa_roast_pyrazine.nibs_roast_slice.contracts import RoastSlicePolicy, RoastTelemetryRow
from cocoa_roast_pyrazine.nibs_roast_slice.service import NibsRoastSlicer
from cocoa_roast_pyrazine.pyrazine_shift_norm.contracts import ShiftNormConfig
from cocoa_roast_pyrazine.pyrazine_shift_norm.service import PyrazineShiftNormalizer


@dataclass(frozen=True)
class CocoaPipelineConfig:
    """Top-level configuration aggregating all stage policies and storage paths."""

    db_path: str = ":memory:"
    snapshot_path: str | None = None
    cutoff_ts: float = 100000.0
    micro_batch_size: int = 4
    learning_rate: str = "0.015"
    decay_beta: str = "0.80"
    max_grad_norm: str = "5.0"
    winsor_fraction: float = 0.10
    hard_astringency_limit: float = 6.5


def load_default_config(config_path: Path | None = None) -> CocoaPipelineConfig:
    """Load pipeline defaults from config/defaults.json if present."""
    candidate = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    if not candidate.exists():
        return CocoaPipelineConfig()
    data = json.loads(candidate.read_text(encoding="utf-8"))
    return CocoaPipelineConfig(
        db_path=str(data.get("db_path", ":memory:")),
        snapshot_path=data.get("snapshot_path"),
        cutoff_ts=float(data.get("cutoff_ts", 100000.0)),
        micro_batch_size=int(data.get("micro_batch_size", 4)),
        learning_rate=str(data.get("learning_rate", "0.015")),
        decay_beta=str(data.get("decay_beta", "0.80")),
        max_grad_norm=str(data.get("max_grad_norm", "5.0")),
        winsor_fraction=float(data.get("winsor_fraction", 0.10)),
        hard_astringency_limit=float(data.get("hard_astringency_limit", 6.5)),
    )


class CocoaPyrazinePipeline:
    """Thread-safe coordinator connecting telemetry slicing, alignment, stepping, and WAL storage."""

    def __init__(self, config: CocoaPipelineConfig | None = None) -> None:
        self._config = config or CocoaPipelineConfig()
        self._lock = threading.RLock()
        self._slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=self._config.cutoff_ts))
        self._normalizer = PyrazineShiftNormalizer(
            ShiftNormConfig(winsor_fraction=self._config.winsor_fraction), initial_epoch=0
        )
        self._merger = AlkaliShardMerger(ShardMergeConfig())
        self._stepper = AromaGradStepper(
            AromaStepConfig(
                learning_rate=Decimal(self._config.learning_rate),
                decay_beta=Decimal(self._config.decay_beta),
                max_grad_norm=Decimal(self._config.max_grad_norm),
            ),
            initial_epoch=0,
        )
        self._gate = AstringentDriftGate(
            AstringencyGateConfig(hard_astringency_limit=self._config.hard_astringency_limit),
            initial_epoch=0,
        )
        self._store = CocoaEpochStore(self._config.db_path, self._config.snapshot_path)
        self._prober = FlavorParityProber(cutoff_ts=self._config.cutoff_ts)
        self._lot_shards: Dict[str, tuple[ShardPartitionState, ...]] = {}

        ckpt = self._store.ensure_genesis(
            weights=[str(w) for w in self._stepper.weights],
            velocity=[str(v) for v in self._stepper.velocity],
            norm_state=self._normalizer.snapshot_state(),
            gate_state=self._gate.snapshot_state(),
        )
        self._sync_modules_from_checkpoint(ckpt)

    def close(self) -> None:
        """Close underlying SQLite store cleanly."""
        with self._lock:
            self._store.close()

    def commit_lot(
        self,
        lot_key: str,
        rows: Sequence[RoastTelemetryRow | Mapping[str, object]],
        cutoff_ts: float | None = None,
        fit_origins: bool = False,
        expected_generation: int | None = None,
    ) -> Dict[str, object]:
        """Slice, normalize, pairwise-merge, gate, step, and transactionally commit a roast lot."""
        if not lot_key.strip():
            raise ValueError("lot_key must be non-empty")
        with self._lock:
            slicer = self._slicer if cutoff_ts is None else self._slicer.with_cutoff(cutoff_ts)
            typed_rows = tuple(
                r if isinstance(r, RoastTelemetryRow) else slicer.parse_raw_payload([r], lot_key)[0]
                for r in rows
            )
            payload_hash = self._hash_lot_payload(typed_rows)
            existing = self._store.get_commit(lot_key)
            if existing is not None:
                outcome = self._store.commit_lot(
                    lot_key, payload_hash, expected_generation or existing.generation,
                    existing.epoch_id, existing.sample_count, existing.merged_grad,
                    [], [], 0, {}, {}, payload_hash,
                )
                return {
                    "lot_key": lot_key,
                    "idempotent_replay": outcome.idempotent_replay,
                    "epoch_id": outcome.checkpoint.epoch_id,
                    "generation": outcome.checkpoint.generation,
                    "sample_count": outcome.commit.sample_count,
                    "digest": outcome.checkpoint.digest,
                    "weights": list(outcome.checkpoint.weights),
                }

            summary = self._store.get_state_summary()
            target_gen = summary.generation if expected_generation is None else int(expected_generation)
            if target_gen != summary.generation:
                self._store.commit_lot(
                    lot_key, payload_hash, target_gen, summary.active_epoch + 1, 0,
                    ["0", "0", "0", "0", "0"], [], [], 0, {}, {}, payload_hash,
                )

            slice_report = slicer.slice_batch(typed_rows)
            active_epoch = self._stepper.recipe_epoch
            if fit_origins and slice_report.accepted:
                self._normalizer.fit_all_origins(slice_report.accepted, recipe_epoch=active_epoch)

            micro_batches = slicer.build_micro_batches(slice_report.accepted, self._config.micro_batch_size)
            shards = tuple(
                self._merger.build_shard(
                    f"{lot_key}-mb-{idx}",
                    self._normalizer.normalize_batch(batch, recipe_epoch=active_epoch),
                    self._stepper.weights,
                    recipe_epoch=active_epoch,
                )
                for idx, batch in enumerate(micro_batches)
            )
            reduction = self._merger.merge_shards(shards, recipe_epoch=active_epoch)
            gate_dec = self._gate.evaluate_reduction(reduction, advance_epoch_to=active_epoch + 1)
            step_res = self._stepper.apply_reduction(reduction)
            self._normalizer.advance_epoch(step_res.to_epoch)

            outcome = self._store.commit_lot(
                lot_key=lot_key,
                payload_hash=payload_hash,
                expected_generation=target_gen,
                new_epoch_id=step_res.to_epoch,
                sample_count=reduction.sample_count,
                merged_grad=reduction.grad_mean_strings(),
                weights=[str(w) for w in step_res.weights_after],
                velocity=[str(v) for v in step_res.velocity_after],
                step_count=self._stepper.snapshot_state().step_count,
                norm_state=self._normalizer.snapshot_state(),
                gate_state=self._gate.snapshot_state(),
                digest=reduction.canonical_digest,
            )
            self._lot_shards[lot_key] = shards
            return {
                "lot_key": lot_key,
                "idempotent_replay": outcome.idempotent_replay,
                "epoch_id": outcome.checkpoint.epoch_id,
                "generation": outcome.checkpoint.generation,
                "sample_count": reduction.sample_count,
                "dropped": {
                    "padding": slice_report.padding_dropped,
                    "causal": slice_report.causal_dropped,
                    "sentinel": slice_report.sentinel_dropped,
                    "duplicate": slice_report.duplicate_dropped,
                },
                "digest": reduction.canonical_digest,
                "weights": list(outcome.checkpoint.weights),
                "gate": gate_dec.to_dict(),
            }

    def retract_pot(self, lot_key: str, roaster_pot: str, reason: str = "late_pot_retraction") -> Dict[str, object]:
        """Compute exact retraction delta for a committed lot and persist it in the WAL ledger."""
        with self._lock:
            commit_rec = self._store.get_commit(lot_key)
            if commit_rec is None:
                raise KeyError(f"lot_key '{lot_key}' not found")
            shards = self._lot_shards.get(lot_key, ())
            prior = [r.roaster_pot for r in self._store.list_retractions(lot_key)]
            delta = self._merger.retract_pot(shards, roaster_pot, recipe_epoch=max(0, commit_rec.epoch_id - 1), already_excluded=prior)
            persisted = self._store.record_retraction(
                lot_key, roaster_pot, delta.retracted_count, [str(v) for v in delta.removed_grad_sum], reason
            )
            return {
                "retraction_id": persisted.retraction_id,
                "lot_key": persisted.lot_key,
                "roaster_pot": persisted.roaster_pot,
                "retracted_count": persisted.retracted_count,
                "removed_grad_sum": list(persisted.delta_grad),
                "updated_digest": delta.updated_reduction.canonical_digest,
            }

    def rollback_epoch(self, target_epoch: int, expected_generation: int | None = None) -> Dict[str, object]:
        """Atomically roll back ledger and reset normalizer, stepper, and drift gate."""
        with self._lock:
            restored = self._store.rollback_to_epoch(target_epoch, expected_generation=expected_generation)
            self._sync_modules_from_checkpoint(restored)
            return {
                "rolled_back_to_epoch": restored.epoch_id,
                "generation": restored.generation,
                "weights": list(restored.weights),
                "staged_grads_wiped": self._stepper.staged_count == 0,
                "quarantined_pots": list(self._gate.quarantined_pots),
            }

    def get_state(self) -> Dict[str, object]:
        """Return live state across WAL ledger, stepper, normalizer, and drift gate."""
        with self._lock:
            summary = self._store.get_state_summary()
            return {
                "active_epoch": summary.active_epoch,
                "generation": summary.generation,
                "journal_mode": summary.journal_mode,
                "committed_lots": summary.committed_lots,
                "rolled_back_lots": summary.rolled_back_lots,
                "retracted_pots": summary.retracted_pots,
                "stepper": self._stepper.snapshot_state().to_dict(),
                "quarantined_pots": list(self._gate.quarantined_pots),
                "digest": summary.checkpoint.digest,
            }

    def run_parity(self, count: int = 24, micro_batch_size: int = 3) -> Dict[str, object]:
        """Run six-mode numerical parity check on deterministic cocoa roast data."""
        rows = generate_synthetic_roast_lot(count=max(6, int(count)))
        return self._prober.run_six_mode_parity(rows=rows, micro_batch_size=micro_batch_size).to_dict()

    def run_fault_replay(self) -> Dict[str, object]:
        """Run full fault-replay verification suite."""
        return self._prober.run_fault_replay().to_dict()

    def run_benchmark(self, items: int = 400, batches: int = 10) -> Dict[str, object]:
        """Run bounded-memory tracemalloc benchmark."""
        return self._prober.run_benchmark(items=items, batches=batches).to_dict()

    def _sync_modules_from_checkpoint(self, ckpt) -> None:
        self._normalizer.reset_to_epoch(ckpt.epoch_id, ckpt.norm_state)
        self._stepper.reset_to_epoch(ckpt.epoch_id, ckpt.weights, ckpt.velocity, ckpt.step_count)
        self._gate.reset_to_epoch(ckpt.epoch_id, ckpt.gate_state)

    @staticmethod
    def _hash_lot_payload(rows: Sequence[RoastTelemetryRow]) -> str:
        serialized = [
            [r.roaster_pot, r.bean_origin, r.sample_seq, r.event_ts, r.k2co3_pct, r.moisture_pct, r.pot_temp_c, r.dwell_sec, r.pyrazine_ppm, r.is_padding]
            for r in rows
        ]
        return hashlib.sha256(json.dumps(serialized, separators=(",", ":")).encode("utf-8")).hexdigest()
