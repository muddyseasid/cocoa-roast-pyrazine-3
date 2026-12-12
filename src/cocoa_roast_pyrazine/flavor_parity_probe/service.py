"""Six-mode numerical parity prober, fault-replay runner, and tracemalloc benchmark."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Dict, List, Sequence, Tuple

from cocoa_roast_pyrazine.alkali_shard_merge.service import AlkaliShardMerger
from cocoa_roast_pyrazine.aroma_grad_step.contracts import EpochFenceError
from cocoa_roast_pyrazine.aroma_grad_step.service import AromaGradStepper
from cocoa_roast_pyrazine.astringent_gate.contracts import GateEpochFenceError
from cocoa_roast_pyrazine.astringent_gate.service import AstringentDriftGate
from cocoa_roast_pyrazine.cocoa_epoch_store.contracts import (
    LotKeyConflictError,
    OptimisticConcurrencyError,
)
from cocoa_roast_pyrazine.cocoa_epoch_store.service import CocoaEpochStore
from cocoa_roast_pyrazine.flavor_parity_probe.contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityProbeReport,
)
from cocoa_roast_pyrazine.nibs_roast_slice.contracts import RoastSlicePolicy, RoastTelemetryRow
from cocoa_roast_pyrazine.nibs_roast_slice.service import NibsRoastSlicer, partition_by_pot
from cocoa_roast_pyrazine.pyrazine_shift_norm.service import PyrazineShiftNormalizer


def generate_synthetic_roast_lot(
    count: int = 24,
    lot_id: str = "LOT-COCOA-01",
    seed: int = 1510,
    include_over_alkali_pot: bool = False,
) -> Tuple[RoastTelemetryRow, ...]:
    """Generate deterministic multi-pot cocoa nibs alkalizing and roasting telemetry."""
    rng = random.Random(seed)
    pots = ("POT-A1", "POT-B2", "POT-C3", "POT-D4")
    origins = ("ghana_forastero", "ecuador_arriba", "madagascar_criollo")
    rows: List[RoastTelemetryRow] = []
    for idx in range(count):
        pot, origin = pots[idx % len(pots)], origins[idx % len(origins)]
        k2co3 = round(1.8 + rng.uniform(0.0, 1.1), 4)
        moisture = round(5.0 + rng.uniform(0.0, 3.2), 4)
        temp_c = round(128.0 + rng.uniform(0.0, 12.0), 4)
        dwell = round(920.0 + rng.uniform(0.0, 360.0), 3)
        pyrazine = round(48.0 - 2.4 * k2co3 + 0.14 * (temp_c - 125.0) + rng.uniform(-1.5, 1.5), 4)
        if include_over_alkali_pot and pot == "POT-D4":
            k2co3, temp_c, pyrazine = 5.8, 152.0, 18.0
        rows.append(
            RoastTelemetryRow(
                pot, origin, idx + 1, float(100 + idx * 5), k2co3, moisture, temp_c, dwell, max(1.0, pyrazine), lot_id, False
            )
        )
    return tuple(rows)


class FlavorParityProber:
    """Verifies six-mode numerical parity, rollback fencing, and bounded memory."""

    def __init__(self, cutoff_ts: float = 100000.0) -> None:
        self._cutoff_ts = float(cutoff_ts)

    def run_six_mode_parity(
        self, rows: Sequence[RoastTelemetryRow] | None = None, micro_batch_size: int = 3
    ) -> ParityProbeReport:
        """Execute single, micro, full, shuffled, sharded, and padded modes and compare outputs."""
        base = tuple(rows) if rows is not None else generate_synthetic_roast_lot(count=24)
        shuffled = list(base)
        random.Random(151099).shuffle(shuffled)

        padded: List[RoastTelemetryRow] = []
        for idx, row in enumerate(base):
            padded.append(row)
            if idx % 4 == 0:
                padded.append(RoastTelemetryRow("POT-PAD", "ghana_forastero", 9000 + idx, row.event_ts, 0.0, 0.0, 0.0, 0.0, 0.0, row.lot_id, True))
            if idx % 7 == 0:
                padded.append(RoastTelemetryRow("POT-NAN", "ecuador_arriba", 9500 + idx, row.event_ts, math.nan, 6.0, math.inf, 900.0, 35.0, row.lot_id, False))

        micro = max(2, micro_batch_size)
        snapshots = {
            "single": self._execute_mode("single", base, batch_size=1),
            "micro": self._execute_mode("micro", base, batch_size=micro),
            "full": self._execute_mode("full", base, batch_size=max(1, len(base))),
            "shuffled": self._execute_mode("shuffled", shuffled, batch_size=micro),
            "sharded": self._execute_sharded_mode("sharded", base),
            "padded": self._execute_mode("padded", padded, batch_size=micro),
        }
        ref = snapshots["full"]
        mismatches = tuple(
            name for name, snap in sorted(snapshots.items())
            if (snap.canonical_digest, snap.grad_mean, snap.weights_after, snap.gate_status, snap.sample_count)
            != (ref.canonical_digest, ref.grad_mean, ref.weights_after, ref.gate_status, ref.sample_count)
        )
        return ParityProbeReport(len(mismatches) == 0, ref.canonical_digest, snapshots, mismatches)

    def run_fault_replay(self) -> FaultReplayReport:
        """Exercise six-mode parity, idempotency, conflict, stale fence, retraction, and rollback."""
        parity = self.run_six_mode_parity()
        checks: Dict[str, bool] = {"six_mode_parity": parity.all_modes_identical}
        details: Dict[str, object] = {"parity_digest": parity.baseline_digest}

        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=self._cutoff_ts))
        norm, merger = PyrazineShiftNormalizer(initial_epoch=0), AlkaliShardMerger()
        stepper, gate = AromaGradStepper(initial_epoch=0), AstringentDriftGate(initial_epoch=0)
        store = CocoaEpochStore(db_path=":memory:")
        try:
            store.ensure_genesis(
                [str(w) for w in stepper.weights], [str(v) for v in stepper.velocity],
                norm.snapshot_state(), gate.snapshot_state(),
            )
            lot_rows = generate_synthetic_roast_lot(count=16, lot_id="LOT-F1", include_over_alkali_pot=True)
            cleaned = slicer.slice_batch(lot_rows).accepted
            norm.fit_all_origins(cleaned, recipe_epoch=0)
            normalized = norm.normalize_batch(cleaned, recipe_epoch=0)
            shard = merger.build_shard("lot-f1", normalized, stepper.weights, recipe_epoch=0)
            red = merger.merge_shards([shard], recipe_epoch=0)
            gate_dec = gate.evaluate_reduction(red, advance_epoch_to=1)
            step = stepper.apply_reduction(red)
            norm.advance_epoch(1)

            gen0 = store.get_state_summary().generation
            w_str, v_str = [str(w) for w in step.weights_after], [str(v) for v in step.velocity_after]
            first = store.commit_lot(
                "LOT-F1", red.canonical_digest, gen0, step.to_epoch, red.sample_count, red.grad_mean_strings(),
                w_str, v_str, stepper.snapshot_state().step_count, norm.snapshot_state(), gate.snapshot_state(), red.canonical_digest,
            )
            replay = store.commit_lot(
                "LOT-F1", red.canonical_digest, first.checkpoint.generation, step.to_epoch, red.sample_count, red.grad_mean_strings(),
                w_str, v_str, stepper.snapshot_state().step_count, norm.snapshot_state(), gate.snapshot_state(), red.canonical_digest,
            )
            checks["idempotent_replay"] = replay.idempotent_replay and not first.idempotent_replay
            checks["lot_key_conflict_rejected"] = self._raises(
                LotKeyConflictError, store.commit_lot, "LOT-F1", "tampered", first.checkpoint.generation,
                2, 1, red.grad_mean_strings(), w_str, v_str, 2, norm.snapshot_state(), gate.snapshot_state(), "tampered",
            )

            retraction = merger.retract_pot([shard], "POT-D4", recipe_epoch=0)
            rec = store.record_retraction("LOT-F1", "POT-D4", retraction.retracted_count, [str(v) for v in retraction.removed_grad_sum])
            checks["late_pot_retraction"] = rec.retracted_count > 0 and "POT-D4" in retraction.updated_reduction.retracted_pots

            shard_e1 = merger.build_shard("staged-e1", normalized, stepper.weights, recipe_epoch=1)
            red_e1 = merger.merge_shards([shard_e1], recipe_epoch=1)
            stepper.stage_reduction("stage-e1", red_e1)
            stale_gen = first.checkpoint.generation

            restored = store.rollback_to_epoch(0, expected_generation=stale_gen)
            norm.reset_to_epoch(restored.epoch_id, restored.norm_state)
            stepper.reset_to_epoch(restored.epoch_id, restored.weights, restored.velocity, restored.step_count)
            gate.reset_to_epoch(restored.epoch_id, restored.gate_state)

            checks["rollback_wipes_staged_grads"] = stepper.staged_count == 0 and stepper.recipe_epoch == 0
            checks["rollback_clears_quarantine"] = len(gate.quarantined_pots) == 0 and "POT-D4" in gate_dec.quarantined_pots
            checks["rollback_fences_stale_writers"] = (
                self._raises(EpochFenceError, stepper.stage_reduction, "stale", red_e1)
                and self._raises(GateEpochFenceError, gate.evaluate_reduction, red_e1)
                and self._raises(
                    OptimisticConcurrencyError, store.commit_lot, "LOT-STALE", "abc", stale_gen, 1, 1,
                    red.grad_mean_strings(), restored.weights, restored.velocity, 1, norm.snapshot_state(), gate.snapshot_state(), "abc",
                )
            )
            details["rolled_back_generation"] = restored.generation
        finally:
            store.close()

        return FaultReplayReport(all(checks.values()), parity.all_modes_identical, checks, details)

    def run_benchmark(self, items: int = 400, batches: int = 10) -> BenchmarkReport:
        """Measure streaming throughput, P95 batch latency, and tracemalloc peak memory."""
        item_count = max(4, int(items))
        batch_count = max(1, min(int(batches), item_count))
        per_batch = max(1, item_count // batch_count)

        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=float(item_count * 10 + 1000)))
        norm, merger, stepper = PyrazineShiftNormalizer(initial_epoch=0), AlkaliShardMerger(), AromaGradStepper(initial_epoch=0)
        latencies_ms: List[float] = []
        final_digest, processed = "", 0

        tracemalloc.start()
        t_start = time.perf_counter()
        try:
            for b_idx in range(batch_count):
                count_now = item_count - processed if b_idx == batch_count - 1 else per_batch
                if count_now <= 0:
                    break
                b_start = time.perf_counter()
                rows = generate_synthetic_roast_lot(count_now, f"BENCH-{b_idx:03d}", seed=1510 + b_idx)
                cleaned = slicer.slice_batch(rows).accepted
                normalized = norm.normalize_batch(cleaned, recipe_epoch=stepper.recipe_epoch)
                shard = merger.build_shard(f"bench-{b_idx}", normalized, stepper.weights, stepper.recipe_epoch)
                red = merger.merge_shards([shard], recipe_epoch=stepper.recipe_epoch)
                stepper.apply_reduction(red)
                norm.advance_epoch(stepper.recipe_epoch)
                final_digest = red.canonical_digest
                latencies_ms.append((time.perf_counter() - b_start) * 1000.0)
                processed += count_now
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        sorted_lat = sorted(latencies_ms) if latencies_ms else [0.0]
        p95_idx = min(len(sorted_lat) - 1, max(0, int(math.ceil(0.95 * len(sorted_lat))) - 1))
        throughput = (processed / (elapsed_ms / 1000.0)) if elapsed_ms > 0.0 else 0.0
        return BenchmarkReport(processed, len(latencies_ms), elapsed_ms, throughput, sorted_lat[p95_idx], peak_bytes / 1024.0, final_digest)

    def _execute_mode(self, mode: str, rows: Sequence[RoastTelemetryRow], batch_size: int) -> ModeExecutionSnapshot:
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=self._cutoff_ts))
        norm, merger = PyrazineShiftNormalizer(initial_epoch=0), AlkaliShardMerger()
        stepper, gate = AromaGradStepper(initial_epoch=0), AstringentDriftGate(initial_epoch=0)
        shards = []
        for idx in range(0, len(rows), batch_size):
            cleaned = slicer.slice_batch(rows[idx : idx + batch_size]).accepted
            if cleaned:
                shards.append(merger.build_shard(f"{mode}-{idx}", norm.normalize_batch(cleaned, 0), stepper.weights, 0))
        red = merger.merge_shards(shards, recipe_epoch=0)
        dec = gate.evaluate_reduction(red, advance_epoch_to=1)
        step = stepper.apply_reduction(red)
        return ModeExecutionSnapshot(mode, red.sample_count, red.canonical_digest, red.grad_mean_strings(), tuple(str(w) for w in step.weights_after), dec.status, dec.consensus_astringency)

    def _execute_sharded_mode(self, mode: str, rows: Sequence[RoastTelemetryRow]) -> ModeExecutionSnapshot:
        slicer = NibsRoastSlicer(RoastSlicePolicy(cutoff_ts=self._cutoff_ts))
        norm, merger = PyrazineShiftNormalizer(initial_epoch=0), AlkaliShardMerger()
        stepper, gate = AromaGradStepper(initial_epoch=0), AstringentDriftGate(initial_epoch=0)
        by_pot = partition_by_pot(slicer.slice_batch(rows).accepted)
        shards = [merger.build_shard(f"{mode}-{pot}", norm.normalize_batch(samples, 0), stepper.weights, 0) for pot, samples in sorted(by_pot.items())]
        red = merger.merge_shards(shards, recipe_epoch=0)
        dec = gate.evaluate_reduction(red, advance_epoch_to=1)
        step = stepper.apply_reduction(red)
        return ModeExecutionSnapshot(mode, red.sample_count, red.canonical_digest, red.grad_mean_strings(), tuple(str(w) for w in step.weights_after), dec.status, dec.consensus_astringency)

    @staticmethod
    def _raises(exc_type: type[BaseException], fn, *args) -> bool:
        try:
            fn(*args)
        except exc_type:
            return True
        return False
