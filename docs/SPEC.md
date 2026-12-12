# Cocoa Roast Pyrazine Alignment Specification

## 1. Input Telemetry Schema

Each telemetry sample (`RoastTelemetryRow`) describes one alkalizing and roasting measurement:

| Field | Type | Bounds / Semantics |
| --- | --- | --- |
| `roaster_pot` | `str` | Non-empty pot identifier, normalized uppercase (e.g. `POT-A1`) |
| `bean_origin` | `str` | Non-empty origin slug, normalized lowercase (e.g. `ghana_forastero`) |
| `sample_seq` | `int` | Canonical integer sequence within pot/origin |
| `event_ts` | `float` | Finite event timestamp; rejected if `event_ts > cutoff_ts` |
| `k2co3_pct` | `float` | Potassium carbonate dosing %, `[0.0, 12.0]` |
| `moisture_pct` | `float` | Cocoa nibs moisture %, `[0.0, 40.0]` |
| `pot_temp_c` | `float` | Finite pot temperature in °C (supports arbitrary high baseline offsets) |
| `dwell_sec` | `float` | Roast dwell duration in seconds, `[0.0, 7200.0]` |
| `pyrazine_ppm` | `float` | Observed pyrazine retention target, `>= 0.0` |
| `lot_id` | `str` | Roast lot identifier |
| `is_padding` | `bool` | Empty-pot or micro-batch padding slot marker; excluded from computation |

## 2. Numerical Invariants

1. **Causal Isolation**: Records with `event_ts > cutoff_ts` are discarded during slicing and counted under `causal_dropped`.
2. **Sentinel and Padding Masking**: Rows with `is_padding=True`, empty `roaster_pot`/`bean_origin`, `NaN`/`Inf` numeric values, or out-of-range measurements are excluded prior to normalization.
3. **Six-Mode Bit Parity**: Running a lot in `single`, `micro`, `full`, `shuffled`, `sharded`, or `padded` mode MUST yield identical `canonical_digest`, `grad_mean`, `weights_after`, and `gate_status`.
4. **High-Offset Variance Preservation**: Adding a large constant shift (e.g. `+1e12`) to a feature channel MUST preserve identical variance, scale, and quantized normalized z-scores.
5. **Safe Degenerate Guards**: Constant-value channels trigger `zero_variance_guarded=True` with `scale=1` and `z=0`; empty bean origins trigger `empty_origin_guarded=True` with `scale=1`.
6. **Stable Confidence Scaling**: Per-pot confidence weights remain finite and sum to `1.0` across extreme logits (`+1500` or `-1500`).

## 3. Persistence and Concurrency Semantics

- **SQLite WAL Tables**:
  - `cocoa_epochs`: Persists `epoch_id`, `generation`, `weights_json`, `velocity_json`, `step_count`, `norm_state_json`, `gate_state_json`, `digest`, `created_at`.
  - `pyrazine_commits`: Keyed by `lot_key` (`PRIMARY KEY`) with `payload_hash`, `epoch_id`, `generation`, `sample_count`, `merged_grad_json`, and `status` (`committed` or `rolled_back`).
  - `retracted_pots`: Stores unique `(lot_key, roaster_pot)` retraction records and exact removed gradient deltas.
- **Idempotency & Conflict**:
  - Resubmitting `lot_key` with identical `payload_hash` returns `idempotent_replay=True` without advancing epoch or generation.
  - Resubmitting `lot_key` with a different `payload_hash` raises `LotKeyConflictError` (HTTP 409).
- **Optimistic Locking & Rollback**:
  - Write transactions acquire `BEGIN IMMEDIATE` and verify `expected_generation`. Mismatches raise `OptimisticConcurrencyError` (HTTP 409).
  - `rollback_to_epoch(target_epoch)` marks commits where `epoch_id > target_epoch` as `rolled_back`, deletes superseded checkpoints, increments `generation`, updates the optional atomic JSON snapshot mirror, and resets normalizer, gradient stepper, and drift gate state.

## 4. HTTP API Contract

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/healthz` | Returns service health, `active_epoch`, and `generation` |
| `GET` | `/routes` | Returns JSON route manifest |
| `GET` | `/api/v1/cocoa/state` | Returns ledger counts, stepper state, quarantined pots, and active digest |
| `POST` | `/api/v1/cocoa/commit` | Commits `{"lot_key": "...", "rows": [...], "cutoff_ts": ..., "fit_origins": false}` |
| `POST` | `/api/v1/cocoa/rollback` | Rolls back to `{"target_epoch": 0, "expected_generation": 2}` |
| `POST` | `/api/v1/cocoa/parity` | Runs six-mode parity verification (`{"count": 24, "micro_batch_size": 3}`) |

## 5. CLI Contract

- `python3 -m cocoa_roast_pyrazine demo [--lots 2] [--samples-per-lot 12] [--db-path :memory:] [--snapshot-path FILE]`
- `python3 -m cocoa_roast_pyrazine bench [--items 400] [--batches 10]`
- `python3 -m cocoa_roast_pyrazine fault-replay`
- `python3 -m cocoa_roast_pyrazine serve [--host 0.0.0.0] [--port 8000] [--db-path :memory:] [--snapshot-path FILE]`

## 6. Deferred Phase-2 Capabilities

- **Streaming Checkpoint Compaction**: Retaining long-horizon epoch audit trails while compacting intermediate JSON normalization payloads.
- **Multi-Tenant Ledger Partitioning**: Separating factory plant sites into isolated SQLite WAL files behind a shared HTTP router.
