> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Cocoa Roast Pyrazine Retention Alignment (`cocoa_roast_pyrazine`)

Pure Python 3.11 standard-library engine for multi-pot cocoa nibs alkalizing (K2CO3) and thermal roasting telemetry reduction, pyrazine retention micro-batch gradient accumulation, astringency drift gating, and deterministic numerical alignment.

## Quick Start (Pure Python 3.11)

No third-party packages or virtual environments are required. Run tests and CLI workflows directly with Python 3.11+:

```bash
# Run full unit test suite (sub-second execution)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Optional pytest runner if pytest is installed locally
PYTHONPATH=src pytest -q

# Run deterministic multi-lot commit and six-mode parity demo
PYTHONPATH=src python3 -m cocoa_roast_pyrazine demo --lots 2 --samples-per-lot 12

# Run bounded-memory tracemalloc streaming benchmark
PYTHONPATH=src python3 -m cocoa_roast_pyrazine bench --items 400 --batches 10

# Run full six-mode parity, retraction, and rollback fault-replay audit
PYTHONPATH=src python3 -m cocoa_roast_pyrazine fault-replay

# Start local HTTP service on port 8000
PYTHONPATH=src python3 -m cocoa_roast_pyrazine serve --host 127.0.0.1 --port 8000
```

## Domain Architecture & Modules

The codebase is organized as seven physically isolated subpackages under `src/cocoa_roast_pyrazine/` arranged in a strict DAG:

1. `nibs_roast_slice`: Multi-pot cocoa nibs telemetry ingest (`k2co3_pct`, `moisture_pct`, `pot_temp_c`, `dwell_sec`, `pyrazine_ppm`), causal roast-lot timestamp cutoff, padding/empty-pot mask isolation, non-finite sentinel filtering, and canonical `(roaster_pot, bean_origin, sample_seq)` sharding.
2. `pyrazine_shift_norm`: Winsorized-anchor offset-invariant normalization in `Decimal(prec=28)` preventing high-baseline cancellation, with zero-variance and empty-origin guards and epoch-fenced rollback reset.
3. `alkali_shard_merge`: Balanced pairwise `Decimal(prec=28)` merge over canonical sorted keys guaranteeing bit-identical reductions across single, micro-batch, full-batch, shuffled, pot-sharded, and padded runs, plus exact late-pot retraction deltas.
4. `aroma_grad_step`: Exponential-decay micro-batch gradient accumulator for pyrazine retention weights with L2 clipping, recipe-epoch fencing, and atomic staged-gradient wipe on rollback.
5. `astringent_gate`: Cross-batch over-alkalized astringency drift monitor with max-shifted overflow/underflow-safe confidence weights, outlier pot quarantine, and recipe-epoch fencing.
6. `cocoa_epoch_store`: SQLite WAL ledger (`cocoa_epochs`, `pyrazine_commits`, `retracted_pots`) with optional atomic JSON snapshot mirror (`fsync` + `os.replace`), `BEGIN IMMEDIATE` optimistic generation locks, idempotent lot-key replay/conflict checks, late retraction persistence, and version rollback.
7. `flavor_parity_probe`: Six-mode parity verifier, rollback and retraction fault-replay orchestrator, and bounded-memory O(N) `tracemalloc` benchmark.

Top-level orchestration lives in `pipeline.py`, `http_api.py`, and `cli.py`. See `docs/DESIGN.md` and `docs/SPEC.md` for full contracts and Phase-2 extension hooks.

## HTTP API & Configuration

Default runtime parameters live in `config/defaults.json`. The standard-library `ThreadingHTTPServer` exposes:

- `GET /healthz`: Service health, active epoch, and monotonic generation counter.
- `GET /routes`: JSON manifest of available HTTP routes.
- `GET /api/v1/cocoa/state`: Live SQLite WAL ledger summary, stepper state, and quarantined pots.
- `POST /api/v1/cocoa/commit`: Commit a roast lot (`lot_key`, `rows`, optional `cutoff_ts`, `expected_generation`).
- `POST /api/v1/cocoa/rollback`: Roll back ledger to `target_epoch` and atomically reset downstream modules.
- `POST /api/v1/cocoa/parity`: Execute live six-mode numerical parity check.

## Optional Container Deployment

To run the HTTP API in an isolated container mapped to host port `18579`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18579/healthz
docker compose down
```
