# Cocoa Roast Pyrazine Alignment Architecture

## 1. Domain Problem and Execution Guarantees

Multi-pot cocoa nibs alkalization (potassium carbonate dosing) and thermal roasting generate telemetry across independent roasting pots and bean origins (`ghana_forastero`, `ecuador_arriba`, `madagascar_criollo`). Predicting flavor pyrazine retention (tetramethylpyrazine and trimethylpyrazine concentration) requires micro-batch gradient accumulation that remains strictly invariant to how telemetry rows are sliced, shuffled, sharded across pots, or interleaved with empty-pot padding slots.

This engine enforces three core properties using only the Python 3.11 standard library:

1. **Deterministic Numerical Parity**: Single-sample, fixed micro-batch, full-batch, shuffled, pot-sharded, and padded executions produce bit-identical gradient reductions, model weights, drift decisions, and SHA-256 checksums.
2. **Shift- and Tail-Resilient Scaling**: High-baseline telemetry offsets (such as shifted temperature sensor baselines) and isolated sensor spikes do not introduce catastrophic cancellation or division-by-zero failures.
3. **Transactional Rollback Fencing**: Persisted recipe epochs are stored in SQLite WAL mode with an optional atomic JSON snapshot mirror. Rolling back to an earlier epoch increments a monotonic generation token and atomically resets normalization profiles, staged micro-gradients, and quarantined pot state.

## 2. Acyclic Module Topology

Each domain capability is isolated under `src/cocoa_roast_pyrazine/<package>/` with explicit `contracts.py` and `service.py` boundaries and a strictly acyclic dependency graph:

```text
nibs_roast_slice            cocoa_epoch_store
       |                            |
       v                            |
pyrazine_shift_norm                 |
       |                            |
       v                            |
alkali_shard_merge                  |
   |          |                     |
   v          v                     |
aroma_grad_step  astringent_gate    |
        \            |             /
         v           v            v
            flavor_parity_probe
                     |
                     v
       pipeline.py -> http_api.py / cli.py
```

- `nibs_roast_slice`: Applies causal timestamp cutoffs, removes padding slots and non-finite or physically out-of-range sentinels, deduplicates records, and assigns canonical `(roaster_pot, bean_origin, sample_seq)` keys.
- `pyrazine_shift_norm`: Fits epoch-scoped origin profiles using Winsorized-anchor centering in 28-digit `Decimal` arithmetic, guarding zero-variance features and empty bean origins.
- `alkali_shard_merge`: Evaluates per-sample retention gradients against frozen epoch weights and combines entries over canonically sorted keys using balanced pairwise `Decimal(prec=28)` summation trees. Supports exact late-pot retraction deltas.
- `aroma_grad_step`: Performs exponential-decay velocity accumulation with L2 norm clipping, recipe-epoch fencing, micro-gradient staging, and atomic staged-gradient wipe during rollback.
- `astringent_gate`: Monitors cross-batch over-alkalized astringency drift, computes max-shifted overflow/underflow-safe confidence weights across healthy pots, quarantines outlier pots, and enforces recipe-epoch fencing.
- `cocoa_epoch_store`: Provides SQLite WAL persistence (`cocoa_epochs`, `pyrazine_commits`, `retracted_pots`), `BEGIN IMMEDIATE` optimistic generation checks, idempotent lot-key replay/conflict checks, late retraction persistence, version rollback, and crash-atomic JSON snapshot mirroring (`fsync` + `os.replace`).
- `flavor_parity_probe`: Verifies six-mode parity, exercises end-to-end fault replay, and measures streaming throughput, P95 latency, and `tracemalloc` peak memory.

## 3. Numerical and Concurrency Controls

- **Balanced Pairwise `Decimal(prec=28)` Reduction**: Entries are merged in canonical `(roaster_pot, bean_origin, sample_seq)` order using a balanced binary reduction tree before rounding with `ROUND_HALF_EVEN` to `1E-12`. Because evaluation uses frozen epoch weights and canonical ordering, partition boundaries and arrival permutations cannot alter results.
- **Winsorized-Anchor Centering**: Moments are centered around a median-pivoted Winsorized anchor prior to variance accumulation, eliminating subtraction of large nearly equal squares when sensor channels carry high DC offsets.
- **Max-Shifted Confidence Normalization**: Per-pot astringency scores are shifted by the maximum scaled score and clamped on extreme negative tails prior to exponentiation, preventing overflow and `0/0` underflow across arbitrary score scales.
- **Multi-Module Rollback Synchronization**: `CocoaPyrazinePipeline.rollback_epoch` holds a re-entrant lock, executes `CocoaEpochStore.rollback_to_epoch` (bumping `generation` and marking superseded lots as `rolled_back`), and atomically resets `PyrazineShiftNormalizer`, `AromaGradStepper`, and `AstringentDriftGate` from the restored checkpoint.

## 4. Phase-2 Extension Hooks

The current release establishes deterministic single-node execution and SQLite WAL persistence. Planned Phase-2 evolutions leave clear extension seams without altering current contracts:

1. **Multi-Origin Non-Linear Interaction Terms**: Extending `NormalizedRoastSample.features` and `GRAD_DIM` to support cross-terms between K2CO3 dosing and dwell duration under versioned feature schemas.
2. **Asynchronous Multi-Roaster Ingestion Queue**: Replacing synchronous HTTP lot commits with a durable local write-ahead queue feeding `CocoaPyrazinePipeline.commit_lot` using existing optimistic generation tokens.
3. **Adaptive Per-Origin Astringency Thresholds**: Allowing `AstringencyGateConfig` to load origin-specific upper control limits from external calibration tables per recipe epoch.
