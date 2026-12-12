"""Command-line interface for cocoa roast pyrazine alignment, benchmarks, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, Sequence, TextIO

from cocoa_roast_pyrazine.flavor_parity_probe.service import generate_synthetic_roast_lot
from cocoa_roast_pyrazine.http_api import create_http_server
from cocoa_roast_pyrazine.pipeline import (
    CocoaPipelineConfig,
    CocoaPyrazinePipeline,
    load_default_config,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="cocoa_roast_pyrazine",
        description="Multi-pot cocoa nibs alkalizing & roasting pyrazine alignment engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run deterministic multi-lot commit and parity demo")
    demo_p.add_argument("--lots", type=int, default=2, help="Number of roast lots to commit")
    demo_p.add_argument("--samples-per-lot", type=int, default=12, help="Samples per roast lot")
    demo_p.add_argument("--db-path", type=str, default=":memory:", help="SQLite ledger path")
    demo_p.add_argument("--snapshot-path", type=str, default=None, help="Optional JSON snapshot mirror")

    bench_p = sub.add_parser("bench", help="Run bounded-memory tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Total telemetry items to stream")
    bench_p.add_argument("--batches", type=int, default=10, help="Number of streaming batches")

    sub.add_parser("fault-replay", help="Run six-mode parity, retraction, and rollback fault replay")

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db-path", type=str, default=":memory:", help="SQLite ledger path")
    serve_p.add_argument("--snapshot-path", type=str, default=None, help="Optional JSON snapshot mirror")
    return parser


def run_demo(
    lots: int = 2,
    samples_per_lot: int = 12,
    db_path: str = ":memory:",
    snapshot_path: str | None = None,
) -> Dict[str, object]:
    """Execute end-to-end demo committing synthetic roast lots and checking parity."""
    defaults = load_default_config()
    cfg = CocoaPipelineConfig(
        db_path=db_path,
        snapshot_path=snapshot_path,
        cutoff_ts=defaults.cutoff_ts,
        micro_batch_size=defaults.micro_batch_size,
        learning_rate=defaults.learning_rate,
        decay_beta=defaults.decay_beta,
        max_grad_norm=defaults.max_grad_norm,
        winsor_fraction=defaults.winsor_fraction,
        hard_astringency_limit=defaults.hard_astringency_limit,
    )
    pipeline = CocoaPyrazinePipeline(cfg)
    try:
        commits = []
        for idx in range(max(1, int(lots))):
            lot_key = f"DEMO-LOT-{idx + 1:02d}"
            rows = generate_synthetic_roast_lot(
                count=max(4, int(samples_per_lot)),
                lot_id=lot_key,
                seed=1510 + idx * 17,
                include_over_alkali_pot=(idx == lots - 1),
            )
            commits.append(pipeline.commit_lot(lot_key, rows, fit_origins=(idx == 0)))
        parity = pipeline.run_parity(count=16, micro_batch_size=3)
        return {
            "command": "demo",
            "commits": commits,
            "state": pipeline.get_state(),
            "parity_identical": parity["all_modes_identical"],
            "parity_digest": parity["baseline_digest"],
        }
    finally:
        pipeline.close()


def run_bench(items: int = 400, batches: int = 10) -> Dict[str, object]:
    """Run bounded-memory throughput and P95 latency benchmark."""
    pipeline = CocoaPyrazinePipeline(CocoaPipelineConfig())
    try:
        report = pipeline.run_benchmark(items=items, batches=batches)
        return {"command": "bench", **report}
    finally:
        pipeline.close()


def run_fault_replay() -> Dict[str, object]:
    """Run six-mode parity, fencing, retraction, and rollback fault replay."""
    pipeline = CocoaPyrazinePipeline(CocoaPipelineConfig())
    try:
        report = pipeline.run_fault_replay()
        return {"command": "fault-replay", **report}
    finally:
        pipeline.close()


def main(argv: Sequence[str] | None = None, stdout: TextIO | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = stdout if stdout is not None else sys.stdout

    if args.command == "demo":
        result = run_demo(
            lots=args.lots,
            samples_per_lot=args.samples_per_lot,
            db_path=args.db_path,
            snapshot_path=args.snapshot_path,
        )
        out.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0 if result["parity_identical"] else 1

    if args.command == "bench":
        result = run_bench(items=args.items, batches=args.batches)
        out.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0

    if args.command == "fault-replay":
        result = run_fault_replay()
        out.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0 if result["passed"] else 1

    if args.command == "serve":
        cfg = CocoaPipelineConfig(db_path=args.db_path, snapshot_path=args.snapshot_path)
        pipeline = CocoaPyrazinePipeline(cfg)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            out.write(
                json.dumps(
                    {"status": "serving", "host": args.host, "port": server.server_address[1]},
                    sort_keys=True,
                )
                + "\n"
            )
            out.flush()
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2
