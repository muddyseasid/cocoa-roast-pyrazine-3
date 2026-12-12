"""Standard-library ThreadingHTTPServer API for cocoa roast pyrazine alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Dict, Tuple
from urllib.parse import urlparse

from cocoa_roast_pyrazine.aroma_grad_step.contracts import EpochFenceError
from cocoa_roast_pyrazine.astringent_gate.contracts import GateEpochFenceError
from cocoa_roast_pyrazine.cocoa_epoch_store.contracts import (
    EpochNotFoundError,
    LotKeyConflictError,
    OptimisticConcurrencyError,
    RetractionConflictError,
)
from cocoa_roast_pyrazine.pipeline import CocoaPyrazinePipeline

ROUTE_MANIFEST = (
    {"method": "GET", "path": "/healthz", "description": "Service health and active epoch summary"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP routes"},
    {"method": "GET", "path": "/api/v1/cocoa/state", "description": "Inspect active WAL epoch, weights, and gate state"},
    {"method": "POST", "path": "/api/v1/cocoa/commit", "description": "Commit a multi-pot cocoa roast micro-batch lot"},
    {"method": "POST", "path": "/api/v1/cocoa/rollback", "description": "Roll back epoch ledger and fence downstream modules"},
    {"method": "POST", "path": "/api/v1/cocoa/parity", "description": "Execute six-mode numerical parity probe"},
)


class CocoaHttpDispatcher:
    """Socket-free JSON request router for unit testing and ThreadingHTTPServer."""

    def __init__(self, pipeline: CocoaPyrazinePipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> CocoaPyrazinePipeline:
        return self._pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> Tuple[int, Dict[str, object]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()
        try:
            if verb == "GET" and path == "/healthz":
                state = self._pipeline.get_state()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "cocoa_roast_pyrazine",
                    "active_epoch": state["active_epoch"],
                    "generation": state["generation"],
                }
            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTE_MANIFEST)}
            if verb == "GET" and path == "/api/v1/cocoa/state":
                return int(HTTPStatus.OK), self._pipeline.get_state()
            if verb == "POST" and path == "/api/v1/cocoa/commit":
                payload = self._decode_json(body_bytes)
                lot_key = str(payload.get("lot_key", "")).strip()
                rows = payload.get("rows")
                if not lot_key or not isinstance(rows, list):
                    raise ValueError("commit payload requires non-empty 'lot_key' and list 'rows'")
                cutoff = payload.get("cutoff_ts")
                exp_gen = payload.get("expected_generation")
                result = self._pipeline.commit_lot(
                    lot_key=lot_key,
                    rows=rows,
                    cutoff_ts=float(cutoff) if cutoff is not None else None,
                    fit_origins=bool(payload.get("fit_origins", False)),
                    expected_generation=int(exp_gen) if exp_gen is not None else None,
                )
                return int(HTTPStatus.OK), result
            if verb == "POST" and path == "/api/v1/cocoa/rollback":
                payload = self._decode_json(body_bytes)
                if "target_epoch" not in payload:
                    raise ValueError("rollback payload requires 'target_epoch'")
                exp_gen = payload.get("expected_generation")
                result = self._pipeline.rollback_epoch(
                    target_epoch=int(payload["target_epoch"]),
                    expected_generation=int(exp_gen) if exp_gen is not None else None,
                )
                return int(HTTPStatus.OK), result
            if verb == "POST" and path == "/api/v1/cocoa/parity":
                payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
                count = int(payload.get("count", 24))
                micro = int(payload.get("micro_batch_size", 3))
                return int(HTTPStatus.OK), self._pipeline.run_parity(count=count, micro_batch_size=micro)
            return int(HTTPStatus.NOT_FOUND), {"error": "not_found", "path": path, "method": verb}
        except (LotKeyConflictError, OptimisticConcurrencyError, RetractionConflictError, EpochFenceError, GateEpochFenceError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": type(exc).__name__, "detail": str(exc)}
        except EpochNotFoundError as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": "EpochNotFoundError", "detail": str(exc)}
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": type(exc).__name__, "detail": str(exc)}

    @staticmethod
    def _decode_json(body_bytes: bytes) -> Dict[str, object]:
        if not body_bytes or not body_bytes.strip():
            raise ValueError("request body must be valid JSON object")
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed


def create_http_server(
    host: str,
    port: int,
    pipeline: CocoaPyrazinePipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port using CocoaHttpDispatcher."""
    dispatcher = CocoaHttpDispatcher(pipeline)

    class _CocoaRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, payload = dispatcher.dispatch("GET", self.path, b"")
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = dispatcher.dispatch("POST", self.path, body)
            self._write_json(status, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

        def _write_json(self, status: int, payload: Dict[str, object]) -> None:
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer((host, int(port)), _CocoaRequestHandler)
    server.daemon_threads = True
    return server
