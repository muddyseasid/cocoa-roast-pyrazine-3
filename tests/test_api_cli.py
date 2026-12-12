"""Unit tests for HTTP dispatcher, ephemeral-port HTTP server, and CLI subcommands."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from cocoa_roast_pyrazine.cli import main as cli_main
from cocoa_roast_pyrazine.http_api import CocoaHttpDispatcher, create_http_server
from cocoa_roast_pyrazine.pipeline import CocoaPipelineConfig, CocoaPyrazinePipeline


class TestApiAndCli(unittest.TestCase):
    """Verify socket-free HTTP dispatch, live ephemeral HTTP smoke, and CLI commands."""

    def _sample_rows_json(self) -> list[dict[str, object]]:
        return [
            {"roaster_pot": "POT-A1", "bean_origin": "ghana_forastero", "sample_seq": 1, "event_ts": 100.0, "k2co3_pct": 2.1, "moisture_pct": 6.0, "pot_temp_c": 132.0, "dwell_sec": 1020.0, "pyrazine_ppm": 45.2},
            {"roaster_pot": "POT-B2", "bean_origin": "ecuador_arriba", "sample_seq": 2, "event_ts": 105.0, "k2co3_pct": 2.4, "moisture_pct": 6.5, "pot_temp_c": 134.5, "dwell_sec": 1100.0, "pyrazine_ppm": 43.1},
            {"roaster_pot": "POT-C3", "bean_origin": "madagascar_criollo", "sample_seq": 3, "event_ts": 110.0, "k2co3_pct": 2.0, "moisture_pct": 5.8, "pot_temp_c": 131.0, "dwell_sec": 980.0, "pyrazine_ppm": 46.8},
        ]

    def test_dispatcher_healthz_routes_and_state(self) -> None:
        pipeline = CocoaPyrazinePipeline(CocoaPipelineConfig())
        try:
            disp = CocoaHttpDispatcher(pipeline)
            s_health, p_health = disp.dispatch("GET", "/healthz")
            s_routes, p_routes = disp.dispatch("GET", "/routes")
            s_state, p_state = disp.dispatch("GET", "/api/v1/cocoa/state")
            self.assertEqual(s_health, 200)
            self.assertEqual(p_health["status"], "ok")
            self.assertEqual(s_routes, 200)
            self.assertGreaterEqual(len(p_routes["routes"]), 5)
            self.assertEqual(s_state, 200)
            self.assertEqual(p_state["active_epoch"], 0)
        finally:
            pipeline.close()

    def test_dispatcher_commit_idempotency_conflict_and_rollback(self) -> None:
        pipeline = CocoaPyrazinePipeline(CocoaPipelineConfig())
        try:
            disp = CocoaHttpDispatcher(pipeline)
            body = json.dumps({"lot_key": "HTTP-LOT-1", "rows": self._sample_rows_json()}).encode("utf-8")
            s1, p1 = disp.dispatch("POST", "/api/v1/cocoa/commit", body)
            self.assertEqual(s1, 200)
            self.assertEqual(p1["epoch_id"], 1)
            self.assertFalse(p1["idempotent_replay"])

            s2, p2 = disp.dispatch("POST", "/api/v1/cocoa/commit", body)
            self.assertEqual(s2, 200)
            self.assertTrue(p2["idempotent_replay"])

            tampered = json.dumps({"lot_key": "HTTP-LOT-1", "rows": self._sample_rows_json()[:1]}).encode("utf-8")
            s_conf, _ = disp.dispatch("POST", "/api/v1/cocoa/commit", tampered)
            self.assertEqual(s_conf, 409)

            rb_body = json.dumps({"target_epoch": 0, "expected_generation": p1["generation"]}).encode("utf-8")
            s_rb, p_rb = disp.dispatch("POST", "/api/v1/cocoa/rollback", rb_body)
            self.assertEqual(s_rb, 200)
            self.assertEqual(p_rb["rolled_back_to_epoch"], 0)
            self.assertTrue(p_rb["staged_grads_wiped"])
        finally:
            pipeline.close()

    def test_dispatcher_parity_and_error_routes(self) -> None:
        pipeline = CocoaPyrazinePipeline(CocoaPipelineConfig())
        try:
            disp = CocoaHttpDispatcher(pipeline)
            s_par, p_par = disp.dispatch("POST", "/api/v1/cocoa/parity", json.dumps({"count": 12}).encode("utf-8"))
            self.assertEqual(s_par, 200)
            self.assertTrue(p_par["all_modes_identical"])

            s_404, _ = disp.dispatch("GET", "/api/v1/unknown")
            s_400, _ = disp.dispatch("POST", "/api/v1/cocoa/commit", b"{bad-json")
            self.assertEqual(s_404, 404)
            self.assertEqual(s_400, 400)
        finally:
            pipeline.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        pipeline = CocoaPyrazinePipeline(CocoaPipelineConfig())
        server = create_http_server("127.0.0.1", 0, pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = Request(
                f"http://127.0.0.1:{port}/api/v1/cocoa/parity",
                data=json.dumps({"count": 10}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["all_modes_identical"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipeline.close()

    def test_cli_demo_with_wal_and_json_mirror(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "demo.sqlite3"
            snap_path = Path(tmp) / "demo_snap.json"
            buf = io.StringIO()
            code = cli_main(["demo", "--lots", "2", "--samples-per-lot", "8", "--db-path", str(db_path), "--snapshot-path", str(snap_path)], stdout=buf)
            self.assertEqual(code, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["parity_identical"])
            self.assertTrue(snap_path.exists())

    def test_cli_bench_reports_metrics(self) -> None:
        buf = io.StringIO()
        code = cli_main(["bench", "--items", "80", "--batches", "4"], stdout=buf)
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "bench")
        self.assertEqual(payload["items"], 80)
        self.assertGreater(payload["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_exits_zero(self) -> None:
        buf = io.StringIO()
        code = cli_main(["fault-replay"], stdout=buf)
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertTrue(payload["parity_identical"])


if __name__ == "__main__":
    unittest.main()
