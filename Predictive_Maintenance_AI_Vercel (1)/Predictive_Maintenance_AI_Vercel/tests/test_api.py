"""End-to-end API tests. Run:  python -m unittest tests.test_api -v
Starts the local server on a free port, so it needs models/model.joblib to exist."""
import json
import os
import sys
import threading
import unittest
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_local import LocalHandler  # noqa: E402

GOOD = dict(air_temperature=300.0, process_temperature=310.0, rotational_speed=1500, torque=40, tool_wear=100, machine_type="M")


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), LocalHandler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def call(self, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health(self):
        s, d = self.call("/api/health")
        self.assertEqual(s, 200); self.assertTrue(d["model_ready"])

    def test_metrics(self):
        s, d = self.call("/api/metrics")
        self.assertEqual(s, 200)
        self.assertIn("headline", d["metrics"]); self.assertIn("recall", d["metrics"]["headline"])

    def test_healthy_machine_low_risk(self):
        s, d = self.call("/api/predict", GOOD)
        self.assertEqual(s, 200); self.assertEqual(d["prediction"], 0); self.assertEqual(d["risk_level"], "Low")

    def test_heat_dissipation_failure(self):  # temp gap 7.6 K and 1300 rpm -> documented HDF region
        s, d = self.call("/api/predict", {**GOOD, "air_temperature": 302.0, "process_temperature": 309.6, "rotational_speed": 1300, "torque": 45})
        self.assertEqual(s, 200); self.assertEqual(d["prediction"], 1)
        self.assertTrue(any("heat" in i["title"].lower() for i in d["indicators"]))

    def test_overstrain_depends_on_type(self):  # wear*torque = 11,700: fails for L (11,000 limit) but not for H (13,000)
        row = {**GOOD, "tool_wear": 180, "torque": 65, "rotational_speed": 1400}
        _, low = self.call("/api/predict", {**row, "machine_type": "L"})
        _, high = self.call("/api/predict", {**row, "machine_type": "H"})
        self.assertGreater(low["failure_probability"], high["failure_probability"])

    def test_missing_type_is_flagged_as_assumed(self):
        row = {k: v for k, v in GOOD.items() if k != "machine_type"}
        s, d = self.call("/api/predict", row)
        self.assertEqual(s, 200); self.assertTrue(d["type_assumed"])

    def test_validation_errors(self):
        self.assertEqual(self.call("/api/predict", {**GOOD, "torque": 999})[0], 400)
        self.assertEqual(self.call("/api/predict", {**GOOD, "machine_type": "X"})[0], 400)
        self.assertEqual(self.call("/api/predict", {k: v for k, v in GOOD.items() if k != "torque"})[0], 400)
        self.assertEqual(self.call("/api/predict", {**GOOD, "torque": "abc"})[0], 400)
        self.assertEqual(self.call("/api/nope", {})[0], 404)

    def test_batch(self):
        rows = [GOOD, {**GOOD, "air_temperature": 302.0, "process_temperature": 309.6, "rotational_speed": 1300, "torque": 45}]
        s, d = self.call("/api/predict_batch", {"rows": rows})
        self.assertEqual(s, 200); self.assertEqual(d["summary"]["total"], 2); self.assertEqual(d["summary"]["flagged"], 1)
        self.assertEqual(self.call("/api/predict_batch", {"rows": []})[0], 400)
        self.assertEqual(self.call("/api/predict_batch", {"rows": [GOOD] * 501})[0], 400)
        s, d = self.call("/api/predict_batch", {"rows": [GOOD, {**GOOD, "torque": -5}]})
        self.assertEqual(s, 400); self.assertIn("Row 2", d["error"])

    # ------------------------------------------------------------------ v3 features
    HDF = {**GOOD, "air_temperature": 302.0, "process_temperature": 309.6, "rotational_speed": 1300, "torque": 45}

    def test_probability_is_calibrated_and_bounded(self):
        _, d = self.call("/api/predict", self.HDF)
        self.assertTrue(0.0 <= d["failure_probability"] <= 1.0)
        self.assertGreaterEqual(d["failure_probability"], d["threshold"])

    def test_failure_mode_is_identified(self):
        _, d = self.call("/api/predict", self.HDF)
        self.assertTrue(d["failure_modes"], "expected a failure-mode suggestion for a heat dissipation case")
        self.assertEqual(d["failure_modes"][0]["mode"], "HDF")
        _, ok = self.call("/api/predict", GOOD)
        self.assertEqual(ok["failure_modes"], [])

    def test_drivers_explain_the_score(self):
        _, d = self.call("/api/predict", self.HDF)
        self.assertTrue(d["drivers"])
        self.assertTrue(all(x["direction"] in ("raises", "lowers") for x in d["drivers"]))

    def test_machine_id_is_echoed(self):
        _, d = self.call("/api/predict", {**GOOD, "machine_id": "M-17"})
        self.assertEqual(d["machine_id"], "M-17")
        s, _ = self.call("/api/predict", {**GOOD, "machine_id": ["x"]})
        self.assertEqual(s, 400)

    def test_threshold_override(self):
        _, base = self.call("/api/predict", self.HDF)
        s, d = self.call("/api/predict", {**self.HDF, "threshold": 0.99})
        self.assertEqual(s, 200); self.assertTrue(d["custom_threshold"]); self.assertEqual(d["threshold"], 0.99)
        self.assertEqual(self.call("/api/predict", {**GOOD, "threshold": 5})[0], 400)
        self.assertEqual(self.call("/api/predict", {**GOOD, "threshold": "x"})[0], 400)
        self.assertFalse(base["custom_threshold"])

    def test_out_of_range_warning(self):  # 345 K is a valid input but far outside the ~295-305 K training data
        _, d = self.call("/api/predict", {**GOOD, "air_temperature": 345.0, "process_temperature": 355.0})
        self.assertTrue(d["warnings"])

    def test_drift_detection_on_batch(self):
        shifted = [{**GOOD, "air_temperature": 330.0, "process_temperature": 340.0} for _ in range(40)]
        _, d = self.call("/api/predict_batch", {"rows": shifted})
        self.assertEqual(d["drift"]["status"], "drift")
        normal = [{**GOOD, "air_temperature": 300.0 + (i % 5) * 0.2, "tool_wear": i * 5} for i in range(40)]
        _, d = self.call("/api/predict_batch", {"rows": normal})
        self.assertIn(d["drift"]["status"], ("ok", "watch"))
        _, d = self.call("/api/predict_batch", {"rows": [GOOD] * 3})
        self.assertEqual(d["drift"]["status"], "n/a")

    def test_metrics_endpoint_has_cost_and_registry(self):
        _, d = self.call("/api/metrics")
        self.assertIn("optimal_threshold", d["cost"]); self.assertTrue(d["threshold_table"])
        self.assertTrue(d["registry"]); self.assertIn("modes", d["metrics"])

    def test_api_key_protection(self):
        os.environ["API_KEY"] = "secret-123"
        try:
            self.assertEqual(self.call("/api/predict", GOOD)[0], 401)
            self.assertEqual(self.call("/api/predict", GOOD, {"X-API-Key": "wrong"})[0], 401)
            self.assertEqual(self.call("/api/predict", GOOD, {"X-API-Key": "secret-123"})[0], 200)
            self.assertEqual(self.call("/api/metrics")[0], 401)
            s, h = self.call("/api/health"); self.assertEqual(s, 200); self.assertTrue(h["auth_required"])
        finally:
            del os.environ["API_KEY"]

    def test_alert_webhook(self):
        import api.index as api_mod
        received = []

        class Hook(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
            def log_message(self, *a): pass

        hook = ThreadingHTTPServer(("127.0.0.1", 0), Hook)
        threading.Thread(target=hook.serve_forever, daemon=True).start()
        try:
            api_mod._last_alert = 0.0
            os.environ["ALERT_WEBHOOK_URL"] = f"http://127.0.0.1:{hook.server_address[1]}/"
            _, quiet = self.call("/api/predict", {**GOOD, "notify": True})
            self.assertTrue(quiet["alert"].startswith("skipped: no high-risk"))
            _, d = self.call("/api/predict", {**self.HDF, "machine_id": "PUMP-9", "notify": True})
            self.assertEqual(d["alert"], "sent"); self.assertIn("PUMP-9", received[0]["text"])
            _, d2 = self.call("/api/predict", {**self.HDF, "notify": True})
            self.assertEqual(d2["alert"], "skipped: rate limited")       # cooldown protects against spam
            _, d3 = self.call("/api/predict", self.HDF)
            self.assertNotIn("alert", d3)                                # no notify flag -> no alert field
        finally:
            os.environ.pop("ALERT_WEBHOOK_URL", None); hook.shutdown()


if __name__ == "__main__":
    unittest.main()
