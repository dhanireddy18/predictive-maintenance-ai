"""Vercel Python function: health, metrics, single and batch failure prediction.

Routes (all under /api):
    GET  /api/health         -> service + model status (always public)
    GET  /api/metrics        -> evaluation metrics, cost table, model registry
    POST /api/predict        -> one machine reading
    POST /api/predict_batch  -> up to 500 readings: {"rows": [ {...}, {...} ]}

Optional environment variables (set them in Vercel -> Settings -> Environment Variables):
    API_KEY            if set, every endpoint except /api/health requires the header X-API-Key
    ALERT_WEBHOOK_URL  Slack/Discord-style incoming webhook; used when a request sends "notify": true
"""
import hmac
import json
import math
import os
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (MODE_ACTIONS, MODE_LABELS, TYPE_CODE, build_features,  # noqa: E402
                          risk_indicators)

MODEL_PATH = ROOT / "models" / "model.joblib"
REGISTRY_PATH = ROOT / "models" / "registry.json"
MAX_BATCH = 500
MIN_DRIFT_ROWS = 30
ALERT_COOLDOWN_S = 60
MODEL_NAME = "Random Forest + Gradient Boosting ensemble (calibrated)"

API_FIELDS = ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear"]
FIELD_LABELS = {"air_temperature": "Air temperature", "process_temperature": "Process temperature",
                "rotational_speed": "Rotational speed", "torque": "Torque", "tool_wear": "Tool wear"}
# Broad plausibility checks to catch unit mistakes / typos, not engineering limits.
BOUNDS = {
    "air_temperature": (250, 350),
    "process_temperature": (250, 370),
    "rotational_speed": (100, 10000),
    "torque": (0, 200),
    "tool_wear": (0, 300),
}

_bundle = None
_last_alert = 0.0


def get_bundle():
    global _bundle
    if _bundle is not None:
        return _bundle
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not trained. Add the trained file at models/model.joblib.")
    try:
        loaded = joblib.load(MODEL_PATH)
    except Exception as exc:  # version mismatch, corrupt file, ...
        raise RuntimeError("Could not load model.joblib: " + str(exc))
    needed = ("model", "threshold", "calibrator", "train_stats")
    if not isinstance(loaded, dict) or any(k not in loaded for k in needed):
        raise RuntimeError("models/model.joblib is from an older version. Re-run: python src/train_model.py")
    _bundle = loaded
    return _bundle


# ------------------------------------------------------------------ validation
def parse_row(payload, label=""):
    """Validate one reading. Returns (values, type letter, type_assumed, machine_id)."""
    where = f"{label}: " if label else ""
    if not isinstance(payload, dict):
        raise ValueError(where + "each reading must be a JSON object.")
    values = []
    for key in API_FIELDS:
        if key not in payload:
            raise ValueError(f"{where}Missing required field: {key}")
        try:
            value = float(payload[key])
        except (TypeError, ValueError):
            raise ValueError(f"{where}{key} must be a number.")
        if not math.isfinite(value):
            raise ValueError(f"{where}{key} must be a finite number.")
        low, high = BOUNDS[key]
        if not low <= value <= high:
            raise ValueError(f"{where}{key} must be between {low} and {high}.")
        values.append(value)

    raw_type = payload.get("machine_type")
    assumed = raw_type in (None, "")
    machine_type = "M" if assumed else str(raw_type).strip().upper()
    if machine_type not in TYPE_CODE:
        raise ValueError(f"{where}machine_type must be L, M or H.")

    machine_id = payload.get("machine_id")
    if machine_id in (None, ""):
        machine_id = None
    else:
        if not isinstance(machine_id, (str, int)) or isinstance(machine_id, bool):
            raise ValueError(f"{where}machine_id must be text or a number.")
        machine_id = str(machine_id).strip()[:60] or None
    return values, machine_type, assumed, machine_id


def parse_threshold(payload):
    raw = payload.get("threshold") if isinstance(payload, dict) else None
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError("threshold must be a number between 0.001 and 0.99.")
    if not 0.001 <= value <= 0.99:
        raise ValueError("threshold must be between 0.001 and 0.99.")
    return value


# ------------------------------------------------------------------ scoring
def calibrated(bundle, X):
    model = bundle["model"]
    classes = list(model.classes_)
    pos = classes.index(1) if 1 in classes else len(classes) - 1
    raw = model.predict_proba(X)[:, pos]
    return bundle["calibrator"].predict(raw)


def risk_band(prob, thr, watch):
    if prob >= thr:
        return "High", "High estimated risk. Arrange an inspection and review the sensor readings."
    if prob >= watch:
        return "Moderate", "Elevated risk. Below the alert threshold, but review trends and consider a scheduled check."
    return "Low", "Low estimated risk from this model. Continue routine monitoring."


def failure_modes(bundle, X_sel):
    """Most likely failure modes for the selected rows. Returns a list (one list per row)."""
    models = bundle.get("mode_models") or {}
    if not models or len(X_sel) == 0:
        return [[] for _ in range(len(X_sel))]
    probs = {m: mdl.predict_proba(X_sel)[:, 1] for m, mdl in models.items()}
    out = []
    for i in range(len(X_sel)):
        items = [{"mode": m, "label": MODE_LABELS[m], "probability": round(float(probs[m][i]), 3),
                  "action": MODE_ACTIONS[m]} for m in probs]
        items = sorted((it for it in items if it["probability"] >= 0.2), key=lambda it: -it["probability"])
        out.append(items[:3])
    return out


def drivers_for(bundle, values, code, p_now):
    """Sensitivity analysis: how much does each reading push the risk? (replace it by its typical value)"""
    stats = bundle["train_stats"]
    rows = []
    for k, key in enumerate(API_FIELDS):
        alt = list(values)
        alt[k] = stats[key]["median"]
        rows.append(alt)
    arr = np.asarray(rows, dtype=float)
    X = build_features(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], np.full(len(rows), code, dtype=float))
    p_alt = calibrated(bundle, X)
    out = []
    for key, p in zip(API_FIELDS, p_alt):
        delta = (p_now - float(p)) * 100.0
        if abs(delta) >= 1.0:
            out.append({"feature": FIELD_LABELS[key], "effect_points": round(delta, 1),
                        "direction": "raises" if delta > 0 else "lowers"})
    out.sort(key=lambda d: -abs(d["effect_points"]))
    return out[:3]


def out_of_range(bundle, values):
    """Readings outside what the model saw during training (predictions there are extrapolation)."""
    warns = []
    for key, v in zip(API_FIELDS, values):
        s = bundle["train_stats"][key]
        if v < s["min"] or v > s["max"]:
            warns.append(f"{FIELD_LABELS[key]} {v:g} is outside the training range ({s['min']:g} - {s['max']:g}); treat this prediction with caution.")
    return warns


def score_rows(rows, bundle, threshold=None, with_drivers=False):
    """rows: list of (values, machine_type, assumed, machine_id). Returns list of result dicts."""
    arr = np.asarray([r[0] for r in rows], dtype=float)
    codes = np.asarray([TYPE_CODE[r[1]] for r in rows], dtype=float)
    X = build_features(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], codes)
    probs = calibrated(bundle, X)
    thr = float(threshold if threshold is not None else bundle["threshold"])
    watch = thr * 0.3
    need_modes = [i for i, p in enumerate(probs) if p >= watch]
    modes_by_row = dict(zip(need_modes, failure_modes(bundle, X[need_modes]))) if need_modes else {}
    out = []
    for i, ((values, mtype, assumed, mid), prob, code) in enumerate(zip(rows, probs, codes)):
        prob = float(prob)
        pred = int(prob >= thr)
        risk, advice = risk_band(prob, thr, watch)
        item = {
            "machine_id": mid,
            "prediction": pred,
            "prediction_label": "Failure predicted" if pred else "No failure predicted",
            "failure_probability": round(prob, 4),
            "risk_level": risk,
            "advice": advice,
            "threshold": round(thr, 4),
            "custom_threshold": threshold is not None,
            "machine_type": mtype,
            "type_assumed": assumed,
            "indicators": risk_indicators(*values, code),
            "failure_modes": modes_by_row.get(i, []),
            "warnings": out_of_range(bundle, values),
        }
        if with_drivers:
            item["drivers"] = drivers_for(bundle, values, code, prob)
        out.append(item)
    return out


def drift_report(bundle, rows):
    """Compare a batch with the training data. Needs enough rows to be meaningful."""
    n = len(rows)
    if n < MIN_DRIFT_ROWS:
        return {"status": "n/a", "note": f"Drift check needs at least {MIN_DRIFT_ROWS} rows (got {n}).", "features": []}
    arr = np.asarray([r[0] for r in rows], dtype=float)
    feats, worst = [], "ok"
    order = {"ok": 0, "watch": 1, "drift": 2}
    for k, key in enumerate(API_FIELDS):
        s = bundle["train_stats"][key]
        col = arr[:, k]
        shift = float((col.mean() - s["mean"]) / (s["std"] or 1.0))
        oor = float(np.mean((col < s["min"]) | (col > s["max"])) * 100)
        status = "drift" if abs(shift) > 0.5 or oor > 5 else "watch" if abs(shift) > 0.25 or oor > 1 else "ok"
        worst = max(worst, status, key=lambda x: order[x])
        feats.append({"feature": FIELD_LABELS[key], "train_mean": round(s["mean"], 2), "batch_mean": round(float(col.mean()), 2),
                      "shift_std": round(shift, 2), "out_of_range_pct": round(oor, 1), "status": status})
    note = {"ok": "Batch statistics look similar to the training data.",
            "watch": "Some readings differ from the training data; keep an eye on prediction quality.",
            "drift": "These readings differ clearly from the training data. Predictions may be unreliable; consider retraining."}[worst]
    return {"status": worst, "note": note, "features": feats}


# ------------------------------------------------------------------ alerts / auth
def send_alert(results, notify):
    """Optional webhook alert for High-risk rows. Returns a short status string (or None if not requested)."""
    global _last_alert
    if not notify:
        return None
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if not url:
        return "skipped: no webhook configured"
    high = [r for r in results if r["risk_level"] == "High"]
    if not high:
        return "skipped: no high-risk machines"
    now = time.time()
    if now - _last_alert < ALERT_COOLDOWN_S:
        return "skipped: rate limited"
    ids = ", ".join(str(r.get("machine_id") or f"row {r.get('row', '?')}") for r in high[:10])
    more = f" (+{len(high) - 10} more)" if len(high) > 10 else ""
    text = f"Predictive Maintenance AI: {len(high)} high-risk machine(s): {ids}{more}."
    try:
        body = json.dumps({"text": text, "content": text}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=3).read()
        _last_alert = now
        return "sent"
    except Exception:
        return "failed: webhook did not accept the message"


def authorized(headers):
    key = os.environ.get("API_KEY")
    if not key:
        return True
    return hmac.compare_digest(str(headers.get("X-API-Key", "")), key)


def json_response(handler, status, payload):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


DISCLAIMER = ("A statistical estimate based on the supplied readings, trained on a synthetic benchmark "
              "dataset; not a guarantee or certified safety assessment.")


def load_registry(limit=5):
    try:
        return json.loads(REGISTRY_PATH.read_text())[-limit:]
    except Exception:
        return []


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        json_response(self, 200, {"ok": True})

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        try:
            if path in ("/api/health", "/health"):
                auth = bool(os.environ.get("API_KEY"))
                if not MODEL_PATH.exists():
                    json_response(self, 200, {
                        "status": "ok", "model_ready": False, "auth_required": auth,
                        "message": "API is running. Train the model (python src/train_model.py) to create models/model.joblib."})
                    return
                bundle = get_bundle()
                json_response(self, 200, {
                    "status": "ok", "model_ready": True, "auth_required": auth, "message": "Model loaded and ready.",
                    "model_version": bundle.get("version"), "threshold": bundle["threshold"]})
            elif path in ("/api/metrics", "/metrics"):
                if not authorized(self.headers):
                    json_response(self, 401, {"error": "Invalid or missing API key."}); return
                bundle = get_bundle()
                json_response(self, 200, {
                    "version": bundle.get("version"),
                    "trained_at": bundle.get("trained_at"),
                    "threshold": bundle["threshold"],
                    "watch_threshold": round(bundle["threshold"] * 0.3, 4),
                    "metrics": bundle["metrics"],
                    "cost": bundle.get("cost"),
                    "threshold_table": bundle.get("threshold_table"),
                    "table_rows": bundle.get("table_rows"),
                    "feature_importance": bundle.get("feature_importance", {}),
                    "registry": load_registry(),
                    "model": MODEL_NAME,
                })
            else:
                json_response(self, 404, {"error": "Endpoint not found."})
        except FileNotFoundError as exc:
            json_response(self, 503, {"error": str(exc)})
        except RuntimeError as exc:
            json_response(self, 500, {"error": str(exc)})
        except Exception:
            json_response(self, 500, {"error": "Unexpected server error. Check function logs."})

    def do_POST(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        if path not in ("/api/predict", "/predict", "/api/predict_batch", "/predict_batch"):
            json_response(self, 404, {"error": "Endpoint not found."})
            return
        if not authorized(self.headers):
            print(f"[reject] {path}: bad or missing API key")
            json_response(self, 401, {"error": "Invalid or missing API key."})
            return
        batch = path.endswith("predict_batch")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("Request body is empty or too large.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            threshold = parse_threshold(payload)
            notify = bool(payload.get("notify")) if isinstance(payload, dict) else False

            if batch:
                items = payload.get("rows") if isinstance(payload, dict) else None
                if not isinstance(items, list) or not items:
                    raise ValueError('Send {"rows": [ ... ]} with at least one reading.')
                if len(items) > MAX_BATCH:
                    raise ValueError(f"At most {MAX_BATCH} rows per request.")
                parsed = [parse_row(item, f"Row {i + 1}") for i, item in enumerate(items)]
            else:
                if not isinstance(payload, dict):
                    raise ValueError("Send one JSON object containing the sensor values.")
                parsed = [parse_row(payload)]

            bundle = get_bundle()
            results = score_rows(parsed, bundle, threshold, with_drivers=not batch)
            thr_used = results[0]["threshold"]

            if batch:
                results = [{"row": i + 1, **r} for i, r in enumerate(results)]
                body = {
                    "results": results,
                    "summary": {
                        "total": len(results),
                        "flagged": sum(r["prediction"] for r in results),
                        "high": sum(r["risk_level"] == "High" for r in results),
                        "moderate": sum(r["risk_level"] == "Moderate" for r in results),
                        "low": sum(r["risk_level"] == "Low" for r in results),
                    },
                    "drift": drift_report(bundle, parsed),
                    "threshold": thr_used,
                    "disclaimer": DISCLAIMER,
                }
            else:
                body = {**results[0], "model": MODEL_NAME, "disclaimer": DISCLAIMER}
            alert = send_alert(results, notify)
            if alert is not None:
                body["alert"] = alert
            json_response(self, 200, body)
        except FileNotFoundError as exc:
            json_response(self, 503, {"error": str(exc)})
        except RuntimeError as exc:
            json_response(self, 500, {"error": str(exc)})
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"[reject] {path}: {exc}")   # visible in Vercel function logs; no sensor data is logged
            json_response(self, 400, {"error": str(exc)})
        except Exception:
            json_response(self, 500, {"error": "Unexpected server error. Check function logs."})

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))
