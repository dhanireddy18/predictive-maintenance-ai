# Predictive Maintenance AI — Vercel Edition (v3)

Machine-failure prediction on the public AI4I 2020 dataset: a trained and **calibrated** ML model, a Python API and a web dashboard, deployable on Vercel. Software only — no physical sensors.

## What's new in v3

| Area | Feature |
|---|---|
| Model | Random Forest + Gradient Boosting ensemble on physics-based features + product Type; **Platt-calibrated probabilities** (Brier score 0.0088 → 0.0062), so "20%" really means about 1 in 5 |
| Operating point | threshold tuned on cross-validated training data (max recall while precision ≥ 80%), plus a **cost-based threshold** and an in-dashboard **cost calculator** |
| Diagnosis | **Failure-mode models** (tool wear / heat dissipation / power / overstrain) with suggested actions; **sensitivity-based "what drives this score"** per prediction |
| Monitoring | **Drift check** on uploaded batches, **out-of-range warnings** per reading, rejected-request logging |
| Dashboard | machine IDs, **history and trend chart** per machine (stored in your browser), batch CSV with causes, custom threshold, **printable report (PDF)** |
| Operations | optional **webhook alerts** (`notify`), optional **API key**, **model registry** (`models/registry.json`) with dataset fingerprint, optional archived copies, **GitHub Actions CI** with a model-quality gate |

## Results (20% stratified hold-out; threshold chosen without looking at it)

| Metric | Baseline (v1) | **v3**, headline split | v3 average of 5 splits | Target |
|---|---|---|---|---|
| Failure recall | 58.8% | **83.8%** | 85.6% ± 3.3 | 85–95%+ |
| Failure precision | 87.0% | **95.0%** | 84.4% ± 6.9 | 70–85% |
| F2-score | 62.9% | **85.8%** | 85.2% ± 2.9 | 80–90% |
| Failure F1-score | 70.2% | **89.1%** | 84.8% ± 3.8 | 75–85% |
| ROC-AUC | 96.3% | **98.6%** | 98.2% ± 0.9 | 97–99% |
| Accuracy | 98.3% | **99.3%** | 98.9% ± 0.3 | ignore |

Confusion matrix (headline split): 1929 true negatives, 3 false alarms, 11 missed failures, 57 caught failures. Alert threshold: 33% estimated risk.

Failure-mode detection:

| Mode | Recall | Precision | Failures in test set |
|---|---|---|---|
| Tool wear | 0.0% | 0.0% | 10 |
| Heat dissipation | 100.0% | 100.0% | 29 |
| Power | 100.0% | 100.0% | 13 |
| Overstrain | 100.0% | 100.0% | 16 |

**Reading these honestly**
- On the headline split recall is 83.8%, just under 85%, while the 5-split average is 85.6%. With ~68 failures in a test set, one miss moves recall by 1.5 points, so quote the average ± std.
- The remaining misses are **tool-wear failures** (triggered at a random wear value between 200 and 240 min) and random failures. They look identical to healthy rows, so catching them means many false alarms: at a 5% alert threshold recall rises to about 90% but precision falls to about 38%, and at 2% recall reaches 94% with precision near 34% (see `reports/threshold_table.csv` and the cost calculator). Whether that is worth it depends on your costs.
- Heat, power and overstrain failures are found with 100% recall and precision here because this **synthetic** benchmark generates them from clean rules. Real factory data will not be this tidy; do not present these numbers as real-world performance.
- Accuracy is meaningless here: always predicting "no failure" already scores 96.6%.

## Run it (Windows / VS Code)

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-train.txt
python run_local.py                      # http://127.0.0.1:8000  (a trained model is included)
python -m unittest discover -s tests -v  # 23 tests: API + model quality gate
python src/train_model.py                # retrain (~1 min); writes models/ + reports/
python src/train_model.py --robustness-only   # adds the 5-split check (~3 min)
```

Useful training options: `--cost-fn 8000 --cost-fp 250` (your own costs), `--archive` (keep a versioned copy in `models/archive/`), `--no-plots`.
Train with the pinned `requirements.txt` versions: a model pickled with another scikit-learn/SciPy version may fail to load (the API reports this clearly).

## API

| Route | Description |
|---|---|
| `GET /api/health` | status, model version, whether an API key is required |
| `GET /api/metrics` | metrics, cost table, failure-mode metrics, model registry |
| `POST /api/predict` | `air_temperature, process_temperature, rotational_speed, torque, tool_wear`; optional `machine_type` (L/M/H, default M), `machine_id`, `threshold` (0.001–0.99), `notify` |
| `POST /api/predict_batch` | `{"rows": [ ... ], "threshold": 0.2, "notify": true}`, up to 500 rows; returns per-row results, a summary and a `drift` report |

Each prediction returns the calibrated `failure_probability`, `risk_level` (**High** = at or above the alert threshold, **Moderate** = at least 30% of it, **Low** otherwise), `failure_modes` (likely causes with actions), `drivers` (single predictions), `indicators` (documented failure conditions) and `warnings` (readings outside the training range).

### Optional environment variables (Vercel → Settings → Environment Variables)

| Variable | Effect |
|---|---|
| `API_KEY` | every endpoint except `/api/health` then requires the header `X-API-Key`; the dashboard asks for the key |
| `ALERT_WEBHOOK_URL` | Slack/Discord-style incoming webhook; used when a request sends `"notify": true`. Alerts are rate-limited to one per minute per server instance. Without `API_KEY`, anyone who can reach the site could trigger alerts, so set both together |

## Deploy to Vercel

1. Confirm `models/model.joblib` exists and `python run_local.py` predicts correctly.
2. Push the project contents to GitHub (the model file is **not** ignored).
3. Import the repo in Vercel (root directory = project root, no build command).
4. Open `/api/health` on the deployment, then use the dashboard.

`vercel.json` sets `maxLambdaSize` and `includeFiles` for `models/` and `src/`. I have not deployed this to Vercel myself; if the build reports a size or runtime problem, check the deployment logs and https://vercel.com/docs/functions/runtimes/python

## Project structure

```text
api/index.py             API (predict, predict_batch, metrics, health, alerts, API key)
src/features.py          Shared feature engineering, risk indicators, failure-mode text
src/calibration.py       Platt calibrator (pickled with the model)
src/train_model.py       Training, calibration, threshold + cost analysis, modes, registry, plots
frontend/                Dashboard (index.html, styles.css, app.js)
notebooks/               EDA + training walkthrough (re-uses src/)
tests/                   test_api.py (API + features) and test_model_quality.py (quality gate)
.github/workflows/ci.yml GitHub Actions: tests + quality gate + training smoke test
models/                  model.joblib (model, calibrator, mode models, stats) + registry.json
reports/                 metrics.json, plots (ROC/PR, reliability, cost curve, ...), threshold table
run_local.py             Local server
```

## Dataset and citation

AI4I 2020 Predictive Maintenance Dataset, UCI (CC BY 4.0): https://archive.ics.uci.edu/dataset/601 — S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," 2020 Third International Conference on Artificial Intelligence for Industries (AI4I), pp. 69–74.

## Limitations and next steps

- **Not implemented:** a second real-world dataset (e.g. NASA C-MAPSS needs a different, time-series remaining-useful-life pipeline), SHAP explanations (heavy dependency for Vercel; the sensitivity analysis is a lightweight substitute), user accounts with roles (needs a database and auth provider; the API key is basic access control only), server-side prediction history (Vercel functions are stateless; history lives in the browser).
- Binary failure prediction on a synthetic benchmark with five sensor inputs plus product type; no live sensors.
- The model is fit on the 80% training split so the stored metrics describe exactly this model; refitting on all data is possible but leaves no untouched test set.
- Decision support only; validate with domain experts before any operational use.
