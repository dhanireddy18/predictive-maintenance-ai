"""Train the Predictive Maintenance models and write evaluation artefacts.

v3 pipeline
-----------
1. Physics-based engineered features + product Type (src/features.py).
2. Random Forest + Gradient Boosting soft-voting ensemble for "will it fail?".
3. Probability CALIBRATION (Platt scaling fitted on out-of-fold predictions),
   so "72 %" means roughly 72 out of 100 similar machines fail.
4. Decision threshold tuned on out-of-fold training predictions only
   (max recall while precision >= 80 %). The 20 % test set stays untouched.
5. COST-based analysis: expected cost per 1000 machines for every threshold, and the
   cost-optimal threshold for the cost settings (--cost-fn / --cost-fp).
6. Failure-MODE models (tool wear / heat / power / overstrain) for "what will fail?".
7. Training-data statistics for drift and out-of-range monitoring in the API.
8. A model registry (models/registry.json) and optional archived copies (--archive).

Usage:
    python src/train_model.py                        # ~1 min, no robustness check
    python src/train_model.py --robustness-only      # adds the 5-split check (~3 min)
    python src/train_model.py --seeds 0 --no-plots   # fastest (used by CI)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, fbeta_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.calibration import PlattCalibrator  # noqa: E402
from src.features import (FEATURE_NAMES, MODES, RAW_COLUMNS, TARGET, TYPE_COLUMN,  # noqa: E402
                          build_from_frame)

MODEL_VERSION = "3.0"
MIN_PRECISION = 0.80   # operating-point constraint used when tuning the threshold (guide floor is 0.70)
DEFAULT_COST_FN = 5000.0   # illustrative cost of ONE missed failure (unplanned downtime)
DEFAULT_COST_FP = 300.0    # illustrative cost of ONE false alarm (needless inspection)
# Fine steps at low probabilities (where borderline tool-wear cases live), 1-point steps above 10 %.
GRID = np.round(np.concatenate([np.arange(0.01, 0.10, 0.0025), np.arange(0.10, 0.91, 0.01)]), 4)
API_FIELDS = ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear"]
TARGET_RANGES = {      # the "good target" ranges from the evaluation guide
    "recall": (0.85, 0.95), "precision": (0.70, 0.85), "f2": (0.80, 0.90),
    "f1": (0.75, 0.85), "roc_auc": (0.97, 0.99),
}


# ----------------------------------------------------------------------------- models
def make_baseline(seed: int = 42) -> RandomForestClassifier:
    """The ORIGINAL model (5 raw features), kept only for the before/after comparison."""
    return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=-1)


def make_model(seed: int = 42) -> VotingClassifier:
    rf = RandomForestClassifier(n_estimators=300, max_features=0.6, class_weight="balanced_subsample",
                                random_state=seed, n_jobs=-1)
    gb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=200,
                                        class_weight="balanced", random_state=seed)
    return VotingClassifier([("rf", rf), ("gb", gb)], voting="soft")


def make_mode_model(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, max_features=0.6, min_samples_leaf=2,
                                  class_weight="balanced_subsample", random_state=seed, n_jobs=-1)


# ----------------------------------------------------------------------------- data
def load_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    need = RAW_COLUMNS + [TYPE_COLUMN, TARGET]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    modes = [m for m in MODES if m in df.columns]          # optional: only if all modes are present
    modes = modes if len(modes) == len(MODES) else []
    clean = df[need + modes].copy()
    for c in RAW_COLUMNS + [TARGET] + modes:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")
    clean[TYPE_COLUMN] = clean[TYPE_COLUMN].astype(str).str.strip().str.upper()
    clean = clean.dropna().drop_duplicates()
    clean = clean[clean[TYPE_COLUMN].isin(["L", "M", "H"]) & clean[TARGET].isin([0, 1])]
    clean[TARGET] = clean[TARGET].astype(int)
    if clean[TARGET].nunique() != 2:
        raise ValueError("Training data must contain both failure labels 0 and 1.")
    return clean.reset_index(drop=True)


def file_sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- metrics
def metrics_at(y_true, proba, thr: float, score=None) -> dict:
    """Metrics at a threshold. `score` (optional) is the raw ranking score used for AUC."""
    score = proba if score is None else score
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
        "brier": float(brier_score_loss(y_true, proba)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_threshold(y_true, proba) -> float:
    """Highest recall among thresholds with precision >= MIN_PRECISION (ties -> higher F2).

    Calibrated probabilities have wide plateaus where many thresholds give the identical alert
    set. We return the MIDDLE of the best plateau rather than its edge, so the threshold is a
    sensible, stable number instead of an arbitrary boundary value.
    """
    scored = []
    for t in GRID:
        pred = (proba >= t).astype(int)
        if pred.sum() == 0 or precision_score(y_true, pred, zero_division=0) < MIN_PRECISION:
            continue
        scored.append((t, (recall_score(y_true, pred), fbeta_score(y_true, pred, beta=2, zero_division=0))))
    if not scored:
        return 0.5
    best_key = max(k for _, k in scored)
    plateau = [t for t, k in scored if k == best_key]
    return float(np.round(np.median(plateau), 3))


def count_table(y_true, proba) -> list[dict]:
    """Confusion counts for every threshold in GRID (used by the cost calculator)."""
    rows = []
    for t in GRID:
        pred = proba >= t
        tp = int(((pred) & (y_true == 1)).sum()); fp = int(((pred) & (y_true == 0)).sum())
        fn = int(((~pred) & (y_true == 1)).sum()); tn = int(((~pred) & (y_true == 0)).sum())
        rows.append({"t": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return rows


def cost_optimal(table: list[dict], cost_fn: float, cost_fp: float) -> float:
    best, best_cost = 0.5, float("inf")
    for r in table:
        c = r["fn"] * cost_fn + r["fp"] * cost_fp
        if c < best_cost - 1e-9:
            best, best_cost = r["t"], c
    return best


def oof_proba(X, y, seed: int) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        oof[va] = make_model(seed).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return oof


def fit_calibrator(oof_raw, y) -> PlattCalibrator:
    return PlattCalibrator().fit(oof_raw, y)


# ----------------------------------------------------------------------------- pipeline
def run_once(clean: pd.DataFrame, seed: int, keep_model: bool = False):
    y = clean[TARGET].to_numpy()
    X = build_from_frame(clean)
    Xb = clean[RAW_COLUMNS].to_numpy(dtype=float)                 # baseline = 5 raw features
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.20, random_state=seed, stratify=y)

    base = make_baseline(seed).fit(Xb[idx_tr], y[idx_tr])
    p_base = base.predict_proba(Xb[idx_te])[:, 1]

    oof_raw = oof_proba(X[idx_tr], y[idx_tr], seed)
    calibrator = fit_calibrator(oof_raw, y[idx_tr])
    oof_cal = calibrator.predict(oof_raw)
    thr = select_threshold(y[idx_tr], oof_cal)

    model = make_model(seed).fit(X[idx_tr], y[idx_tr])
    p_raw = model.predict_proba(X[idx_te])[:, 1]
    p_cal = calibrator.predict(p_raw)
    res = {
        "baseline_at_0.5": metrics_at(y[idx_te], p_base, 0.5),
        "improved_at_0.5": metrics_at(y[idx_te], p_raw, 0.5),          # uncalibrated, fixed 0.5
        "improved_tuned": metrics_at(y[idx_te], p_cal, thr, score=p_raw),  # calibrated + tuned
    }
    if keep_model:
        return res, dict(model=model, calibrator=calibrator, thr=thr, idx_tr=idx_tr, idx_te=idx_te,
                         y=y, X=X, y_te=y[idx_te], p_new=p_cal, p_raw=p_raw, p_base=p_base,
                         oof_cal=oof_cal, oof_y=y[idx_tr])
    return res


def train_modes(clean: pd.DataFrame, ctx: dict, seed: int):
    """One binary Random Forest per failure mode. Returns (models, metrics)."""
    present = [m for m in MODES if m in clean.columns]
    if not present:
        return {}, {}
    X, idx_tr, idx_te = ctx["X"], ctx["idx_tr"], ctx["idx_te"]
    models, mets = {}, {}
    for m in present:
        ym = clean[m].to_numpy().astype(int)
        mdl = make_mode_model(seed).fit(X[idx_tr], ym[idx_tr])
        p = mdl.predict_proba(X[idx_te])[:, 1]
        pred = (p >= 0.5).astype(int)
        mets[m] = {"support_test": int(ym[idx_te].sum()),
                   "recall": float(recall_score(ym[idx_te], pred, zero_division=0)),
                   "precision": float(precision_score(ym[idx_te], pred, zero_division=0)),
                   "roc_auc": float(roc_auc_score(ym[idx_te], p)) if ym[idx_te].sum() else None}
        models[m] = mdl
    return models, mets


def train_stats(clean: pd.DataFrame, idx_tr) -> dict:
    stats = {}
    tr = clean.iloc[idx_tr]
    for api_name, col in zip(API_FIELDS, RAW_COLUMNS):
        v = tr[col].to_numpy(dtype=float)
        stats[api_name] = {"mean": float(v.mean()), "std": float(v.std() or 1.0), "median": float(np.median(v)),
                           "min": float(v.min()), "max": float(v.max()),
                           "p01": float(np.percentile(v, 1)), "p99": float(np.percentile(v, 99))}
    return stats


def robustness_runs(clean: pd.DataFrame, n: int) -> dict:
    runs = [run_once(clean, s)["improved_tuned"] for s in range(n)]
    out = {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs]))}
           for k in ("recall", "precision", "f1", "f2", "roc_auc", "accuracy")}
    out["n"] = n
    return out


# ----------------------------------------------------------------------------- plots
def make_plots(out_dir: Path, ctx: dict, tuned: dict, importances: np.ndarray, table: list[dict],
               cost_fn: float, cost_fp: float, cost_thr: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve, roc_curve

    out_dir.mkdir(parents=True, exist_ok=True)
    y, p, pr_, pb = ctx["y_te"], ctx["p_new"], ctx["p_raw"], ctx["p_base"]
    c_new, c_base, c_ok = "#1f9d7a", "#c0504d", "#5b7bd5"

    fig, ax = plt.subplots(figsize=(4.4, 4))
    cm = np.array([[tuned["tn"], tuned["fp"]], [tuned["fn"], tuned["tp"]]])
    ax.imshow(cm, cmap="Greens")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=16, color="black" if v < cm.max() * .6 else "white")
    ax.set_xticks([0, 1], ["No failure", "Failure"]); ax.set_yticks([0, 1], ["No failure", "Failure"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix (threshold {tuned['threshold']:.2f})")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    for pp, lab, col in ((pr_, "Improved", c_new), (pb, "Baseline", c_base)):
        fpr, tpr, _ = roc_curve(y, pp); axs[0].plot(fpr, tpr, color=col, label=f"{lab} (AUC {roc_auc_score(y, pp):.3f})")
        pr, rc, _ = precision_recall_curve(y, pp); axs[1].plot(rc, pr, color=col, label=f"{lab} (AP {average_precision_score(y, pp):.3f})")
    axs[0].plot([0, 1], [0, 1], "--", color="grey", lw=1); axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve"); axs[0].legend(loc="lower right")
    axs[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve"); axs[1].legend(loc="lower left")
    fig.tight_layout(); fig.savefig(out_dir / "roc_pr_curves.png", dpi=150); plt.close(fig)

    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(np.array(FEATURE_NAMES)[order], importances[order], color=c_ok)
    ax.set_title("Feature importance (Random Forest member of the ensemble)"); ax.set_xlabel("Importance"); fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150); plt.close(fig)

    ts = GRID
    rows = [metrics_at(y, p, t, score=pr_) for t in ts]
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, col in (("recall", c_new), ("precision", c_ok), ("f2", "#e0a030")):
        ax.plot(ts, [r[k] for r in rows], label=k.capitalize() if k != "f2" else "F2", color=col)
    ax.axvline(tuned["threshold"], color="black", ls="--", lw=1, label=f"Chosen threshold {tuned['threshold']:.2f}")
    ax.set(xlabel="Decision threshold (calibrated probability)", ylabel="Score", title="Threshold trade-off on the test set"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out_dir / "threshold_tradeoff.png", dpi=150); plt.close(fig)
    pd.DataFrame(rows).round(4).to_csv(out_dir / "threshold_table.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for pp, lab, col in ((pr_, "Raw ensemble", c_base), (p, "Calibrated", c_new)):
        fr, mp = calibration_curve(y, pp, n_bins=8, strategy="uniform")
        ax.plot(mp, fr, "o-", color=col, label=lab)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Perfect")
    ax.set(xlabel="Predicted probability", ylabel="Observed failure rate", title="Reliability (test set)"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out_dir / "reliability_curve.png", dpi=150); plt.close(fig)

    n = sum(table[0][k] for k in ("tp", "fp", "fn", "tn"))
    cost = [(r["fn"] * cost_fn + r["fp"] * cost_fp) / n * 1000 for r in table]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(GRID, cost, color=c_ok)
    ax.axvline(tuned["threshold"], color="black", ls="--", lw=1, label=f"Chosen {tuned['threshold']:.2f}")
    ax.axvline(cost_thr, color=c_new, ls=":", lw=2, label=f"Cost-optimal {cost_thr:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Expected cost per 1000 machines",
           title=f"Cost curve (missed failure = {cost_fn:,.0f}, false alarm = {cost_fp:,.0f})"); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out_dir / "cost_curve.png", dpi=150); plt.close(fig)


def pct(x): return f"{x * 100:.2f}%"


def update_registry(models_dir: Path, entry: dict, replace_last_for: str | None = None):
    reg_path = models_dir / "registry.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else []
    if replace_last_for and reg and reg[-1].get("trained_at") == replace_last_for:
        reg[-1].update(entry)
    else:
        reg.append(entry)
    reg_path.write_text(json.dumps(reg[-30:], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "dataset" / "ai4i2020.csv"))
    ap.add_argument("--output", default=str(ROOT / "models" / "model.joblib"))
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, default=0, help="repeated-split robustness runs during training (0 = skip)")
    ap.add_argument("--robustness-only", action="store_true", help="only add the multi-split check to an existing model")
    ap.add_argument("--robustness-seeds", type=int, default=5)
    ap.add_argument("--cost-fn", type=float, default=DEFAULT_COST_FN, help="cost of one missed failure")
    ap.add_argument("--cost-fp", type=float, default=DEFAULT_COST_FP, help="cost of one false alarm")
    ap.add_argument("--archive", action="store_true", help="also keep a versioned copy in models/archive/")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.output); rep = Path(a.reports)

    clean = load_clean(a.csv)
    print(f"Rows used after cleaning: {len(clean)} | failures: {int(clean[TARGET].sum())} ({clean[TARGET].mean() * 100:.2f}%)")

    if a.robustness_only:
        bundle = joblib.load(out)
        rb = robustness_runs(clean, a.robustness_seeds)
        bundle["metrics"]["robustness"] = rb
        joblib.dump(bundle, out, compress=3)
        (rep / "metrics.json").write_text(json.dumps(bundle["metrics"], indent=2))
        update_registry(out.parent, {"robustness": rb}, replace_last_for=bundle.get("trained_at"))
        print(f"\n=== Robustness over {rb['n']} different train/test splits (mean +/- std) ===")
        for k, v in rb.items():
            if k != "n":
                print(f"  {k:9s}: {pct(v['mean'])} +/- {v['std'] * 100:.2f}")
        print(f"Done in {time.time() - t0:.0f}s"); return

    res, ctx = run_once(clean, a.seed, keep_model=True)
    tuned, b05 = res["improved_tuned"], res["baseline_at_0.5"]
    print(f"\n=== Headline run (80/20 stratified split, seed {a.seed}) ===")
    print(f"Baseline  (5 raw features, thr 0.50): recall {pct(b05['recall'])}  precision {pct(b05['precision'])}  F2 {pct(b05['f2'])}  AUC {pct(b05['roc_auc'])}")
    print(f"Improved  (calibrated, thr {tuned['threshold']:.2f}):     recall {pct(tuned['recall'])}  precision {pct(tuned['precision'])}  F1 {pct(tuned['f1'])}  F2 {pct(tuned['f2'])}  AUC {pct(tuned['roc_auc'])}  acc {pct(tuned['accuracy'])}")
    print(f"Brier score (lower = better calibrated): raw {res['improved_at_0.5']['brier']:.4f} -> calibrated {tuned['brier']:.4f}")
    print(f"Confusion matrix [[TN FP] [FN TP]]: [[{tuned['tn']} {tuned['fp']}] [{tuned['fn']} {tuned['tp']}]]")

    table = count_table(ctx["oof_y"], ctx["oof_cal"])      # cross-validated on the TRAINING split only
    cost_thr = cost_optimal(table, a.cost_fn, a.cost_fp)
    print(f"Cost-optimal threshold for (missed={a.cost_fn:,.0f}, false alarm={a.cost_fp:,.0f}): {cost_thr:.2f}")

    mode_models, mode_metrics = train_modes(clean, ctx, a.seed)
    for m, v in mode_metrics.items():
        auc = f"{v['roc_auc'] * 100:.1f}%" if v["roc_auc"] is not None else "n/a"
        print(f"  mode {m}: recall {pct(v['recall'])}  precision {pct(v['precision'])}  AUC {auc}  (test failures: {v['support_test']})")

    robust = robustness_runs(clean, a.seeds) if a.seeds > 0 else None
    if robust:
        print(f"\n=== Robustness over {robust['n']} splits ===")
        for k, v in robust.items():
            if k != "n":
                print(f"  {k:9s}: {pct(v['mean'])} +/- {v['std'] * 100:.2f}")

    model, thr = ctx["model"], ctx["thr"]
    importances = model.named_estimators_["rf"].feature_importances_
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics = {"headline": tuned, "baseline": b05, "improved_at_0.5": res["improved_at_0.5"], "robustness": robust,
               "targets": TARGET_RANGES, "test_rows": int(len(ctx["y_te"])), "train_rows": int(len(ctx["idx_tr"])),
               "seed": a.seed, "modes": mode_metrics}
    bundle = {
        "model": model, "calibrator": ctx["calibrator"], "threshold": thr, "watch_threshold": round(thr * 0.3, 3),
        "mode_models": mode_models, "train_stats": train_stats(clean, ctx["idx_tr"]),
        "threshold_table": table, "table_rows": int(len(ctx["oof_y"])),
        "cost": {"cost_fn": a.cost_fn, "cost_fp": a.cost_fp, "optimal_threshold": cost_thr},
        "feature_names": FEATURE_NAMES, "version": MODEL_VERSION, "trained_at": trained_at,
        "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "dataset_sha256": file_sha256(a.csv), "metrics": metrics,
        "feature_importance": {n: float(v) for n, v in zip(FEATURE_NAMES, importances)},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    print(f"\nSaved model bundle: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if a.archive:
        arch = out.parent / "archive"; arch.mkdir(exist_ok=True)
        dest = arch / f"model_v{MODEL_VERSION}_{trained_at.replace(':', '').replace('-', '')}.joblib"
        shutil.copy(out, dest); print(f"Archived copy: {dest}")
    update_registry(out.parent, {
        "version": MODEL_VERSION, "trained_at": trained_at, "sklearn": sklearn.__version__, "numpy": np.__version__,
        "dataset_sha256": bundle["dataset_sha256"][:16], "rows": int(len(clean)), "threshold": thr,
        "recall": round(tuned["recall"], 4), "precision": round(tuned["precision"], 4),
        "f2": round(tuned["f2"], 4), "roc_auc": round(tuned["roc_auc"], 4), "robustness": robust})

    rep.mkdir(parents=True, exist_ok=True)
    (rep / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not a.no_plots:
        make_plots(rep, ctx, tuned, importances, table, a.cost_fn, a.cost_fp, cost_thr)
        print(f"Plots + threshold_table.csv written to {rep}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
