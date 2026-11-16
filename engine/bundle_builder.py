"""Build the inference bundle from the cached experiment outputs (frame features, fine-tuned CNN predictions
and weights). Calibration and thresholds use the validation split only; the test split gives the reference numbers."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from engine.branches.frequency import FREQ_NAMES
from engine.branches.quality import QUALITY_NAMES

from .bundle import RANGE_COLS, familiarity_z, level_stats_from, logit

LEVELS = ["c23", "c40"]


def youden_threshold(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    best, thr = -1.0, 0.5
    for t in np.unique(p):
        pred = p >= t
        j = pred[y == 1].mean() - pred[y == 0].mean()
        if j > best:
            best, thr = j, float(t)
    return thr


def _bands(val_scores, val_labels, test_scores, test_labels, low_p: float = 0.20, high_p: float = 0.80) -> dict:
    """Three score bands per level with FIXED edges on the calibrated score (equal-prior probability of fake):
    high >= high_p, low < low_p, uncertain in between. The edges do not depend on how well validation separates the classes, so the
    middle band cannot vanish when a model gets better in-domain (an earlier version tied the edges to validation error rates and
    collapsed to two bands). The share of real and fake TEST videos in each band is stored as the reference, plus the validation
    error rates at the edges for information."""
    if not 0.0 < low_p < high_p < 1.0:
        raise ValueError("need 0 < low_p < high_p < 1")
    vs, vl = np.asarray(val_scores), np.asarray(val_labels)
    ts, tl = np.asarray(test_scores), np.asarray(test_labels)
    rates = {}
    for name, cls in (("real", 0), ("fake", 1)):
        x = ts[tl == cls]
        hi, lo = float((x >= high_p).mean()), float((x < low_p).mean())
        rates[name] = {"high": hi, "uncertain": max(0.0, 1.0 - hi - lo), "low": lo, "n": int(len(x))}
    return {"mode": "calibrated probability", "t_low": float(low_p), "t_high": float(high_p), "rates_test": rates,
            "val_real_above_high": float((vs[vl == 0] >= high_p).mean()), "val_fake_below_low": float((vs[vl == 1] < low_p).mean())}


def build_bundle(cache_dir, out_dir, levels=LEVELS, arch: str = "resnet18", preds_dir=None, weights=None) -> dict:
    """arch: the network the weights belong to (stored in the bundle; the engine builds that network). preds_dir: where that
    network's finetune_preds_<level>.csv files are (default: the cache). weights: level -> weight file (default:
    <cache>/models/resnet18_<level>.pt). The quality, familiarity and frequency parts always come from the cache's frame features."""
    cache, out = Path(cache_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ff = {lv: pd.read_csv(cache / f"frame_features_{lv}.csv", dtype={"uid": str}) for lv in levels}
    pdir = Path(preds_dir) if preds_dir else cache
    preds = {lv: pd.read_csv(pdir / f"finetune_preds_{lv}.csv", dtype={"uid": str}) for lv in levels}

    train = {lv: ff[lv][ff[lv].split == "train"] for lv in levels}
    X = np.vstack([train[lv][QUALITY_NAMES].values for lv in levels])
    y = np.concatenate([np.full(len(train[lv]), i) for i, lv in enumerate(levels)])
    quality_clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
    allq = pd.concat(train.values())
    range_mean = {c: float(allq[c].mean()) for c in RANGE_COLS}
    range_std = {c: float(allq[c].std()) for c in RANGE_COLS}
    level_stats = {lv: level_stats_from(train[lv]) for lv in levels}
    z_limits = {}
    for lv in levels:                                            # limit: beyond 1.25x the 99th percentile of the training videos
        zmax = [max(familiarity_z(r, level_stats[lv]).values()) for r in train[lv][RANGE_COLS].to_dict("records")]
        z_limits[lv] = float(max(4.0, 1.25 * np.quantile(zmax, 0.99)))
    held = pd.concat([ff[lv][ff[lv].split.isin(["val", "test"])] for lv in levels])
    flagged = np.mean([min(max(familiarity_z(r, level_stats[lv]).values()) / z_limits[lv] for lv in levels) > 1.0
                       for r in held[RANGE_COLS].to_dict("records")])

    crop_px_p10 = {lv: float(np.quantile(train[lv]["q_crop_px"].dropna(), 0.10)) for lv in levels}
    freq_models = {}
    for lv in levels:
        t = train[lv].dropna(subset=FREQ_NAMES)
        freq_models[lv] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(
            t[FREQ_NAMES].values, t.label.values)

    calibrators, reference, bands = {}, {}, {}
    for lv in levels:
        P = preds[lv]
        P = P[(P.trained_on == lv) & (P.evaluated_on == lv)]
        val, test = P[P.split == "val"], P[P.split == "test"]
        platt = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(logit(val.p.values).reshape(-1, 1), val.label.values)
        a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
        cal = lambda p, a=a, b=b: 1 / (1 + np.exp(-(a * logit(p) + b)))
        thr = youden_threshold(val.label.values, cal(val.p.values))
        pred = cal(test.p.values) >= thr
        tpr, fpr = float(pred[test.label.values == 1].mean()), float(pred[test.label.values == 0].mean())
        calibrators[lv] = {"a": a, "b": b, "threshold": thr}
        bands[lv] = _bands(cal(val.p.values), val.label.values, cal(test.p.values), test.label.values)
        reference[lv] = {"auc_val": float(roc_auc_score(val.label, val.p)), "auc_test": float(roc_auc_score(test.label, test.p)),
                         "balanced_accuracy_test": (tpr + 1 - fpr) / 2, "true_positive_rate_test": tpr, "false_positive_rate_test": fpr,
                         "n_real_test": int((test.label == 0).sum()), "n_fake_test": int((test.label == 1).sum())}

    cnn_files = {}
    for lv in levels:
        src = Path(weights[lv]) if weights else cache / "models" / f"resnet18_{lv}.pt"
        shutil.copy(src, out / f"cnn_{lv}.pt")
        cnn_files[lv] = f"cnn_{lv}.pt"

    meta = {"levels": list(levels), "arch": arch, "reference": reference, "familiarity": {"limits": z_limits, "flagged_share_heldout": float(flagged)},
            "notes": ["Trained and evaluated on FaceForensics++ (Deepfakes, Face2Face, FaceSwap, NeuralTextures) only.",
                      "Calibration assumes equal real and fake priors; the score is a ranking aid, not a probability for your video.",
                      "Reference numbers come from the official test split (18 real videos per level), so they are uncertain."]}
    joblib.dump({"levels": list(levels), "quality_clf": quality_clf, "quality_cols": QUALITY_NAMES, "range_mean": range_mean,
                 "range_std": range_std, "level_stats": level_stats, "z_limits": z_limits, "freq_models": freq_models, "freq_cols": FREQ_NAMES, "calibrators": calibrators, "bands": bands, "crop_px_p10": crop_px_p10,
                 "cnn_files": cnn_files, "arch": arch, "meta": meta}, out / "bundle.joblib")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta
