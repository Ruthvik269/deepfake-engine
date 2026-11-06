"""Baseline real/fake classifier on rPPG window features, evaluated on the official splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

META = {"path", "uid", "video_id", "method", "label", "split", "group", "compression", "start_s", "confidence"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META and pd.api.types.is_numeric_dtype(df[c])]


def make_models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                min_samples_leaf=3, random_state=0, n_jobs=-1),
    }


def _auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def add_uid(df: pd.DataFrame) -> pd.DataFrame:
    """video_id repeats across methods, so a video is identified by method/video_id."""
    if "uid" not in df.columns:
        df = df.assign(uid=df["method"].astype(str) + "/" + df["video_id"].astype(str))
    return df


def make_models_highdim():
    """Strongly regularised logistic regression for embedding features (hundreds of dimensions)."""
    return {f"logreg_C{c}": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=c, class_weight="balanced"))
            for c in (0.001, 0.01)}


def video_level(df: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    t = df[["uid", "method", "label"]].copy()
    t["prob"] = prob
    return t.groupby("uid", as_index=False).agg(method=("method", "first"),
                                                     label=("label", "first"), prob=("prob", "mean"))


def evaluate_baseline(df: pd.DataFrame, columns=None, model_factory=None) -> dict:
    """Train on the official train split; report val/test (window and video level) plus
    person-grouped CV on train."""
    df = add_uid(df)
    cols = list(columns) if columns is not None else feature_columns(df)
    parts = {s: df[df.split == s] for s in ("train", "val", "test")}
    if parts["train"].empty or parts["train"].label.nunique() < 2:
        raise ValueError("train split needs both real and fake windows")
    results: dict = {"n_features": len(cols), "models": {}}
    factory = model_factory or make_models
    for name, model in factory().items():
        X, y = parts["train"][cols].values, parts["train"].label.values
        res: dict = {}
        groups = parts["train"].group.values
        n_splits = min(5, len(set(groups)))
        if n_splits >= 2:
            aucs = []
            for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
                if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                    continue
                m = factory()[name].fit(X[tr], y[tr])
                aucs.append(_auc(y[te], m.predict_proba(X[te])[:, 1]))
            res["cv_auc_train_grouped"] = float(np.mean(aucs)) if aucs else float("nan")
        model.fit(X, y)
        for s in ("val", "test"):
            d = parts[s]
            if d.empty:
                continue
            p = model.predict_proba(d[cols].values)[:, 1]
            v = video_level(d, p)
            res[s] = {
                "window_auc": _auc(d.label.values, p),
                "video_auc": _auc(v.label.values, v.prob.values),
                "video_acc": float(accuracy_score(v.label, v.prob > 0.5)),
                "video_balanced_acc": float(balanced_accuracy_score(v.label, v.prob > 0.5)),
                "n_videos": int(len(v)),
            }
            if s == "test":
                real = v[v.method == "original"]
                res["test_auc_by_method"] = {
                    m: _auc(np.r_[real.label.values, g.label.values], np.r_[real.prob.values, g.prob.values])
                    for m, g in v[v.method != "original"].groupby("method")
                }
        results["models"][name] = res
    return results
