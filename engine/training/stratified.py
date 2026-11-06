"""Does a cue work better on better-quality video? Out-of-fold predictions (person-grouped), then AUC per
quality tercile. This is the empirical basis for a quality-aware fusion."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_analysis import group_bootstrap_auc


def oof_predictions(df: pd.DataFrame, cols: list[str], n_splits: int = 5) -> np.ndarray:
    """Each video is predicted by a model that never saw its person-group (GroupKFold)."""
    X, y, g = df[cols].values, df.label.values, df.group.values
    p = np.full(len(df), np.nan)
    for tr, te in GroupKFold(n_splits=min(n_splits, len(set(g)))).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def stratified_auc(df: pd.DataFrame, p: np.ndarray, metric: str, n_bins: int = 3, n_boot: int = 200) -> pd.DataFrame:
    d = df.assign(p=p)
    d["bin"] = pd.qcut(d[metric], n_bins, labels=False, duplicates="drop")
    rows = []
    for b, g in d.groupby("bin"):
        row = dict(metric=metric, bin=int(b), low=g[metric].min(), high=g[metric].max(),
                   real=int((g.label == 0).sum()), fake=int((g.label == 1).sum()))
        if g.label.nunique() == 2 and (g.label == 0).sum() >= 5:
            row["auc"], row["ci_low"], row["ci_high"] = group_bootstrap_auc(g.label.values, g.p.values, g.group.values, n_boot)
        rows.append(row)
    return pd.DataFrame(rows)
