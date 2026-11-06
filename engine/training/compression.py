"""Same videos at two compression levels: how much does a cue degrade, and can quality features tell the levels apart?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_analysis import group_bootstrap_auc


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def common_videos(levels: dict[str, pd.DataFrame], cols: list[str]) -> dict[str, pd.DataFrame]:
    """Keep only videos present (with complete features) at every level."""
    levels = {k: d.dropna(subset=cols) for k, d in levels.items()}
    common = set.intersection(*[set(d.uid) for d in levels.values()])
    return {k: d[d.uid.isin(common)].sort_values("uid").reset_index(drop=True) for k, d in levels.items()}


def cross_level_table(levels: dict[str, pd.DataFrame], cols: list[str], n_boot: int = 200) -> pd.DataFrame:
    """Train on the train split of one level, evaluate on val+test of every level (same videos)."""
    levels = common_videos(levels, cols)
    rows = []
    for tr, dtr in levels.items():
        train = dtr[dtr.split == "train"]
        model = _model().fit(train[cols].values, train.label.values)
        for ev, dev in levels.items():
            e = dev[dev.split.isin(["val", "test"])]
            p = model.predict_proba(e[cols].values)[:, 1]
            auc, lo, hi = group_bootstrap_auc(e.label.values, p, e.group.values, n_boot)
            rows.append(dict(trained_on=tr, evaluated_on=ev, real=int((e.label == 0).sum()),
                             fake=int((e.label == 1).sum()), auc=auc, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def level_detection_auc(levels: dict[str, pd.DataFrame], qcols: list[str], n_splits: int = 5) -> float:
    """Can quality features tell which compression level a video is at? (person-grouped CV AUC, two levels)"""
    levels = common_videos(levels, qcols)
    (_, a), (_, b) = list(levels.items())[:2]
    X = np.vstack([a[qcols].values, b[qcols].values])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    g = np.r_[a.group.values, b.group.values]
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(n_splits, len(set(g)))).split(X, y, g):
        p[te] = _model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))
