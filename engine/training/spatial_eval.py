"""Crop-level training on embeddings, video-level evaluation, optionally across compression levels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_analysis import group_bootstrap_auc


def sp_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("sp_")]


def video_scores(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    t = df[["uid", "label", "group", "method"]].assign(p=p)
    return t.groupby("uid", as_index=False).agg(label=("label", "first"), group=("group", "first"),
                                                method=("method", "first"), p=("p", "mean"))


def cross_level_crop_table(levels: dict[str, pd.DataFrame], C: float = 0.01, n_boot: int = 200) -> pd.DataFrame:
    """Train on the train-split crops of one level; evaluate (mean over crops per video) on val+test of every level,
    using only videos present at all levels."""
    common = set.intersection(*[set(d.uid) for d in levels.values()])
    levels = {k: d[d.uid.isin(common)] for k, d in levels.items()}
    rows = []
    for tr, dtr in levels.items():
        cols = sp_columns(dtr)
        train = dtr[dtr.split == "train"]
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=C, class_weight="balanced"))
        model.fit(train[cols].values, train.label.values)
        for ev, dev in levels.items():
            e = dev[dev.split.isin(["val", "test"])]
            v = video_scores(e, model.predict_proba(e[cols].values)[:, 1])
            auc, lo, hi = group_bootstrap_auc(v.label.values, v.p.values, v.group.values, n_boot)
            rows.append(dict(trained_on=tr, evaluated_on=ev, real=int((v.label == 0).sum()),
                             fake=int((v.label == 1).sum()), auc=auc, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)
