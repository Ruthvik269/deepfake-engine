"""Fusion of two cues (fine-tuned CNN and frequency features) on a mixed-quality test set.
Compares weights shared across compression levels with quality-aware weights (level-specific), using
person-grouped cross-validation so no stacker ever scores a person-group it was fitted on."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .feature_analysis import group_bootstrap_auc


def logit(p, eps: float = 1e-4):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def freq_video_scores(df_level: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Frequency cue at one compression level: fit on its train split, score val+test videos."""
    d = df_level.dropna(subset=cols)
    train, ev = d[d.split == "train"], d[d.split.isin(["val", "test"])]
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    m.fit(train[cols].values, train.label.values)
    return pd.DataFrame({"uid": ev.uid.values, "p_freq": m.predict_proba(ev[cols].values)[:, 1]})


def build_fusion_table(cnn_preds: pd.DataFrame, freq_levels: dict[str, pd.DataFrame], cols: list[str],
                       cnn_source: str = "mixed", mixed_name: str = "c23+c40") -> pd.DataFrame:
    """One row per (video, level): CNN probability, frequency probability, label, group, level."""
    parts = []
    for level, dfl in freq_levels.items():
        if cnn_source == "mixed":
            c = cnn_preds[(cnn_preds.trained_on == mixed_name) & (cnn_preds.evaluated_on == level)]
        else:                                                    # model trained at the video's own level
            c = cnn_preds[(cnn_preds.trained_on == level) & (cnn_preds.evaluated_on == level)]
        t = c[["uid", "label", "group", "p"]].rename(columns={"p": "p_cnn"}).merge(freq_video_scores(dfl, cols), on="uid")
        parts.append(t.assign(level=level))
    T = pd.concat(parts, ignore_index=True)
    if T.empty:
        raise ValueError("no videos scored by both cues; check the prediction files and feature files")
    return T


def _oof(T: pd.DataFrame, feats: list[str], n_splits: int = 5) -> np.ndarray:
    X, y, g = T[feats].values, T.label.values, T.group.values
    out = np.zeros(len(T))
    for tr, te in GroupKFold(n_splits=min(n_splits, len(set(g)))).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        out[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def fusion_table(T: pd.DataFrame, levels=("c23", "c40"), n_boot: int = 200) -> pd.DataFrame:
    T = T.copy()
    T["lc"], T["lf"] = logit(T.p_cnn), logit(T.p_freq)
    T["lv"] = (T.level == levels[1]).astype(float)
    T["lv_lc"], T["lv_lf"] = T.lv * T.lc, T.lv * T.lf
    scores = {"CNN only": T.p_cnn.values, "frequency only": T.p_freq.values,
              "fused, weights shared across levels": _oof(T, ["lc", "lf"]),
              "fused, quality-aware weights": _oof(T, ["lc", "lf", "lv", "lv_lc", "lv_lf"])}
    rows = []
    for name, p in scores.items():
        d = T.assign(p=p)
        auc, lo, hi = group_bootstrap_auc(d.label.values, d.p.values, d.group.values, n_boot)
        row = {"strategy": name, "pooled_auc": auc, "ci_low": lo, "ci_high": hi}
        for lv in levels:
            s = d[d.level == lv]
            a, l, h = group_bootstrap_auc(s.label.values, s.p.values, s.group.values, n_boot)
            row[f"auc_at_{lv}"], row[f"ci_{lv}"] = a, f"{l:.3f} to {h:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)
