"""Quality-aware routing: on a mixed-quality test set (the same videos at several compression levels), compare
one model for everything with using the model that matches each video's detected level."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

from .feature_analysis import group_bootstrap_auc


def _auc(d: pd.DataFrame, n_boot: int):
    if d.label.nunique() < 2:
        return float("nan"), float("nan"), float("nan")
    if n_boot <= 0:                                           # point estimate only
        return float(roc_auc_score(d.label, d.p)), float("nan"), float("nan")
    return group_bootstrap_auc(d.label.values, d.p.values, d.group.values, n_boot)


def routing_table(P: pd.DataFrame, levels=("c23", "c40"), n_boot: int = 200) -> pd.DataFrame:
    """P: video-level predictions with columns uid, label, group, p, trained_on, evaluated_on.
    Only (video, level) pairs that every model scored are used, so all strategies see the same data."""
    P = P[P.evaluated_on.isin(levels)].copy()
    keyed = {m: set(zip(g.uid, g.evaluated_on)) for m, g in P.groupby("trained_on")}
    common = set.intersection(*keyed.values())
    P = P[[k in common for k in zip(P.uid, P.evaluated_on)]]
    strategies = {f"one model, trained on {m}": g for m, g in P.groupby("trained_on")}
    matched = P[P.trained_on == P.evaluated_on]
    if set(matched.trained_on) >= set(levels):
        strategies["quality-routed: model matched to the video's level"] = matched
    rows = []
    for name, d in strategies.items():
        auc, lo, hi = _auc(d, n_boot)
        row = {"strategy": name, "pooled_auc": auc, "ci_low": lo, "ci_high": hi, "videos_x_levels": len(d)}
        for lv in levels:
            sub = d[d.evaluated_on == lv]
            row[f"auc_at_{lv}"] = _auc(sub, 0)[0] if len(sub) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pooled_auc", ascending=False).reset_index(drop=True)
