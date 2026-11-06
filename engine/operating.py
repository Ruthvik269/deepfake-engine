"""Operating points: how many fakes are caught at fixed false-alarm rates, with person-group bootstrap intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from .external import group_of


def tpr_at_fpr(labels, scores, fprs=(0.05, 0.10, 0.20, 0.30)) -> dict:
    """Share of fakes caught at the best threshold whose false-alarm rate does not exceed each target."""
    fpr, tpr, _ = roc_curve(labels, scores)
    return {f: float(tpr[max(int(np.searchsorted(fpr, f, side="right")) - 1, 0)]) for f in fprs}


def bootstrap_tpr_at_fpr(labels, scores, groups, fprs=(0.05, 0.10, 0.20, 0.30), n_boot: int = 300, seed: int = 0) -> dict:
    labels, scores, groups = np.asarray(labels), np.asarray(scores, float), np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = {f: [] for f in fprs}
    for _ in range(n_boot):
        rows = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if len(set(labels[rows])) < 2:
            continue
        for f, v in tpr_at_fpr(labels[rows], scores[rows], fprs).items():
            draws[f].append(v)
    return {f: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for f, v in draws.items() if v}


def operating_table(sets: dict[str, pd.DataFrame], fprs=(0.05, 0.10, 0.20, 0.30), n_boot: int = 300) -> pd.DataFrame:
    """sets: name -> DataFrame with label, score (any ranking score), group. One row per set."""
    rows = []
    for name, d in sets.items():
        if d.label.nunique() < 2:                                 # needs both real and fake videos
            continue
        pt = tpr_at_fpr(d.label, d.score, fprs)
        ci = bootstrap_tpr_at_fpr(d.label, d.score, d.group, fprs, n_boot)
        row = {"set": name, "real": int((d.label == 0).sum()), "fake": int((d.label == 1).sum()),
               "people": int(d.group.nunique()), "auc": float(roc_auc_score(d.label, d.score))}
        for f in fprs:
            lo, hi = ci.get(f, (float("nan"), float("nan")))
            row[f"caught_at_{int(f * 100)}pct_false_alarms"] = f"{pt[f]:.0%} ({lo:.0%} to {hi:.0%})"
        rows.append(row)
    return pd.DataFrame(rows)


def load_ff_set(path, level: str, splits) -> pd.DataFrame:
    """Video-level FaceForensics++ predictions of the model trained and tested at `level` -> label, score, group."""
    P = pd.read_csv(path, dtype={"uid": str})
    P = P[(P.trained_on == level) & (P.evaluated_on == level) & P.split.isin(list(splits))]
    return P[["label", "p", "group"]].rename(columns={"p": "score"}).reset_index(drop=True)


def load_external_set(path) -> pd.DataFrame:
    """A result file from scripts/evaluate_external.py -> label, score (the engine's CALIBRATED score), group (person from the file name).
    The calibrated score is what the engine reports. The raw model score is not used here: when videos are routed to different
    level models (c23-like and c40-like), raw scores of different models are not comparable, so pooling them understates the result."""
    R = pd.read_csv(path)
    R = R[R.status == "ok"].copy()
    R["group"] = R.path.map(group_of)
    return R[["label", "score", "group"]].reset_index(drop=True)
