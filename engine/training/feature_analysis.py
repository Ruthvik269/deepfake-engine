"""Descriptive analysis of rPPG window features: which features separate real from fake,
and is the pulse even detectable? (Descriptive only - do not use it to pick features and
then report test scores on the same data.)"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .rppg_baseline import add_uid, feature_columns


def video_table(df: pd.DataFrame) -> pd.DataFrame:
    df = add_uid(df)
    cols = feature_columns(df)
    g = df.groupby("uid")
    v = g[cols].mean()
    v["label"] = g["label"].first()
    v["method"] = g["method"].first()
    v["group"] = g["group"].first()
    return v.reset_index()


def group_bootstrap_auc(y, x, groups, n_boot=300, seed=0):
    """AUC of x for label y (P(fake value > real value)) with a 95% CI that resamples whole
    groups (a pair's real videos and the fakes made from them stay together)."""
    y, x, groups = np.asarray(y), np.asarray(x, float), np.asarray(groups)
    auc = float(roc_auc_score(y, x))
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        if len(set(y[rows])) == 2:
            boots.append(roc_auc_score(y[rows], x[rows]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def feature_report(df: pd.DataFrame, n_boot: int = 300) -> pd.DataFrame:
    """One row per feature: video-level AUC (fake vs real) with a group-bootstrap 95% CI."""
    v = video_table(df)
    rows = []
    for c in [c for c in feature_columns(add_uid(df)) if c in v.columns]:
        x = v[c].values
        if np.nanstd(x) == 0 or np.isnan(x).any():
            continue
        auc, lo, hi = group_bootstrap_auc(v.label, x, v.group, n_boot)
        rows.append(dict(feature=c, auc=auc, ci_low=lo, ci_high=hi,
                         excludes_0_5=bool(lo > 0.5 or hi < 0.5),
                         median_real=float(np.median(x[v.label == 0])),
                         median_fake=float(np.median(x[v.label == 1]))))
    out = pd.DataFrame(rows)
    out["strength"] = (out.auc - 0.5).abs()
    return out.sort_values("strength", ascending=False).drop(columns="strength").reset_index(drop=True)


def pulse_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Is a pulse detectable at all? Window-level stats of the POS pulse, by class."""
    d = df.assign(cls=np.where(df.label == 0, "real", "fake"))
    return d.groupby("cls").apply(lambda g: pd.Series({
        "windows": len(g),
        "median_snr_pos_db": g["snr_pos"].median(),
        "share_snr_above_0dB": (g["snr_pos"] > 0).mean(),
        "share_snr_above_3dB": (g["snr_pos"] > 3).mean(),
        "share_hr_50_120": g["hr_pos"].between(50, 120).mean(),
    }), include_groups=False)


def paired_snr_comparison(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str = "snr_pos") -> dict:
    """Same real videos in two versions (a, b), e.g. raw vs c23. Per-video mean SNR, paired."""
    def per_video(d):
        d = add_uid(d)
        d = d[d.label == 0]
        return d.groupby("uid")[col].mean()
    a, b = per_video(df_a), per_video(df_b)
    both = a.index.intersection(b.index)
    if len(both) == 0:
        raise ValueError("no videos in common between the two feature files")
    a, b = a[both], b[both]
    diff = a - b
    return {"videos": int(len(both)), "median_a": float(a.median()), "median_b": float(b.median()),
            "median_diff_a_minus_b": float(diff.median()), "share_a_higher": float((diff > 0).mean()),
            "share_a_above_0dB": float((a > 0).mean()), "share_b_above_0dB": float((b > 0).mean()),
            "share_a_above_3dB": float((a > 3).mean()), "share_b_above_3dB": float((b > 3).mean())}


def pulse_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Window-level pulse strength per extraction method from snr_green / snr_chrom / snr_pos columns."""
    rows = []
    for name in ("green", "chrom", "pos"):
        x = df[f"snr_{name}"]
        rows.append(dict(method=name, windows=len(x), median_snr_db=x.median(),
                         share_above_0dB=(x > 0).mean(), share_above_3dB=(x > 3).mean()))
    return pd.DataFrame(rows).set_index("method").round(3)
