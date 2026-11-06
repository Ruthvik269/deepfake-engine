"""Check that the packaged engine reproduces the offline experiment on FaceForensics++ videos."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score


def summarize(rows: pd.DataFrame, offline: pd.DataFrame, expected_level: str) -> dict:
    """rows: one row per video with uid, label, status, verdict, raw, detected_level, flagged.
    offline: video-level probabilities from the experiment (uid, p) for the same model and level."""
    ok = rows[rows.status == "ok"].copy()
    ok["flagged"], ok["raw"] = ok.flagged.astype(bool), ok.raw.astype(float)        # abstained rows leave NaN gaps (object dtype)
    out = {"videos": len(rows), "abstained": int((rows.status != "ok").sum()),
           "level_detected_correctly": float((ok.detected_level == expected_level).mean()),
           "flagged_unfamiliar": float(ok.flagged.mean()), "auc_engine": float(roc_auc_score(ok.label, ok.raw))}
    pred = ok.verdict == "likely manipulated"
    out["true_positive_rate"] = float(pred[ok.label == 1].mean())
    out["false_positive_rate"] = float(pred[ok.label == 0].mean())
    m = ok.merge(offline[["uid", "p"]], on="uid")
    out["matched_with_offline"] = len(m)
    if len(m) > 2:
        out["auc_engine_same_videos"] = float(roc_auc_score(m.label, m.raw))
        out["auc_offline_same_videos"] = float(roc_auc_score(m.label, m.p))
        out["spearman_engine_vs_offline"] = float(m[["raw", "p"]].corr(method="spearman").iloc[0, 1])
        d = (m.raw - m.p).abs()
        out["median_abs_score_diff"], out["max_abs_score_diff"] = float(d.median()), float(d.max())
    return out
