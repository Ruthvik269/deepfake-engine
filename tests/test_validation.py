import numpy as np
import pandas as pd

from engine.validation import summarize


def test_summarize_reproduction():
    rng = np.random.default_rng(0)
    n = 80
    label = (np.arange(n) % 4 != 0).astype(int)
    p = np.clip(0.3 + 0.4 * label + rng.normal(0, 0.15, n), 0.01, 0.99)
    recs = [dict(uid=f"u{i}", label=int(label[i]), method="x", status="ok",
                 verdict="likely manipulated" if p[i] > 0.5 else "no manipulation detected",
                 raw=float(p[i] + rng.normal(0, 0.005)), detected_level="c23", flagged=False) for i in range(n)]
    recs[0] = dict(uid="u0", label=int(label[0]), status="abstained")                  # same shape as the script produces
    rows = pd.DataFrame(recs)
    off = pd.DataFrame({"uid": rows.uid, "p": p})
    s = summarize(rows, off, "c23")
    assert s["abstained"] == 1 and s["matched_with_offline"] == n - 1 and s["spearman_engine_vs_offline"] > 0.99
    assert s["median_abs_score_diff"] < 0.01 and s["level_detected_correctly"] == 1.0 and s["auc_engine"] > 0.8
    assert abs(s["auc_engine_same_videos"] - s["auc_offline_same_videos"]) < 0.02
