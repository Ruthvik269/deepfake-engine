import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "tests")
from engine.data import scan_videos
from engine.features.rppg_windows import video_window_features
from engine.training.feature_analysis import feature_report, group_bootstrap_auc, pulse_quality
from test_faceforensics_and_baseline import build_tree, synth_traces


def synth_df(tmp_path):
    build_tree(tmp_path, (12, 5, 5))
    idx = scan_videos(tmp_path, "c23")
    rows = []
    for i, r in enumerate(idx.itertuples()):
        tr, v = synth_traces(r.label == 0, i)
        for f in video_window_features(tr, v, 25.0, 10, 5):
            rows.append({"path": r.path, "video_id": r.video_id, "method": r.method, "label": r.label,
                         "split": r.split, "group": r.group, "compression": r.compression, **f})
    return pd.DataFrame(rows)


def test_report_finds_coherence_and_ci(tmp_path):
    rep = feature_report(synth_df(tmp_path), n_boot=60).set_index("feature")
    assert rep.loc["coh_mean", "auc"] < 0.2            # fakes have LOWER coherence
    assert rep.loc["coh_mean", "excludes_0_5"]
    assert rep.loc["coh_mean", "ci_low"] <= rep.loc["coh_mean", "auc"] <= rep.loc["coh_mean", "ci_high"]


def test_pulse_quality_real_has_strong_pulse(tmp_path):
    q = pulse_quality(synth_df(tmp_path))
    assert q.loc["real", "share_snr_above_3dB"] > 0.8
    assert q.loc["real", "share_hr_50_120"] > 0.9


def test_bootstrap_on_random_feature_includes_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200); x = rng.normal(size=200); g = np.arange(200) // 4
    auc, lo, hi = group_bootstrap_auc(y, x, g, n_boot=200)
    assert lo < 0.5 < hi


def test_evaluate_baseline_accepts_column_subset(tmp_path):
    from engine.training.rppg_baseline import evaluate_baseline
    res = evaluate_baseline(synth_df(tmp_path), columns=["coh_mean"])
    assert res["n_features"] == 1
    assert res["models"]["logreg"]["test"]["video_auc"] > 0.8


def test_paired_snr_comparison():
    import pandas as pd
    from engine.training.feature_analysis import paired_snr_comparison
    base = pd.DataFrame({"video_id": ["001", "002", "003", "004"] * 2, "method": "original", "label": 0,
                         "snr_pos": [-2.0, -3.0, -1.0, -2.5] * 2, "group": "g"})
    better = base.assign(snr_pos=base.snr_pos + 5.0)
    r = paired_snr_comparison(better, base)
    assert r["videos"] == 4 and abs(r["median_diff_a_minus_b"] - 5.0) < 1e-9 and r["share_a_higher"] == 1.0
    assert r["share_b_above_0dB"] == 0.0 and r["share_a_above_0dB"] == 1.0


def test_pulse_quality_summary():
    import pandas as pd
    from engine.training.feature_analysis import pulse_quality_summary
    d = pd.DataFrame({"snr_green": [-1.0, 4.0], "snr_chrom": [5.0, 6.0], "snr_pos": [-3.0, 3.5]})
    t = pulse_quality_summary(d)
    assert t.loc["chrom", "share_above_3dB"] == 1.0 and t.loc["pos", "share_above_0dB"] == 0.5
