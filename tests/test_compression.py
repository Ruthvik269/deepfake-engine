import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "tests")
from engine.training.compression import cross_level_table, level_detection_auc


def two_levels(n=400, seed=0):
    rng = np.random.default_rng(seed)
    base = pd.DataFrame({"uid": [f"m/{i}" for i in range(n)], "label": (np.arange(n) % 4 != 0).astype(int),
                         "group": np.arange(n) // 4,
                         "split": np.where(np.arange(n) // 4 < 60, "train", np.where(np.arange(n) // 4 < 80, "val", "test"))})
    x = rng.normal(size=(n, 3))
    out = {}
    for name, strength, bitrate in (("c23", 1.5, 580.0), ("c40", 0.3, 120.0)):
        d = base.copy()
        d["freq_a"] = x[:, 0] + strength * d.label + rng.normal(0, 0.3, n)
        d["freq_b"] = x[:, 1]
        d["q_bitrate_kbps"] = bitrate + rng.normal(0, 20, n)
        d["q_sharpness"] = rng.normal(100, 10, n)
        out[name] = d
    return out


def test_cue_degrades_and_quality_detects_level():
    lv = two_levels()
    t = cross_level_table(lv, ["freq_a", "freq_b"], n_boot=60).set_index(["trained_on", "evaluated_on"])
    assert t.loc[("c23", "c23"), "auc"] > t.loc[("c23", "c40"), "auc"] + 0.2
    assert set(t.columns) >= {"real", "fake", "auc", "ci_low", "ci_high"}
    assert level_detection_auc(lv, ["q_bitrate_kbps", "q_sharpness"]) > 0.95


def test_only_common_videos_are_used():
    lv = two_levels()
    lv["c40"] = lv["c40"].iloc[:300]
    t = cross_level_table(lv, ["freq_a"], n_boot=30)
    assert (t.real + t.fake).max() <= 300
