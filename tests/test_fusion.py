import numpy as np
import pandas as pd

from engine.training.fusion import build_fusion_table, fusion_table, freq_video_scores, logit


def synth(n=300, seed=0):
    rng = np.random.default_rng(seed)
    uid = [f"m/{i}" for i in range(n)]
    label = (np.arange(n) % 4 != 0).astype(int)
    group = np.arange(n) // 4
    split = np.where(group < 40, "train", np.where(group < 55, "val", "test"))
    base = pd.DataFrame({"uid": uid, "label": label, "group": group, "split": split})
    cnn_rows, freq = [], {}
    for level, cnn_strength, f_strength in (("c23", 2.5, 0.6), ("c40", 0.2, 1.0)):
        s = (label - 0.5) * 2
        p = 1 / (1 + np.exp(-(cnn_strength * s + rng.normal(0, 1.2, n))))
        c = base.assign(p=p, trained_on="c23+c40", evaluated_on=level)
        cnn_rows.append(c[c.split != "train"])
        freq[level] = base.assign(freq_a=f_strength * s + rng.normal(0, 1.0, n), freq_b=rng.normal(size=n))
    return pd.concat(cnn_rows), freq


def test_quality_aware_weights_help_where_cnn_is_unreliable():
    P, freq = synth()
    T = build_fusion_table(P, freq, ["freq_a", "freq_b"], "mixed")
    t = fusion_table(T, ("c23", "c40"), n_boot=40).set_index("strategy")
    assert t.loc["fused, quality-aware weights", "auc_at_c40"] > t.loc["CNN only", "auc_at_c40"] + 0.1
    assert t.loc["fused, quality-aware weights", "pooled_auc"] >= t.loc["fused, weights shared across levels", "pooled_auc"] - 0.02
    assert abs(t.loc["CNN only", "auc_at_c23"] - 1.0) > 0 and len(t) == 4


def test_helpers():
    assert abs(logit(0.5)) < 1e-9 and np.isfinite(logit(0.0)) and np.isfinite(logit(1.0))
    _, freq = synth(200)
    s = freq_video_scores(freq["c23"], ["freq_a", "freq_b"])
    assert set(s.columns) == {"uid", "p_freq"} and len(s) == (freq["c23"].split != "train").sum()
