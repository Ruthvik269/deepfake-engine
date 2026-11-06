import numpy as np
import pandas as pd

from engine.training.stratified import oof_predictions, stratified_auc


def synth(n=480, seed=0):
    rng = np.random.default_rng(seed)
    group = np.arange(n) // 4
    label = (np.arange(n) % 4 != 0).astype(int)                      # about 25% real
    quality = rng.uniform(0, 1, n)
    signal = label * (0.2 + 2.0 * quality)                            # the cue only works on good video
    df = pd.DataFrame({"label": label, "group": group, "q_x": quality,
                       "f1": rng.normal(size=n) + signal, "f2": rng.normal(size=n)})
    return df


def test_cue_reliability_depends_on_quality():
    df = synth()
    p = oof_predictions(df, ["f1", "f2"])
    assert not np.isnan(p).any()
    out = stratified_auc(df, p, "q_x", 3, n_boot=60)
    assert len(out) == 3 and out.auc.iloc[2] > out.auc.iloc[0] + 0.15
    assert (out.real > 5).all()


def test_groups_never_split_across_folds():
    df = synth(200)
    p = oof_predictions(df, ["f1"], n_splits=5)
    assert len(p) == 200 and not np.isnan(p).any()
