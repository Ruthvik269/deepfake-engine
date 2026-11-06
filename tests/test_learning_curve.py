import numpy as np
import pandas as pd

from engine.training.learning_curve import nested_group_subsets, run_learning_curve


def make_set(n_groups, per=6, seed=0):
    rng = np.random.default_rng(seed)
    rows, X = [], []
    for g in range(n_groups):
        for i in range(per):
            label = int(i % 3 != 0)
            rows.append(dict(uid=f"m/{g}_{i}", label=label, group=f"g{g}", method="x", split="train"))
            X.append(np.full((4, 4, 3), label * 255, dtype=np.uint8))              # the stub reads the label back from the pixels
    return np.stack([x for x in X for _ in range(2)]), pd.DataFrame(rows).loc[np.repeat(np.arange(len(rows)), 2)].reset_index(drop=True)


def test_subsets_are_nested_and_sized():
    groups = [f"g{i}" for i in range(40)]
    s = nested_group_subsets(groups, [0.25, 0.5, 1.0], seed=1)
    assert len(s[0.25]) == 10 and len(s[0.5]) == 20 and len(s[1.0]) == 40
    assert s[0.25] <= s[0.5] <= s[1.0]
    assert nested_group_subsets(groups, [0.25], seed=1)[0.25] == s[0.25]               # reproducible
    assert len(nested_group_subsets(["a", "b"], [0.01])[0.01]) == 1                    # never empty


def test_learning_curve_orchestration_with_stub_training():
    Xtr, mtr = make_set(40, seed=0)
    Xva, mva = make_set(10, seed=1)
    Xte, mte = make_set(14, seed=2)
    mva["split"], mte["split"] = "val", "test"

    def train_fn(X, m, Xv, mv):
        return {"n": m.group.nunique()}, "cpu"                                         # the 'model' just remembers its training size

    def predict_fn(model, X, dev):
        label = (X[:, 0, 0, 0] > 127).astype(float)
        strength = 0.15 * np.log1p(model["n"])                                          # more training people -> better separation
        rng = np.random.default_rng(model["n"])
        return 1 / (1 + np.exp(-(strength * (2 * label - 1) * 3 + rng.normal(0, 1, len(label)))))

    T = run_learning_curve(Xtr, mtr, Xva, mva, Xte, mte, [0.25, 0.5, 1.0], train_fn, predict_fn, n_boot=40, log=lambda *a: None)
    assert list(T.fraction) == [0.25, 0.5, 1.0] and list(T.train_videos) == [60, 120, 240]
    assert (T.train_real + T.train_fake == T.train_videos).all() and (T.train_crops == 2 * T.train_videos).all()
    assert T.test_auc.iloc[-1] > T.test_auc.iloc[0] and "caught_at_10pct_false_alarms" in T.columns
