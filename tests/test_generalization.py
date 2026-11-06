import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from engine.training.generalization import run_generalization, summarize  # noqa: E402
from test_learning_curve import make_set  # noqa: E402


def external(n_groups, seed):
    X, m = make_set(n_groups, seed=seed)
    m = m.copy()
    m["uid"] = "ext/" + m["uid"]
    m["method"], m["split"] = "ext", "x"
    return X, m


def test_every_combination_is_run_and_rows_are_saved_incrementally():
    Xtr, mtr = make_set(30, seed=0); Xva, mva = make_set(8, seed=1); Xte, mte = make_set(10, seed=2)
    mva["split"], mte["split"] = "val", "test"
    ext = {"setA": external(12, 3), "setB": external(14, 4)}
    trained, saved = [], []

    def train_fn(X, m, Xv, mv, augment, seed):
        trained.append((m.group.nunique(), augment is not None, seed))
        return {"n": m.group.nunique(), "aug": augment is not None}, "cpu"

    def predict_fn(model, X, dev):
        label = (X[:, 0, 0, 0] > 127).astype(float)
        strength = 0.15 * np.log1p(model["n"]) + (0.3 if model["aug"] else 0.0)         # more data and degraded crops both help in this toy world
        noise = np.random.default_rng(model["n"] + int(model["aug"])).normal(0, 1, len(label))
        return 1 / (1 + np.exp(-(strength * (2 * label - 1) * 3 + noise)))

    variants = {"none": None, "degrade": lambda xb, rng: xb}
    R = run_generalization(Xtr, mtr, Xva, mva, Xte, mte, ext, variants, [0.5, 1.0], [0, 1], train_fn, predict_fn, n_boot=20,
                           log=lambda *a: None, on_row=lambda t: saved.append(len(t)))
    assert len(R) == 2 * 2 * 2 == len(trained) and saved == list(range(1, 9))
    assert {"setA_auc", "setB_auc", "setA_ci_low", "setB_caught_at_10pct", "ff_test_auc", "val_auc", "minutes"} <= set(R.columns)
    first_seed = [t for t in trained if t[2] == 0]
    assert sorted({t[0] for t in first_seed}) == [15, 30] and sum(t[1] for t in first_seed) == 2     # same subset for both variants, nested sizes
    S = summarize(R)
    assert list(S.columns[:4]) == ["variant", "fraction", "seeds", "train_videos"] and (S.seeds == 2).all() and len(S) == 4
    assert (S["setA_auc|min"] <= S["setA_auc|mean"]).all() and (S["setA_auc|mean"] <= S["setA_auc|max"]).all()
    best = S.set_index(["variant", "fraction"])["setA_auc|mean"]
    assert best[("none", 1.0)] > best[("none", 0.5)] - 0.05 and best[("degrade", 1.0)] > best[("none", 1.0)] - 0.05
