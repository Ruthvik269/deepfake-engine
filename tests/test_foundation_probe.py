import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from engine.training.foundation_probe import cached_embeddings, embed_all, fit_probe, run_probe  # noqa: E402
from test_learning_curve import make_set  # noqa: E402


def stub_embed(xb):
    """Stands in for a backbone: deterministic per image, the label is readable from one pixel, plus extra dimensions."""
    s = xb.reshape(len(xb), -1).astype(np.float64).sum(1)
    cols = [xb[:, 0, 0, 0] / 255.0, xb.mean((1, 2, 3)) / 255.0] + [np.sin(s * k) for k in (0.37, 1.1, 2.3, 3.9)]
    return np.stack(cols, axis=1).astype(np.float32)


def sets():
    data = {"ff_train": make_set(30, seed=0), "ff_val": make_set(8, seed=1), "ff_test": make_set(8, seed=2)}
    for name, seed in (("extA", 3), ("extB", 4)):
        X, m = make_set(10, seed=seed)
        m = m.copy()
        m["uid"] = f"{name}/" + m["uid"]
        m["split"] = name
        data[name] = (X, m)
    return data


def test_embeddings_are_cached_and_recomputed_only_when_the_size_changes(tmp_path):
    X, _ = make_set(5, seed=0)
    calls = []

    def counting(xb):
        calls.append(len(xb))
        return stub_embed(xb)
    a = cached_embeddings(tmp_path, "bb", "k", X, counting, batch=7)
    n = len(calls)
    b = cached_embeddings(tmp_path, "bb", "k", X, counting, batch=7)
    assert np.array_equal(a, b) and len(calls) == n and a.shape == (len(X), 6)         # second call reads the file
    cached_embeddings(tmp_path, "bb", "k", X[:10], counting, batch=7)
    assert len(calls) > n                                                              # a different number of crops is recomputed
    assert np.array_equal(embed_all(stub_embed, X, batch=3), embed_all(stub_embed, X, batch=64))


def test_fit_probe_picks_c_on_validation_only():
    (Xtr, mtr), (Xva, mva) = make_set(30, seed=0), make_set(8, seed=1)
    model, C, table = fit_probe(stub_embed(Xtr), mtr.label.values, stub_embed(Xva), mva, Cs=(0.01, 1.0))
    assert C in (0.01, 1.0) and list(table.C) == [0.01, 1.0] and table.val_auc.max() > 0.9
    assert model.predict_proba(stub_embed(Xva)).shape == (len(Xva), 2)


def test_run_probe_scores_every_set_skips_unloadable_backbones_and_never_fits_on_external(tmp_path):
    logged = []

    def factory(name):
        if name == "missing":
            raise ImportError("No module named 'open_clip'")
        return stub_embed
    R = run_probe(["stub", "missing"], factory, sets(), n_boot=20, cache_dir=tmp_path, log=logged.append)
    assert list(R.backbone) == ["stub"] and any("skipped missing" in m and "open_clip" in m for m in logged)
    for name in ("ff_val", "ff_test", "extA", "extB"):
        assert R.loc[0, f"{name}_auc"] > 0.9 and f"{name}_caught_at_10pct" in R.columns and R.loc[0, f"{name}_ci_low"] <= R.loc[0, f"{name}_auc"]
    assert "ff_train_auc" not in R.columns and R.loc[0, "dim"] == 6
    assert (tmp_path / "stub" / "extA.npy").exists()
