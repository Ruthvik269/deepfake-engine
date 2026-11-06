import json
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "tests")
from engine.bundle import Bundle
from engine.engine import Engine
from engine.recalibrate import apply_override, clear_override, rates, simulate, threshold_for_fpr
from test_engine_bundle import bundle_dir, make_cache, make_video  # noqa: F401  (fixtures)


def shifted_domain(n_people=16, per_person=14, seed=0):
    """A new domain where fakes score lower than the default threshold (0.55) expects, but still above real videos."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_people):
        for i in range(per_person):
            label = int(i % 2)
            score = float(np.clip(rng.normal(0.22 if label == 0 else 0.48, 0.09), 0.01, 0.99))
            rows.append(dict(path=f"/d/{p:02d}__v{i}.mp4", group=f"{p:02d}", label=label, score=score,
                             verdict="likely manipulated" if score >= 0.55 else "no manipulation detected"))
    return pd.DataFrame(rows)


def test_threshold_for_fpr_respects_the_target():
    real = np.linspace(0.0, 0.9, 10)
    t = threshold_for_fpr(real, 0.2)
    assert (real >= t).sum() <= 2 and (real >= t).sum() >= 1
    assert (real >= threshold_for_fpr(real, 0.0)).sum() == 0
    with pytest.raises(ValueError):
        threshold_for_fpr([], 0.1)


def test_rates():
    assert rates([0, 0, 1, 1], [True, False, True, True]) == (1.0, 0.5)


def test_small_labelled_sample_fixes_a_shifted_threshold():
    R, S = simulate(shifted_domain(), n_per_class=(10,), target_fpr=0.10, repeats=60)
    base = S[S.method == "default threshold"].iloc[0]
    tgt = S[S.method.str.startswith("target")].iloc[0]
    assert base.tpr_mean < 0.35                                     # default threshold misses most fakes in the new domain
    assert tgt.tpr_mean > base.tpr_mean + 0.25 and tgt.fpr_mean < 0.25
    assert set(S.columns) >= {"tpr_sd", "fpr_sd", "repeats"}


def test_simulation_needs_enough_people():
    with pytest.raises(ValueError):
        simulate(shifted_domain(n_people=3))


def test_override_is_applied_reported_and_clearable(bundle_dir, tmp_path):  # noqa: F811
    b = Bundle.load(bundle_dir)
    lvl = b.levels[0]
    default = b.threshold(lvl)
    assert b.threshold_source(lvl) == "default"
    apply_override(bundle_dir, lvl, 0.123, "unit test domain")
    apply_override(bundle_dir, b.levels[1], 0.123, "unit test domain")
    b2 = Bundle.load(bundle_dir)
    assert abs(b2.threshold(lvl) - 0.123) < 1e-9 and "unit test domain" in b2.threshold_source(lvl)
    v = tmp_path / "v.avi"; make_video(v)
    pts = np.array([[100.0, 70.0], [220.0, 190.0]])
    eng = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.5), landmark_fn=lambda f: pts, fallback=False)
    r = eng.analyze(str(v), with_pulse=False)
    assert r["threshold"] == 0.123 and r["threshold_source"].startswith("override")
    assert any("domain-specific threshold" in w for w in r["warnings"])
    assert clear_override(bundle_dir) and not clear_override(bundle_dir)
    assert abs(Bundle.load(bundle_dir).threshold(lvl) - default) < 1e-9
