import numpy as np
import pandas as pd

from engine.operating import bootstrap_tpr_at_fpr, load_external_set, load_ff_set, operating_table, tpr_at_fpr


def test_tpr_at_fpr_on_known_scores():
    labels = np.array([0] * 10 + [1] * 10)
    scores = np.r_[np.linspace(0.0, 0.45, 10), np.linspace(0.3, 0.95, 10)]
    r = tpr_at_fpr(labels, scores, (0.0, 0.1, 0.5, 1.0))
    assert r[0.0] <= r[0.1] <= r[0.5] <= r[1.0] == 1.0
    assert r[0.0] >= 0.5                                    # the top fakes outscore every real video
    perfect = tpr_at_fpr(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), (0.0,))
    assert perfect[0.0] == 1.0


def synth(n_people=20, per=20, shift=1.2, seed=0):
    rng = np.random.default_rng(seed)
    rows = [dict(label=i % 2, score=rng.normal(shift * (i % 2), 1.0), group=f"p{p}") for p in range(n_people) for i in range(per)]
    return pd.DataFrame(rows)


def test_bootstrap_interval_contains_the_estimate_and_table_shape():
    d = synth()
    pt = tpr_at_fpr(d.label, d.score)
    ci = bootstrap_tpr_at_fpr(d.label, d.score, d.group, n_boot=150)
    for f, (lo, hi) in ci.items():
        assert lo <= pt[f] + 0.05 and hi >= pt[f] - 0.05 and lo < hi
    T = operating_table({"a": d, "b": synth(shift=2.5, seed=1)}, n_boot=60)
    assert list(T.set) == ["a", "b"] and T.loc[1, "auc"] > T.loc[0, "auc"] and "caught_at_10pct_false_alarms" in T.columns


def test_single_class_sets_are_skipped():
    d = synth()
    only_real = d[d.label == 0]
    T = operating_table({"ok": d, "bad": only_real}, n_boot=20)
    assert list(T.set) == ["ok"]


def test_loaders_handle_the_real_result_file_layouts(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    label = np.arange(n) % 2
    # layout written by scripts/evaluate_external.py: it has BOTH a calibrated `score` and the `raw` model score
    ext = pd.DataFrame({"path": [f"/d/{i // 6:02d}__v{i}.mp4" for i in range(n)], "label": label, "status": "ok",
                        "verdict": "x", "score": label * 0.5 + rng.random(n) * 0.5, "raw": rng.random(n),
                        "detected_level": "c23", "flagged": False, "face_found": 10, "via_fallback": 0})
    ext.loc[0, "status"] = "abstained"
    ext.to_csv(tmp_path / "ext.csv", index=False)
    E = load_external_set(tmp_path / "ext.csv")
    assert list(E.columns) == ["label", "score", "group"] and len(E) == n - 1
    assert operating_table({"ext": E}, n_boot=20).loc[0, "auc"] > 0.7                 # it ranks by the calibrated score
    # layout written by scripts/finetune_spatial.py
    ff = pd.DataFrame({"uid": [f"m/{i}" for i in range(n)], "label": label, "group": np.arange(n) // 6, "method": "x",
                       "split": np.where(np.arange(n) % 3 == 0, "test", "val"), "p": rng.random(n), "trained_on": "c23", "evaluated_on": "c23"})
    ff.to_csv(tmp_path / "ff.csv", index=False)
    F = load_ff_set(tmp_path / "ff.csv", "c23", ["val", "test"])
    assert list(F.columns) == ["label", "score", "group"] and len(F) == n and len(load_ff_set(tmp_path / "ff.csv", "c23", ["test"])) == n // 3


def test_external_set_uses_calibrated_score_so_mixed_level_runs_are_not_understated(tmp_path):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    n = 80
    label = np.arange(n) % 2
    level = np.where(np.arange(n) < 40, "c23", "c40")
    noise = rng.random(n) * 0.2
    raw = label * 0.3 + noise + np.where(level == "c23", 0.5, 0.0)          # the two models have different raw scales
    calibrated = label * 0.6 + noise + 0.1                                    # calibration puts both on one scale
    pd.DataFrame({"path": [f"/d/{i // 4:02d}__v{i}.mp4" for i in range(n)], "label": label, "status": "ok", "score": calibrated, "raw": raw,
                  "detected_level": level}).to_csv(tmp_path / "mixed.csv", index=False)
    E = load_external_set(tmp_path / "mixed.csv")
    assert roc_auc_score(label, raw) < 0.8 < roc_auc_score(E.label, E.score)
