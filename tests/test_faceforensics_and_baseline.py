import json

import numpy as np
import pandas as pd
import pytest

from engine.data import load_splits, scan_videos
from engine.features.rppg_windows import video_window_features
from engine.training.rppg_baseline import evaluate_baseline

FS = 25.0


def build_tree(root, n_pairs_per_split=(8, 3, 3)):
    """Fake FF++ folder: empty video files + split json files."""
    ids = iter(f"{i:03d}" for i in range(1000))
    splits = {}
    for name, n in zip(("train", "val", "test"), n_pairs_per_split):
        splits[name] = [[next(ids), next(ids)] for _ in range(n)]
        (root / "splits").mkdir(parents=True, exist_ok=True)
        (root / "splits" / f"{name}.json").write_text(json.dumps(splits[name]))
    for pairs in splits.values():
        for a, b in pairs:
            for vid in (a, b):
                d = root / "original_sequences" / "youtube" / "c23" / "videos"
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{vid}.mp4").touch()
            for method in ("Deepfakes", "FaceSwap"):
                d = root / "manipulated_sequences" / method / "c23" / "videos"
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{a}_{b}.mp4").touch()
                (d / f"{b}_{a}.mp4").touch()
    return splits


def test_scan_labels_and_groups(tmp_path):
    splits = build_tree(tmp_path)
    df = scan_videos(tmp_path, "c23")
    assert set(df.method) == {"original", "Deepfakes", "FaceSwap"}
    assert df.uid.is_unique                      # video_id repeats across methods, uid must not
    assert not df.video_id.is_unique
    assert set(df[df.method == "original"].label) == {0}
    assert set(df[df.method != "original"].label) == {1}
    # no group may appear in more than one split (person-grouped, no leakage)
    assert (df.groupby("group").split.nunique() == 1).all()
    a, b = splits["val"][0]
    fake = df[df.video_id == f"{a}_{b}"]
    assert (fake.split == "val").all()
    assert set(df[df.video_id.isin([a, b, f"{a}_{b}", f"{b}_{a}"])].group) == {"_".join(sorted((a, b)))}


def test_other_compression_is_ignored(tmp_path):
    build_tree(tmp_path)
    assert scan_videos(tmp_path, "c40").empty


def test_id_in_two_splits_raises(tmp_path):
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "train.json").write_text(json.dumps([["001", "002"]]))
    (tmp_path / "splits" / "val.json").write_text(json.dumps([["002", "003"]]))
    (tmp_path / "splits" / "test.json").write_text(json.dumps([["004", "005"]]))
    with pytest.raises(ValueError):
        load_splits(tmp_path / "splits")


def test_missing_split_file_message(tmp_path):
    (tmp_path / "splits").mkdir()
    with pytest.raises(FileNotFoundError):
        load_splits(tmp_path / "splits")


def synth_traces(real: bool, seed: int, secs=30.0):
    rng = np.random.default_rng(seed)
    n = int(FS * secs)
    t = np.arange(n) / FS
    hr = rng.uniform(60, 100)
    shared = np.sin(2 * np.pi * hr / 60 * t)
    base = np.array([150.0, 120.0, 100.0])
    amp = np.array([0.2, 1.0, 0.4])
    rois = []
    for _ in range(3):
        p = shared if real else np.sin(2 * np.pi * rng.uniform(0.8, 2.5) * t + rng.uniform(0, 6))
        rois.append(base + amp * p[:, None] * 0.8 + rng.normal(0, 0.5, (n, 3)))
    return np.stack(rois, axis=1), np.ones(n, bool)


def test_window_features_shape_and_validity():
    tr, v = synth_traces(True, 0)
    rows = video_window_features(tr, v, FS, win_s=10, hop_s=5)
    assert len(rows) == 5 and "coh_mean" in rows[0] and "hr_pos" in rows[0]
    v2 = v.copy(); v2[:200] = False          # first windows lose their face -> dropped
    assert len(video_window_features(tr, v2, FS, 10, 5)) < len(rows)


def test_baseline_end_to_end_on_synthetic_features(tmp_path):
    splits = build_tree(tmp_path, (12, 5, 5))
    idx = scan_videos(tmp_path, "c23")
    rows = []
    for i, r in enumerate(idx.itertuples()):
        tr, v = synth_traces(r.label == 0, seed=i)
        for f in video_window_features(tr, v, FS, 10, 5):
            rows.append({"path": r.path, "video_id": r.video_id, "method": r.method, "label": r.label,
                         "split": r.split, "group": r.group, "compression": r.compression, **f})
    df = pd.DataFrame(rows)
    res = evaluate_baseline(df)
    n_test = (df[df.split == "test"].method + "/" + df[df.split == "test"].video_id).nunique()
    assert res["models"]["logreg"]["test"]["n_videos"] == n_test      # no merging across methods
    assert set(res["models"]["logreg"]["test_auc_by_method"]) == {"Deepfakes", "FaceSwap"}
    for name, r in res["models"].items():
        assert r["test"]["video_auc"] > 0.9, name
        assert r["cv_auc_train_grouped"] > 0.9, name
