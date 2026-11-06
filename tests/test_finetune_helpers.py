import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "tests")
from engine.data import scan_videos
from engine.training.finetune import auc_by_method, compare_levels, load_split_crops, video_auc, video_table
from test_faceforensics_and_baseline import build_tree


def fake_cache(root, cache, compression="c23", k=5):
    idx = scan_videos(root, compression)
    d = cache / "crops" / compression
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for r in idx.itertuples():
        np.savez_compressed(d / f"{r.method}__{r.video_id}.npz", crops=rng.integers(0, 255, (k, 32, 32, 3), dtype=np.uint8),
                            quals=np.array([], dtype=object), info=np.array({}, dtype=object))
    return idx


def test_load_split_crops_shapes_and_meta(tmp_path):
    build_tree(tmp_path / "ff", (6, 3, 3))
    idx = fake_cache(tmp_path / "ff", tmp_path / "cache")
    X, m = load_split_crops(tmp_path / "ff", "c23", str(tmp_path / "cache"), ["val"])
    n_val = (idx.split == "val").sum()
    assert X.shape == (n_val * 5, 32, 32, 3) and len(m) == len(X) and set(m.split) == {"val"}
    Xs, ms = load_split_crops(tmp_path / "ff", "c23", str(tmp_path / "cache"), ["train"], max_videos=2)
    assert ms.uid.nunique() <= 4 and set(ms.label) == {0, 1}


def test_video_aggregation_and_auc():
    meta = pd.DataFrame({"uid": ["a", "a", "b", "b", "c", "c", "d", "d"], "label": [0, 0, 1, 1, 1, 1, 1, 1],
                         "group": list("wwxxyyzz"), "method": ["original", "original", "Deepfakes", "Deepfakes", "FaceSwap", "FaceSwap", "Deepfakes", "Deepfakes"],
                         "split": "test"})
    v = video_table(meta, np.array([0.1, 0.3, 0.8, 0.9, 0.7, 0.9, 0.05, 0.15]))
    assert len(v) == 4 and abs(v.set_index("uid").loc["a", "p"] - 0.2) < 1e-9
    assert abs(video_auc(v) - (2 / 3)) < 1e-9                       # 'd' (0.10) scores below real 'a' (0.20)
    assert set(auc_by_method(v)) == {"Deepfakes", "FaceSwap"}


def test_compare_levels_restricts_to_common_videos():
    rng = np.random.default_rng(0)
    n = 160
    base = pd.DataFrame({"uid": [f"u{i}" for i in range(n)], "label": (np.arange(n) % 4 != 0).astype(int),
                         "group": np.arange(n) // 4, "method": "x", "split": "val"})
    a = base.assign(p=base.label * 0.5 + rng.normal(0, 0.2, n))
    b = base.iloc[:120].assign(p=base.label.iloc[:120] * 0.1 + rng.normal(0, 0.2, 120))
    r = compare_levels(a, b, n_boot=40)
    assert r["videos"] == 120 and r["auc_a"] > r["auc_b"] + 0.15
