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


def test_memmap_loading_matches_memory_and_is_reused_until_crops_change(tmp_path):
    import os
    import time
    build_tree(tmp_path / "ff", (6, 3, 3))
    fake_cache(tmp_path / "ff", tmp_path / "cache")
    args = (tmp_path / "ff", "c23", str(tmp_path / "cache"), ["train"])
    X, m = load_split_crops(*args)
    Xm, mm = load_split_crops(*args, memmap_dir=tmp_path / "mm")
    assert isinstance(Xm, np.memmap) and np.array_equal(np.asarray(Xm), X)
    assert list(mm.uid) == list(m.uid) and list(mm.label) == list(m.label) and list(mm.method) == list(m.method)
    f = next((tmp_path / "mm").glob("crops_*.npy"))
    stamp = f.stat().st_mtime_ns
    time.sleep(0.05)
    load_split_crops(*args, memmap_dir=tmp_path / "mm")
    assert f.stat().st_mtime_ns == stamp                                      # unchanged crops: the file is reused, not rewritten
    npz = sorted((tmp_path / "cache" / "crops" / "c23").glob("*.npz"))[0]
    np.savez_compressed(npz, crops=np.zeros((5, 32, 32, 3), np.uint8), quals=np.array([], dtype=object), info=np.array({}, dtype=object))
    os.utime(npz, ns=(stamp + 10 ** 9, stamp + 10 ** 9))
    X2, _ = load_split_crops(*args)
    Xm2, _ = load_split_crops(*args, memmap_dir=tmp_path / "mm")                 # Xm (the old version) is still mapped here, as on Windows
    assert np.array_equal(np.asarray(Xm2), X2) and not np.array_equal(X2, X)     # a changed crop file triggers a rebuild
    assert np.array_equal(np.asarray(Xm), X)                                      # and the array still in use is not overwritten
    assert not list((tmp_path / "mm").glob("*.partial"))                          # no half-written files left behind
    idx = np.array([7, 0, 3])
    assert np.array_equal(Xm2[idx], X2[idx])                                     # batch reads work like an in-memory array


def test_min_found_applies_to_both_loaders(tmp_path):
    build_tree(tmp_path / "ff", (6, 3, 3))
    fake_cache(tmp_path / "ff", tmp_path / "cache", k=3)
    import pytest
    with pytest.raises(ValueError, match="no cached crops"):
        load_split_crops(tmp_path / "ff", "c23", str(tmp_path / "cache"), ["val"])                              # every video has only 3 crops
    with pytest.raises(ValueError, match="no cached crops"):
        load_split_crops(tmp_path / "ff", "c23", str(tmp_path / "cache"), ["val"], memmap_dir=tmp_path / "mm")
    X, _ = load_split_crops(tmp_path / "ff", "c23", str(tmp_path / "cache"), ["val"], min_found=3, memmap_dir=tmp_path / "mm")
    assert len(X) > 0


def test_memmap_writes_only_fresh_temporary_files(tmp_path, monkeypatch):
    """Windows cannot reopen a memory-mapped file for writing, so the loader must only ever create new '.partial' files."""
    import os
    from pathlib import Path
    build_tree(tmp_path / "ff", (6, 3, 3))
    fake_cache(tmp_path / "ff", tmp_path / "cache")
    real_open = np.lib.format.open_memmap
    opened = []

    def spy(filename, mode="r+", *a, **k):
        if "w" in mode:
            assert str(filename).endswith(".partial") and not Path(filename).exists(), f"wrote to an existing or final file: {filename}"
            opened.append(str(filename))
        return real_open(filename, mode, *a, **k)
    monkeypatch.setattr(np.lib.format, "open_memmap", spy)
    args = (tmp_path / "ff", "c23", str(tmp_path / "cache"), ["train"])
    keep = [load_split_crops(*args, memmap_dir=tmp_path / "mm")]
    npz = sorted((tmp_path / "cache" / "crops" / "c23").glob("*.npz"))[0]
    st = npz.stat().st_mtime_ns
    os.utime(npz, ns=(st + 10 ** 9, st + 10 ** 9))                               # pretend the crops changed
    keep.append(load_split_crops(*args, memmap_dir=tmp_path / "mm"))
    keep.append(load_split_crops(*args, memmap_dir=tmp_path / "mm"))           # unchanged since: reused, nothing written
    assert len(opened) == 2 and opened[0] != opened[1]


def test_crop_file_reports_progress_and_reuse(tmp_path):
    build_tree(tmp_path / "ff", (6, 3, 3))
    fake_cache(tmp_path / "ff", tmp_path / "cache")
    msgs = []
    args = (tmp_path / "ff", "c23", str(tmp_path / "cache"), ["train"])
    load_split_crops(*args, memmap_dir=tmp_path / "mm", log=msgs.append)
    assert any(m.startswith("writing the c23 train crops") for m in msgs) and any(m.startswith("crop file ready") for m in msgs)
    assert any("counting:" in m for m in msgs) and any("writing:" in m for m in msgs)
    msgs.clear()
    load_split_crops(*args, memmap_dir=tmp_path / "mm", log=msgs.append)
    assert len(msgs) == 1 and msgs[0].startswith("reusing the crop file")
