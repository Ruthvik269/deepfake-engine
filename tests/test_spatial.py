import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "tests")
from engine.training.rppg_baseline import evaluate_baseline, make_models_highdim
from engine.training.spatial_eval import cross_level_crop_table, sp_columns, video_scores
from engine.branches.spatial import sp_names
from test_faceforensics_and_baseline import build_tree
from engine.data import scan_videos


def synth_embeddings(tmp_path, signal=1.0, dim=40, crops=4, seed=0):
    build_tree(tmp_path, (14, 6, 6))
    idx = scan_videos(tmp_path, "c23")
    rng = np.random.default_rng(seed)
    rows = []
    names = sp_names(dim)
    for r in idx.itertuples():
        for k in range(crops):
            e = rng.normal(size=dim)
            e[:5] += signal * r.label                                # 5 informative dimensions
            rows.append({"uid": r.uid, "video_id": r.video_id, "method": r.method, "label": r.label, "split": r.split,
                         "group": r.group, "compression": r.compression, "crop": k, **dict(zip(names, e))})
    return pd.DataFrame(rows)


def test_crop_level_training_video_level_scores(tmp_path):
    df = synth_embeddings(tmp_path, signal=1.2)
    res = evaluate_baseline(df, sp_columns(df), model_factory=make_models_highdim)
    assert set(res["models"]) == {"logreg_C0.001", "logreg_C0.01"}
    n_videos = df[df.split == "test"].uid.nunique()
    for r in res["models"].values():
        assert r["test"]["n_videos"] == n_videos and r["test"]["video_auc"] > 0.8


def test_cross_level_crop_table(tmp_path):
    a = synth_embeddings(tmp_path / "a", signal=1.5)
    b = synth_embeddings(tmp_path / "b", signal=0.0, seed=1).assign(compression="c40")
    t = cross_level_crop_table({"c23": a, "c40": b}, 0.01, n_boot=40).set_index(["trained_on", "evaluated_on"])
    assert t.loc[("c23", "c23"), "auc"] > t.loc[("c23", "c40"), "auc"] + 0.15


def test_video_scores_average_crops():
    d = pd.DataFrame({"uid": ["a", "a", "b"], "label": [1, 1, 0], "group": ["g", "g", "h"], "method": "x"})
    v = video_scores(d, np.array([0.2, 0.6, 0.1])).set_index("uid")
    assert abs(v.loc["a", "p"] - 0.4) < 1e-9 and len(v) == 2


def test_torch_backbone_shapes_and_determinism():
    pytest.importorskip("torch"); pytest.importorskip("torchvision")
    from engine.branches.spatial import embed_crops, load_backbone
    model, dev, dim = load_backbone("resnet18", device="cpu", pretrained=False)
    crops = np.random.default_rng(0).integers(0, 255, (5, 224, 224, 3), dtype=np.uint8)
    e1, e2 = embed_crops(crops, model, dev, batch=2), embed_crops(crops, model, dev, batch=3)
    assert e1.shape == (5, dim) and np.allclose(e1, e2, atol=1e-4)
