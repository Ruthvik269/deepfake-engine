import sys

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, "tests")
from engine.branches.frequency import FREQ_NAMES
from engine.branches.quality import QUALITY_NAMES
from engine.bundle import Bundle
from engine.bundle_builder import build_bundle, youden_threshold
from engine.engine import Engine, format_report, to_jsonable


def make_cache(cache, seed=0):
    rng = np.random.default_rng(seed)
    (cache / "models").mkdir(parents=True)
    for lv, bitrate, strength in (("c23", 580.0, 2.0), ("c40", 120.0, 1.0)):
        n = 240
        group = np.arange(n) // 4
        label = (np.arange(n) % 4 != 0).astype(int)
        split = np.where(group < 36, "train", np.where(group < 48, "val", "test"))
        df = pd.DataFrame({"uid": [f"m/{i}" for i in range(n)], "label": label, "group": group, "split": split})
        for c in QUALITY_NAMES:
            df[c] = rng.normal(100, 10, n)
        df["q_bitrate_kbps"] = bitrate + rng.normal(0, 20, n)
        for c in FREQ_NAMES:
            df[c] = rng.normal(size=n)
        df.to_csv(cache / f"frame_features_{lv}.csv", index=False)
        p = 1 / (1 + np.exp(-(strength * (label - 0.5) * 2 + rng.normal(0, 1, n))))
        pr = df[["uid", "label", "group", "split"]].assign(p=p, trained_on=lv, evaluated_on=lv, method="x")
        pr.to_csv(cache / f"finetune_preds_{lv}.csv", index=False)
        (cache / "models" / f"resnet18_{lv}.pt").write_bytes(b"dummy")


def make_video(path, frames=60):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 240))
    rng = np.random.default_rng(0)
    for _ in range(frames):
        w.write(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    w.release()


@pytest.fixture()
def bundle_dir(tmp_path):
    make_cache(tmp_path / "cache")
    build_bundle(tmp_path / "cache", tmp_path / "bundle")
    return tmp_path / "bundle"


def test_build_and_load_bundle(bundle_dir):
    b = Bundle.load(bundle_dir)
    assert b.levels == ["c23", "c40"] and (bundle_dir / "cnn_c23.pt").exists() and (bundle_dir / "metadata.json").exists()
    q23 = {c: 100.0 for c in b.d["quality_cols"]} | {"q_bitrate_kbps": 580.0}
    q40 = q23 | {"q_bitrate_kbps": 120.0}
    assert b.detect_level(q23)[0] == "c23" and b.detect_level(q40)[0] == "c40"
    assert b.out_of_range(q23) == [] and b.out_of_range(q40) == []
    assert any("sharpness" in m for m in b.out_of_range(q23 | {"q_sharpness": 5000.0}))
    assert any("bitrate" in m for m in b.out_of_range(q23 | {"q_bitrate_kbps": 11000.0}))        # a 10x bitrate is unfamiliar
    assert any("height" in m for m in b.out_of_range(q23 | {"q_height": 400.0}))
    assert any("could not be measured" in m for m in b.out_of_range(q23 | {"q_fps": float("nan")}))
    assert 0 <= b.meta["familiarity"]["flagged_share_heldout"] < 0.1
    assert 0 < b.calibrate("c23", 0.9) < 1 and b.calibrate("c23", 0.9) > b.calibrate("c23", 0.1)
    assert b.meta["reference"]["c23"]["auc_test"] > b.meta["reference"]["c40"]["auc_test"]


def test_youden_threshold():
    y = np.array([0, 0, 0, 1, 1, 1]); p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    assert 0.3 < youden_threshold(y, p) <= 0.6


def test_engine_verdict_and_abstain(bundle_dir, tmp_path):
    v = tmp_path / "v.avi"; make_video(v)
    pts = np.array([[100, 70], [220, 190]], float)
    hi = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.95), landmark_fn=lambda f: pts, pulse_fn=lambda p: {"usable": False, "note": "stub"})
    r = hi.analyze(str(v))
    assert r["status"] == "ok" and r["verdict"] == "likely manipulated" and r["frames"]["face_found"] >= 6
    assert set(r["cues"]) == {"cnn", "frequency", "pulse"} and r["cues"]["cnn"]["used_in_verdict"] and not r["cues"]["frequency"]["used_in_verdict"]
    assert r["quality"]["detected_level"] in ("c23", "c40") and r["disclaimer"]
    # the synthetic test video (240 px, MJPEG, huge bitrate) is nothing like the training videos, so the engine must say so
    assert r["reliability"]["level"] == "unfamiliar" and r["quality"]["out_of_range"] and r["warnings"]
    lo = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.02), landmark_fn=lambda f: pts)
    assert lo.analyze(str(v), with_pulse=False)["verdict"] == "no manipulation detected"
    none = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.zeros(len(c)), landmark_fn=lambda f: None).analyze(str(v), with_pulse=False)
    assert none["status"] == "abstained" and none["verdict"] is None and none["score"] is None


def test_to_jsonable():
    out = to_jsonable({"a": np.float32(0.5), "b": np.array([1.0, np.nan]), "c": np.int64(3), "d": float("inf"), "e": [np.bool_(True)]})
    assert out == {"a": 0.5, "b": [1.0, None], "c": 3, "d": None, "e": [True]}


def test_report_shows_measurements(bundle_dir, tmp_path):
    v = tmp_path / "v.avi"; make_video(v)
    pts = np.array([[100, 70], [220, 190]], float)
    r = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.9), landmark_fn=lambda f: pts).analyze(str(v), with_pulse=False)
    text = format_report(r)
    line = next(l for l in text.splitlines() if l.startswith("measurements:"))
    for name in ("sharpness", "blockiness", "crop_px", "bitrate_kbps", "height", "fps"):
        assert name in line                                           # the bug was an empty line
    assert "unfamiliar:" in text and "default decision:" in text and "band:" in text
    none = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.zeros(len(c)), landmark_fn=lambda f: None).analyze(str(v), with_pulse=False)
    assert "abstained" in format_report(none)
