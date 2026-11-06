import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "tests")
from engine.engine import Engine
from engine.external import evaluate
from engine.preprocess.fallback import FallbackLandmarks, haar_detector
from test_engine_bundle import bundle_dir, make_cache, make_video  # noqa: F401  (fixtures)


def test_fallback_maps_landmarks_back_to_the_frame():
    frame = np.zeros((240, 320, 3), np.uint8)
    seen = []

    def base(f):
        seen.append(f.shape[:2])
        return np.array([[160.0, 160.0], [200.0, 200.0]]) if f.shape[0] == 320 else None       # only the zoomed copy has a face

    fb = FallbackLandmarks(base, detect_fn=lambda f: (100, 80, 40, 40), context=2.0, zoom_side=320)
    pts = fb(frame)
    # crop = x 80..160, y 60..140 (80 px), zoomed x4 -> landmarks / 4 + (80, 60)
    assert np.allclose(pts, [[120.0, 100.0], [130.0, 110.0]]) and fb.used == 1
    assert seen == [(240, 320), (320, 320)]
    assert FallbackLandmarks(lambda f: None, detect_fn=lambda f: None)(frame) is None            # nothing found anywhere
    assert FallbackLandmarks(lambda f: None, detect_fn=lambda f: (10, 10, 30, 30))(frame) is None  # false detection is rejected
    direct = FallbackLandmarks(lambda f: np.zeros((2, 2)), detect_fn=lambda f: (1, 1, 1, 1))
    direct(frame)
    assert direct.used == 0                                                                        # direct finds are not fallbacks


def test_haar_detector_runs_and_finds_nothing_in_noise():
    det = haar_detector()
    noise = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    assert det(noise) is None or len(det(noise)) == 4


def test_engine_uses_fallback_and_reports_it(bundle_dir, tmp_path):  # noqa: F811
    v = tmp_path / "v.avi"; make_video(v)
    base = lambda f: np.array([[100.0, 100.0], [220.0, 220.0]]) if f.shape[0] == 320 else None
    eng = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.9), landmark_fn=base, detector_fn=lambda f: (100, 80, 40, 40))
    r = eng.analyze(str(v), with_pulse=False)
    assert r["status"] == "ok" and r["frames"]["via_fallback"] == r["frames"]["face_found"] >= 6
    assert any("fallback" in x for x in r["reliability"]["reasons"])
    off = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.9), landmark_fn=base, fallback=False)
    assert off.analyze(str(v), with_pulse=False)["status"] == "abstained"


def test_evaluate_splits_by_fallback_use():
    rng = np.random.default_rng(0)
    n = 160
    label = (np.arange(n) % 2).astype(int)
    fb = (np.arange(n) // 2) % 2 == 0
    score = np.clip(0.3 + 0.4 * label + rng.normal(0, 0.15, n), 0.01, 0.99)
    R = pd.DataFrame({"path": [f"/d/{i // 4:02d}__v{i}.mp4" for i in range(n)], "label": label, "status": "ok",
                      "verdict": np.where(score > 0.5, "likely manipulated", "no manipulation detected"), "score": score, "raw": score,
                      "detected_level": "c23", "flagged": False, "face_found": 10, "via_fallback": np.where(fb, 9, 0)})
    s = evaluate(R, n_boot=20)
    assert s["mostly_fallback"]["real"] + s["mostly_fallback"]["fake"] == int(fb.sum())
    assert "fallback_subset" in s and "direct_subset" in s
    assert "mostly_fallback" not in evaluate(R.drop(columns=["via_fallback"]), n_boot=0)                # old result files still work


def test_failures_are_reported_separately_from_abstentions():
    R = pd.DataFrame({"path": [f"/d/{i}__v.mp4" for i in range(6)], "label": [0, 0, 0, 1, 1, 1],
                      "status": ["ok", "abstained", "failed: boom", "ok", "abstained", "failed: boom"],
                      "verdict": ["no manipulation detected", None, None, "likely manipulated", None, None],
                      "score": [0.2, None, None, 0.9, None, None], "raw": [0.2, None, None, 0.9, None, None],
                      "detected_level": ["c23", None, None, "c23", None, None], "flagged": [False, None, None, False, None, None]})
    s = evaluate(R, n_boot=0, use_groups=False)
    assert s["failed"] == 2 and s["abstained_real"] == 1 and s["abstained_fake"] == 1 and s["scored_real"] == 1


def test_engine_survives_a_broken_fallback_detector(bundle_dir, tmp_path, monkeypatch):  # noqa: F811
    import engine.engine as em
    monkeypatch.setattr(em, "haar_detector", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cascade file not found")))
    v = tmp_path / "v.avi"; make_video(v)
    pts = np.array([[100.0, 70.0], [220.0, 190.0]])
    eng = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.9), landmark_fn=lambda f: pts)
    r = eng.analyze(str(v), with_pulse=False)
    assert r["status"] == "ok" and "cascade" in eng.fallback_error                 # analysis works, reason is recorded


def test_evaluate_when_every_video_failed():
    R = pd.DataFrame({"path": [f"/d/{i}__v.mp4" for i in range(6)], "label": [0, 0, 0, 1, 1, 1], "status": "failed: RuntimeError: boom"})
    s = evaluate(R, n_boot=0)
    assert s["failed"] == 6 and s["scored_real"] == 0 and "auc_pooled" not in s


def test_cascade_search_reports_where_it_looked(tmp_path, monkeypatch):
    import pytest
    from engine.preprocess.fallback import cascade_candidates
    bogus = tmp_path / "nope.xml"
    monkeypatch.setenv("FACE_CASCADE", str(tmp_path / "also_nope.xml"))
    c = cascade_candidates(bogus)
    assert c[0] == str(bogus) and c[1].endswith("also_nope.xml") and any(x.endswith("haarcascade_frontalface_default.xml") for x in c[2:])
    monkeypatch.setattr("engine.preprocess.fallback.cascade_candidates", lambda explicit=None: [str(bogus)])
    with pytest.raises(RuntimeError, match="nope.xml"):
        haar_detector(cascade_path=bogus)


def test_explicit_cascade_path_is_used(tmp_path):
    import os
    import shutil

    from engine.preprocess.fallback import cascade_candidates
    src = next((c for c in cascade_candidates(None) if os.path.isfile(c)), None)      # the same places the application looks
    if src is None:
        pytest.skip("no frontal-face cascade file on this machine (put it in models/ or set FACE_CASCADE)")
    dst = tmp_path / "my_cascade.xml"
    shutil.copy(src, dst)
    det = haar_detector(cascade_path=dst)
    noise = np.random.default_rng(1).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    assert det(noise) is None or len(det(noise)) == 4
