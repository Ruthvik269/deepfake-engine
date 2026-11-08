import base64
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, "tests")
from engine.engine import Engine                                                     # noqa: E402
from engine.explain import build_explanation, data_uri, overlay, skipped_explanation, strength, top_frames   # noqa: E402
from test_engine_bundle import bundle_dir, make_cache, make_video                    # noqa: E402,F401  (fixtures)


def test_top_frames_and_overlay():
    assert top_frames([0.1, 0.9, 0.5, 0.9, 0.2], 3) == [1, 3, 2]                     # highest first, ties keep frame order
    assert top_frames([0.4], 3) == [0]
    crop = np.full((32, 32, 3), 100, np.uint8)
    cam = np.zeros((32, 32))
    cam[:, 16:] = 1.0
    ov = overlay(crop, cam)
    assert ov.shape == crop.shape and ov.dtype == np.uint8 and not np.array_equal(ov[:, :16], ov[:, 16:])   # hot half differs from cold half
    assert np.array_equal(ov[:, :16], crop[:, :16])                                   # where the map is cold the crop is untouched


def test_data_uri_round_trip():
    img = np.zeros((40, 50, 3), np.uint8)
    img[:, :, 0] = 255                                                                # pure red, RGB
    uri = data_uri(img)
    assert uri.startswith("data:image/jpeg;base64,")
    back = cv2.imdecode(np.frombuffer(base64.b64decode(uri.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert back.shape == (40, 50, 3) and back[..., 2].mean() > 200 and back[..., 0].mean() < 60   # still red after the BGR round trip


def test_build_explanation_shape():
    crops = np.random.default_rng(0).integers(0, 255, (5, 24, 24, 3), dtype=np.uint8)
    ex = build_explanation(crops, [0.1, 0.8, 0.3, 0.95, 0.2], [3, 1], np.random.rand(2, 24, 24))
    assert ex["method"] == "Grad-CAM" and "not where the face was edited" in ex["note"] and ex["skipped"] is False
    assert [i["frame"] for i in ex["images"]] == [3, 1] and ex["images"][0]["score"] == 0.95
    assert all(i["overlay"].startswith("data:image/jpeg") and i["crop"].startswith("data:image/jpeg") for i in ex["images"])


def test_engine_adds_heatmaps_only_when_asked(bundle_dir, tmp_path):  # noqa: F811
    v = tmp_path / "v.avi"
    make_video(v)
    pts = np.array([[100, 70], [220, 190]], float)
    seen = []

    def cam_fn(level, crops):
        seen.append(len(crops))
        return np.random.default_rng(1).random((len(crops), crops.shape[1], crops.shape[2]))
    eng = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.linspace(0.1, 0.9, len(c)), landmark_fn=lambda f: pts, pulse_fn=lambda p: {"usable": False, "note": "stub"},
                 cam_fn=cam_fn)
    r = eng.analyze(str(v), with_pulse=False, explain=True)
    ex = r["explanation"]
    n = r["frames"]["face_found"]
    assert r["status"] == "ok" and seen == [3] and len(ex["images"]) == 3
    assert [i["frame"] for i in ex["images"]] == [n - 1, n - 2, n - 3]                # the three highest-scoring crops, highest first
    scores = [i["score"] for i in ex["images"]]
    assert scores == sorted(scores, reverse=True)
    assert eng.analyze(str(v), with_pulse=False)["explanation"] is None and seen == [3]   # off by default: no heatmap work at all


def test_gradcam_on_a_real_resnet():
    torch = pytest.importorskip("torch")
    from torchvision import models
    from engine.explain import gradcam
    m = models.resnet18(weights=None)
    m.fc = torch.nn.Linear(512, 1)
    m.eval()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    crops = np.random.default_rng(0).integers(0, 255, (2, 224, 224, 3), dtype=np.uint8)
    cams = gradcam(m, crops, "cpu")
    assert cams.shape == (2, 224, 224) and np.isfinite(cams).all() and cams.min() >= 0 and cams.max() <= 1
    assert len(m.layer4[-1]._forward_hooks) == 0                                      # the hook is removed again
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())          # the model is not changed


def test_weak_evidence_looks_weak_and_low_scores_get_no_map():
    assert strength(1.0) == 0.6 and abs(strength(0.01) - 0.09) < 1e-9 and strength(0.2) < strength(0.6) < strength(0.95)
    crop = np.full((32, 32, 3), 100, np.uint8)
    cam = np.ones((32, 32))
    weak = np.abs(overlay(crop, cam, strength(0.05)).astype(int) - crop).mean()
    sure = np.abs(overlay(crop, cam, strength(0.99)).astype(int) - crop).mean()
    assert weak < sure / 3                                                            # a crop scoring 0.05 is only faintly coloured
    sk = skipped_explanation()
    assert sk["skipped"] is True and sk["images"] == [] and "score is low" in sk["note"]


def test_engine_skips_the_map_for_a_low_result_and_keeps_it_otherwise(bundle_dir, tmp_path):  # noqa: F811
    v = tmp_path / "v.avi"
    make_video(v)
    pts = np.array([[100, 70], [220, 190]], float)
    calls = []

    def run(val):
        e = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), val), landmark_fn=lambda f: pts, pulse_fn=lambda p: {"usable": False, "note": "x"},
                   cam_fn=lambda lv, c: calls.append(len(c)) or np.ones((len(c), c.shape[1], c.shape[2])))
        return e.analyze(str(v), with_pulse=False, explain=True)
    low, mid, high = run(0.02), run(0.5), run(0.98)
    assert [r["band"]["name"] for r in (low, mid, high)] == ["low", "uncertain", "high"]
    assert low["explanation"]["skipped"] and low["explanation"]["images"] == []
    assert len(mid["explanation"]["images"]) == 3 and len(high["explanation"]["images"]) == 3
    assert calls == [3, 3]                                                            # no heatmap work at all for the low result
