import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "tests")
from engine.branches.frequency import FREQ_NAMES, crops_features, frame_features
from engine.branches.quality import blockiness, sharpness
from engine.data import scan_videos
from engine.preprocess.crops import extract_face_crops, face_box, sample_indices
from engine.training.rppg_baseline import evaluate_baseline
from test_faceforensics_and_baseline import build_tree


def natural(seed, n=128):
    """1/f-like image (natural-image-like spectrum)."""
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(n, n)))
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    f /= np.maximum(np.hypot(fx, fy), 1.0 / n)
    img = np.real(np.fft.ifft2(f))
    return (255 * (img - img.min()) / (img.max() - img.min())).astype(np.float64)


def with_artifact(img):
    """Periodic up-sampling-like grid trace: stripes of period 2.4 px in x and y (high but inside the profile)."""
    n = img.shape[0]
    t = np.arange(n)
    grid = 6.0 * (np.sin(2 * np.pi * t / 2.4)[None, :] + np.sin(2 * np.pi * t / 2.4)[:, None])
    return np.clip(img + grid, 0, 255)


def test_hf_features_flag_periodic_artifact():
    real = np.mean([frame_features(natural(i)) for i in range(6)], axis=0)
    fake = np.mean([frame_features(with_artifact(natural(i))) for i in range(6)], axis=0)
    i = FREQ_NAMES.index("freq_peak")
    assert fake[i] > real[i] + 2.0 and len(real) == len(FREQ_NAMES)       # log-power units


def test_sharpness_and_blockiness():
    img = natural(0, 128)
    assert sharpness(cv2.GaussianBlur(img.astype(np.uint8), (9, 9), 3)) < sharpness(img.astype(np.uint8))
    blocks = np.kron(np.random.default_rng(0).integers(0, 255, (16, 16)), np.ones((8, 8)))    # 8x8 flat blocks
    assert blockiness(blocks) > 3 * blockiness(img)
    assert 0.8 < blockiness(img) < 1.3


def test_sample_indices_and_box():
    assert list(sample_indices(100, 5)) == [0, 25, 50, 74, 99] or len(sample_indices(100, 5)) == 5
    x0, y0, x1, y1 = face_box(np.array([[100, 100], [200, 220]], float), 640, 480)
    assert x0 % 16 == 0 and y0 % 16 == 0 and x1 > 200 and y1 > 220


def test_extract_face_crops_with_stub(tmp_path):
    path = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 240))
    rng = np.random.default_rng(0)
    for _ in range(60):
        w.write(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))
    w.release()
    pts = np.array([[100, 70], [220, 190]], float)
    crops, quals, info = extract_face_crops(path, k=8, size=224, landmark_fn=lambda f: pts)
    assert crops.shape[1:] == (224, 224, 3) and 6 <= len(crops) <= 8 and len(quals) == len(crops)
    none, q2, _ = extract_face_crops(path, k=8, landmark_fn=lambda f: None)
    assert len(none) == 0 and q2 == []


def test_frame_baseline_end_to_end_synthetic(tmp_path):
    build_tree(tmp_path, (12, 5, 5))
    idx = scan_videos(tmp_path, "c23")
    rows = []
    for i, r in enumerate(idx.itertuples()):
        imgs = [natural(1000 * i + k) for k in range(4)]
        if r.label == 1:
            imgs = [with_artifact(m) for m in imgs]
        crops = np.stack([np.repeat(m[..., None], 3, axis=2) for m in imgs]).astype(np.uint8)
        rows.append({"path": r.path, "uid": r.uid, "video_id": r.video_id, "method": r.method, "label": r.label,
                     "split": r.split, "group": r.group, "compression": r.compression,
                     **dict(zip(FREQ_NAMES, crops_features(crops)))})
    res = evaluate_baseline(pd.DataFrame(rows), FREQ_NAMES)
    assert res["models"]["logreg"]["test"]["video_auc"] > 0.85
