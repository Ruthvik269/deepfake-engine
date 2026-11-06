import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from engine.compression_study import by_subject, encode, ffmpeg_available, pulse_windows, run_study, summarize

FPS = 30.0


def traces_with_pulse(amp, secs=24, seed=0, hr=72.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(FPS * secs)) / FPS
    p = np.sin(2 * np.pi * hr / 60 * t)
    base = np.array([150.0, 120.0, 100.0])
    rgb = base + np.array([0.3, 1.0, 0.1]) * (amp * p)[:, None] + rng.normal(0, 0.4, (len(t), 3))
    return np.stack([rgb, rgb, rgb], axis=1)                                   # (T, 3 ROIs, 3)


def test_pulse_windows_hr_error_and_snr_drop():
    gt_t = np.arange(0, 24, 0.5); gt_hr = np.full(len(gt_t), 72.0)
    strong = pd.DataFrame(pulse_windows(traces_with_pulse(2.0), FPS, gt_hr, gt_t))
    none = pd.DataFrame(pulse_windows(traces_with_pulse(0.0), FPS, gt_hr, gt_t))
    assert set(strong.method) == {"green", "chrom", "pos"} and strong.abs_err.dropna().median() < 3
    assert strong[strong.method == "pos"].snr_db.median() > 3 > none[none.method == "pos"].snr_db.median()


def test_summarize_orders_settings_and_aggregates():
    rows = []
    for crf, snr in (("original", 6.0), (40, -3.0), (18, 5.5), (28, 1.0)):
        for sub in ("s1", "s2"):
            for m in ("pos", "chrom", "green"):
                rows.append(dict(subject=sub, crf=crf, method=m, snr_db=snr, abs_err=1.0, bitrate_kbps=100.0 / (1 + (0 if crf == "original" else int(crf)))))
    T = summarize(pd.DataFrame(rows))
    assert list(T.crf) == ["original", 18, 28, 40] and T.pos_median_snr_db.is_monotonic_decreasing
    assert T.loc[T.crf == 40, "pos_share_above_3db"].iloc[0] == 0.0 and T.subjects.eq(2).all()
    assert by_subject(pd.DataFrame(rows)).shape == (2, 4)


class FromName:
    """Stub tracker: the pulse amplitude is looked up from the CRF in the file name (stands in for what compression does)."""
    def process_video(self, path, max_seconds):
        m = re.search(r"crf(\d+)", str(path))
        amp = 2.0 if m is None else max(0.0, 2.0 - 0.06 * int(m.group(1)))
        tr = traces_with_pulse(amp, secs=min(int(max_seconds), 24))
        return tr, np.ones(len(tr), bool), FPS


def test_run_study_with_injected_encoder_and_cleanup(tmp_path):
    src = tmp_path / "vid.avi"; src.write_bytes(b"x" * 5000)
    calls = []
    def fake_encode(s, d, crf, seconds):
        calls.append(crf); Path(d).write_bytes(b"y" * (6000 - 100 * crf))
    rows = run_study({"sub1": (src, None, None)}, [18, 30, 40], str(tmp_path / "work"), FromName(), 24.0, encode_fn=fake_encode, log=lambda *a: None)
    T = summarize(rows)
    assert calls == [18, 30, 40] and list(T.crf) == ["original", 18, 30, 40]
    assert T.pos_median_snr_db.iloc[0] > T.pos_median_snr_db.iloc[-1] + 5
    assert not list((tmp_path / "work").glob("*.mp4"))                                  # re-encoded files removed unless keep=True


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_real_ffmpeg_makes_a_faint_pulse_disappear(tmp_path):
    rng = np.random.default_rng(0)
    W, H, secs = 320, 240, 16
    tex = cv2.GaussianBlur(rng.normal(0, 18, (H, W, 3)).astype(np.float32), (0, 0), 3)
    clean = tmp_path / "clean.avi"
    w = cv2.VideoWriter(str(clean), cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
    for i in range(30 * secs):
        f = np.clip(np.array([150, 120, 100], np.float32) + tex, 0, 255)
        p = 1.2 * np.sin(2 * np.pi * 1.2 * i / 30); f[:, :, 1] += p; f[:, :, 0] += 0.3 * p
        w.write(np.clip(f, 0, 255).astype(np.uint8))
    w.release()

    class Boxes:
        boxes = [(40, 40, 100, 100), (120, 40, 180, 100), (200, 40, 260, 100)]
        def process_video(self, path, max_seconds):
            cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30; tr = []
            while len(tr) < max_seconds * fps:
                ok, f = cap.read()
                if not ok:
                    break
                tr.append([f[y0:y1, x0:x1][:, :, ::-1].reshape(-1, 3).mean(0) for x0, y0, x1, y1 in self.boxes])
            return np.array(tr), np.ones(len(tr), bool), fps
    T = summarize(run_study({"syn": (clean, None, None)}, [18, 45], str(tmp_path / "w"), Boxes(), secs, log=lambda *a: None)).set_index("crf")
    assert T.loc[18, "pos_median_snr_db"] > T.loc[45, "pos_median_snr_db"] + 5 and T.loc[18, "bitrate_kbps"] > T.loc[45, "bitrate_kbps"]
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        encode(str(tmp_path / "missing.avi"), str(tmp_path / "o.mp4"), 23)


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_pixel_format_preset_and_lossless_options(tmp_path):
    import subprocess
    src = tmp_path / "s.avi"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
    rng = np.random.default_rng(0)
    for _ in range(40):
        w.write(rng.integers(100, 140, (120, 160, 3), dtype=np.uint8))
    w.release()
    for fmt in ("yuv420p", "yuv444p"):
        dst = tmp_path / f"o_{fmt}.mp4"
        encode(str(src), str(dst), 0, 2.0, pix_fmt=fmt, preset="ultrafast")           # lossless
        got = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt", "-of", "csv=p=0", str(dst)],
                             capture_output=True, text=True).stdout.strip()
        cap = cv2.VideoCapture(str(dst)); ok, frame = cap.read()
        assert got.replace("yuvj", "yuv") == fmt and ok and frame.shape == (120, 160, 3)      # chroma layout as asked (ffprobe may print the full-range name yuvj...), and OpenCV can decode it
