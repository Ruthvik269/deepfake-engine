import numpy as np
import pytest

from engine.base import WindowData
from engine.branches.rppg import RPPGBranch, signal as S

FS, DUR, HR = 30.0, 20.0, 72.0


def synth_rgb(seed=0, noise=0.4, hr=HR, pulse=None):
    """Skin colour with a pulse (strongest in green), slow lighting drift and noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(FS * DUR)) / FS
    p = np.sin(2 * np.pi * hr / 60 * t) if pulse is None else pulse
    base = np.array([150.0, 120.0, 100.0])
    amp = np.array([0.2, 1.0, 0.4])
    drift = 1 + 0.03 * np.sin(2 * np.pi * 0.08 * t)
    rgb = base * drift[:, None] + amp * p[:, None] * 0.8
    return rgb + rng.normal(0, noise, rgb.shape)


@pytest.mark.parametrize("method", ["green", "chrom", "pos"])
def test_heart_rate_recovered(method):
    hr, snr = S.estimate_hr(S.extract_pulse(synth_rgb(), FS, method), FS)
    assert abs(hr - HR) < 2.0
    assert snr > 0


@pytest.mark.parametrize("hr_true", [55.0, 90.0, 120.0])
def test_other_heart_rates(hr_true):
    hr, _ = S.estimate_hr(S.extract_pulse(synth_rgb(hr=hr_true), FS, "pos"), FS)
    assert abs(hr - hr_true) < 2.5


def test_nan_frames_are_interpolated():
    rgb = synth_rgb()
    rgb[100:110] = np.nan
    hr, _ = S.estimate_hr(S.extract_pulse(rgb, FS, "pos"), FS)
    assert abs(hr - HR) < 2.5


def test_coherence_higher_for_shared_pulse():
    n = int(FS * DUR)
    rng = np.random.default_rng(1)
    t = np.arange(n) / FS
    shared = np.sin(2 * np.pi * 1.2 * t)
    real = np.stack([S.bandpass(shared + rng.normal(0, 0.3, n), FS) for _ in range(3)], 1)
    fake = np.stack([S.bandpass(rng.normal(0, 1, n), FS) for _ in range(3)], 1)
    f_real = S.multi_roi_features(real, FS)
    f_fake = S.multi_roi_features(fake, FS)
    assert f_real["coh_mean"] > 0.8
    assert f_real["coh_mean"] > f_fake["coh_mean"] + 0.2
    assert f_real["roi_hr_std"] < 2.0


def test_branch_interface():
    traces = np.stack([synth_rgb(seed=i) for i in range(3)], axis=1)   # (T, 3 ROIs, 3)
    w = WindowData(traces, FS, ["forehead", "left_cheek", "right_cheek"])
    out = RPPGBranch().extract(w)
    d = out.as_dict()
    assert out.name == "rppg" and len(out.features) == len(out.feature_names)
    assert abs(d["hr_pos"] - HR) < 2.0
    assert 0.0 <= out.confidence <= 1.0
