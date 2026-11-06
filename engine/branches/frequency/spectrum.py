"""Frequency-artifact cue: radially averaged 2-D power spectrum of face crops.
Generators that up-sample leave traces in the high-frequency part of the spectrum."""
from __future__ import annotations

import numpy as np

from engine.base import Branch, BranchOutput, WindowData

N_BINS = 32
FREQ_NAMES = [f"freq_p{i:02d}" for i in range(N_BINS)] + ["freq_hf_mid", "freq_slope", "freq_peak"]


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def _logpower(gray: np.ndarray):
    g = gray.astype(np.float64)
    g = g - g.mean()
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    yy, xx = np.indices(power.shape)
    r = np.hypot(yy - h / 2, xx - w / 2)
    rmax = min(h, w) / 2
    keep = r < rmax
    b = (r[keep] / rmax * N_BINS).astype(int)
    return np.log(power[keep] + 1e-9), b, r[keep] / rmax


def radial_profile(gray: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Mean log-power in n_bins rings from low to Nyquist frequency."""
    lp, b, _ = _logpower(gray)
    return np.bincount(b, weights=lp, minlength=n_bins) / np.maximum(np.bincount(b, minlength=n_bins), 1)


def frame_features(gray: np.ndarray) -> np.ndarray:
    lp, b, rr = _logpower(gray)
    p = np.bincount(b, weights=lp, minlength=N_BINS) / np.maximum(np.bincount(b, minlength=N_BINS), 1)
    rel = p - p[:4].mean()                                  # shape of the spectrum, not its overall level
    lin = np.exp(p - p.max())
    # log ratio of power in the top quarter of frequencies to power in the middle band
    hf_mid = np.log(lin[int(0.75 * N_BINS):].sum() / lin[N_BINS // 4: N_BINS // 2].sum())
    slope = np.polyfit(np.log(np.arange(2, N_BINS) + 1.0), p[2:], 1)[0]
    # azimuthal averaging dilutes periodic grid traces, so also keep the strongest isolated spike
    # in the upper half of the spectrum, measured against its own ring's mean
    hi = rr > 0.5
    peak = float((lp[hi] - p[b[hi]]).max())
    return np.concatenate([rel, [hf_mid, slope, peak]])


def crops_features(crops: np.ndarray) -> np.ndarray:
    """crops (K, H, W, 3) uint8 -> mean feature vector over the K frames."""
    return np.mean([frame_features(to_gray(c)) for c in crops], axis=0)


class FrequencyBranch(Branch):
    name = "frequency"

    def extract(self, w: WindowData) -> BranchOutput:
        if w.crops is None or len(w.crops) == 0:
            raise ValueError("FrequencyBranch needs WindowData.crops")
        return BranchOutput(self.name, FREQ_NAMES, crops_features(w.crops), confidence=float(w.valid_fraction))
