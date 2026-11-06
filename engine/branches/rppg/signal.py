"""Core rPPG signal processing: green / CHROM / POS pulse extraction, heart-rate
estimation, SNR, wide-band energy and multi-ROI coherence."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

HR_BAND = (0.7, 3.0)      # 42-180 bpm
WIDE_BAND = (0.7, 14.0)   # FakeCatcher keeps the "noise" up to 14 Hz


def fill_nans(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs along axis 0 (frames where no face was found)."""
    x = np.array(x, dtype=float)
    flat = x.reshape(x.shape[0], -1)
    t = np.arange(x.shape[0])
    for j in range(flat.shape[1]):
        col = flat[:, j]
        bad = np.isnan(col)
        if bad.all():
            col[:] = 0.0
        elif bad.any():
            col[bad] = np.interp(t[bad], t[~bad], col[~bad])
    return flat.reshape(x.shape)


def detrend(x: np.ndarray) -> np.ndarray:
    return sps.detrend(x, axis=0)


def bandpass(x: np.ndarray, fs: float, low: float = HR_BAND[0],
             high: float = HR_BAND[1], order: int = 4) -> np.ndarray:
    high = min(high, 0.99 * fs / 2)
    sos = sps.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x, axis=0)


def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    return bandpass(detrend(rgb[:, 1]), fs)


def chrom(rgb: np.ndarray, fs: float) -> np.ndarray:
    """de Haan & Jeanne (2013), chrominance-based method."""
    n = rgb / (rgb.mean(axis=0, keepdims=True) + 1e-8)
    r, g, b = n[:, 0], n[:, 1], n[:, 2]
    xf = bandpass(3 * r - 2 * g, fs)
    yf = bandpass(1.5 * r + g - 1.5 * b, fs)
    alpha = xf.std() / (yf.std() + 1e-8)
    return xf - alpha * yf


def pos(rgb: np.ndarray, fs: float, win_s: float = 1.6) -> np.ndarray:
    """Wang et al. (2017), plane-orthogonal-to-skin method (overlap-add)."""
    T = rgb.shape[0]
    l = int(round(win_s * fs))
    if T < l:
        raise ValueError("signal shorter than POS window")
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    H = np.zeros(T)
    for t in range(l, T + 1):
        c = rgb[t - l:t].T                              # (3, l)
        cn = c / (c.mean(axis=1, keepdims=True) + 1e-8)
        s = proj @ cn
        h = s[0] + (s[0].std() / (s[1].std() + 1e-8)) * s[1]
        H[t - l:t] += h - h.mean()
    return bandpass(detrend(H), fs)


METHODS = {"green": green, "chrom": chrom, "pos": pos}


def extract_pulse(rgb: np.ndarray, fs: float, method: str = "pos") -> np.ndarray:
    """rgb: (T, 3) mean skin colour per frame -> filtered pulse signal (T,)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}")
    return METHODS[method](fill_nans(rgb), fs)


def spectrum(x: np.ndarray, fs: float, nfft_mult: int = 8):
    x = x - x.mean()
    nfft = int(2 ** np.ceil(np.log2(len(x) * nfft_mult)))
    X = np.fft.rfft(x * np.hanning(len(x)), n=nfft)
    return np.fft.rfftfreq(nfft, 1 / fs), np.abs(X) ** 2


def pulse_snr(freqs, power, f0, band=HR_BAND, tol=0.1) -> float:
    """SNR (dB): power near the peak and its 2nd harmonic vs the rest of the band."""
    region = (freqs >= band[0]) & (freqs <= band[1])
    sig = region & ((np.abs(freqs - f0) <= tol) | (np.abs(freqs - 2 * f0) <= tol))
    s = power[sig].sum()
    n = power[region].sum() - s
    return float(10 * np.log10((s + 1e-12) / (n + 1e-12)))


def estimate_hr(x: np.ndarray, fs: float, band=HR_BAND) -> tuple[float, float]:
    """Return (heart rate in bpm, SNR in dB) from a pulse signal."""
    freqs, power = spectrum(x, fs)
    m = (freqs >= band[0]) & (freqs <= band[1])
    f0 = freqs[m][np.argmax(power[m])]
    return float(f0 * 60.0), pulse_snr(freqs, power, f0, band)


def wideband_ratio(raw: np.ndarray, fs: float) -> float:
    """Fraction of 0.7-14 Hz energy that lies above the heart-rate band."""
    hi = min(WIDE_BAND[1], 0.99 * fs / 2)
    freqs, power = spectrum(detrend(raw), fs)
    wide = (freqs >= WIDE_BAND[0]) & (freqs <= hi)
    above = (freqs > HR_BAND[1]) & (freqs <= hi)
    return float(power[above].sum() / (power[wide].sum() + 1e-12))


def multi_roi_features(pulses: np.ndarray, fs: float, peak_tol: float = 0.15) -> dict[str, float]:
    """pulses: (T, R) filtered pulse per ROI. Real faces -> ROIs agree; fakes less so.

    coh_* is measured around the consensus pulse frequency (the pulse occupies a
    narrow peak, so a whole-band average would dilute it); coh_band_mean is the
    whole 0.7-3 Hz average, kept as a secondary feature.
    """
    T, R = pulses.shape
    hrs = [estimate_hr(pulses[:, r], fs)[0] for r in range(R)]
    f0 = float(np.median(hrs)) / 60.0
    coh, coh_band, corr = [], [], []
    nper = max(8, min(int(fs * 8), T // 3))
    for i in range(R):
        for j in range(i + 1, R):
            f, c = sps.coherence(pulses[:, i], pulses[:, j], fs=fs, nperseg=nper)
            band = (f >= HR_BAND[0]) & (f <= HR_BAND[1])
            peak = np.abs(f - f0) <= peak_tol
            coh.append(c[peak].mean() if peak.any() else 0.0)
            coh_band.append(c[band].mean())
            corr.append(np.corrcoef(pulses[:, i], pulses[:, j])[0, 1])
    return {
        "roi_hr_std": float(np.std(hrs)),
        "coh_mean": float(np.mean(coh)) if coh else 0.0,
        "coh_min": float(np.min(coh)) if coh else 0.0,
        "coh_band_mean": float(np.mean(coh_band)) if coh_band else 0.0,
        "corr_mean": float(np.mean(corr)) if corr else 0.0,
    }
