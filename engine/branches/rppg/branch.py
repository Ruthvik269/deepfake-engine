from __future__ import annotations

import numpy as np

from engine.base import Branch, BranchOutput, WindowData
from . import signal as S


class RPPGBranch(Branch):
    """Physiological cue: pulse strength, cross-method / cross-ROI agreement."""

    name = "rppg"

    def extract(self, w: WindowData) -> BranchOutput:
        traces = S.fill_nans(w.rgb_traces)               # (T, R, 3)
        fs = w.fs
        mean_rgb = traces.mean(axis=1)                   # (T, 3), ROI-averaged

        feats: dict[str, float] = {}
        hrs = []
        for m in ("green", "chrom", "pos"):
            hr, snr = S.estimate_hr(S.extract_pulse(mean_rgb, fs, m), fs)
            feats[f"hr_{m}"], feats[f"snr_{m}"] = hr, snr
            hrs.append(hr)
        feats["method_hr_std"] = float(np.std(hrs))

        pulses = np.stack(
            [S.extract_pulse(traces[:, r], fs, "pos") for r in range(traces.shape[1])], axis=1
        )
        feats.update(S.multi_roi_features(pulses, fs))
        feats["wideband_ratio"] = S.wideband_ratio(mean_rgb[:, 1], fs)
        feats["valid_fraction"] = float(w.valid_fraction)

        # Placeholder confidence from pulse SNR; the quality estimator will replace this.
        conf = float(np.clip((feats["snr_pos"] + 5.0) / 15.0, 0.0, 1.0)) * w.valid_fraction
        names = list(feats)
        return BranchOutput(self.name, names, np.array([feats[n] for n in names]), conf,
                            extras={"pulse": pulses.mean(axis=1)})
