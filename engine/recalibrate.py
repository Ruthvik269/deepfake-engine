"""Adapting the decision threshold to a new domain with a few labelled videos.

Background: on DeepFakeDetection the engine ranked videos well (AUC 0.83) but its FaceForensics++ threshold caught only 49%
of fakes. These helpers measure how much a small labelled sample from the new domain fixes that, on videos of people the
threshold was NOT chosen on, and write the chosen threshold to the bundle as an explicit, reported override."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bundle_builder import youden_threshold


def threshold_for_fpr(real_scores, target_fpr: float) -> float:
    """Smallest threshold at which at most floor(target_fpr * n) of these real videos are flagged (conservative)."""
    r = np.sort(np.asarray(real_scores, float))[::-1]
    if len(r) == 0:
        raise ValueError("need at least one real video to set a false-alarm target")
    k = int(np.floor(target_fpr * len(r)))
    return float(r.min()) if k >= len(r) else float(np.nextafter(r[k], np.inf))


def rates(label, flagged) -> tuple[float, float]:
    label, flagged = np.asarray(label), np.asarray(flagged, bool)
    tpr = float(flagged[label == 1].mean()) if (label == 1).any() else float("nan")
    fpr = float(flagged[label == 0].mean()) if (label == 0).any() else float("nan")
    return tpr, fpr


def simulate(rows: pd.DataFrame, n_per_class=(5, 10, 20), target_fpr: float = 0.10, repeats: int = 300, seed: int = 0):
    """rows: one scored video per row with label, score, group (person/actor) and verdict (the default decision).
    Each repeat splits the PEOPLE into a calibration half and an evaluation half, draws n real + n fake calibration videos,
    picks a threshold two ways (Youden's J, or a target false-alarm rate on the real videos) and measures TPR/FPR on the
    evaluation people. Returns (per-repeat table, summary)."""
    rng = np.random.default_rng(seed)
    groups = np.array(sorted(rows.group.unique()))
    if len(groups) < 4:
        raise ValueError(f"only {len(groups)} distinct people; the simulation needs at least 4")
    out = []
    for _ in range(repeats):
        perm = rng.permutation(groups)
        cal_g, ev_g = set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])
        cal, ev = rows[rows.group.isin(cal_g)], rows[rows.group.isin(ev_g)]
        if ev.label.nunique() < 2:
            continue
        tpr, fpr = rates(ev.label, ev.verdict == "likely manipulated")
        out.append(dict(n=0, method="default threshold", tpr=tpr, fpr=fpr))
        for n in n_per_class:
            real, fake = cal[cal.label == 0], cal[cal.label == 1]
            if len(real) < n or len(fake) < n:
                continue
            r = real.sample(n, random_state=int(rng.integers(1e9)))
            f = fake.sample(n, random_state=int(rng.integers(1e9)))
            lab, sc = np.r_[r.label.values, f.label.values], np.r_[r.score.values, f.score.values]
            for name, t in (("Youden's J", youden_threshold(lab, sc)), (f"target false alarms {target_fpr:.0%}", threshold_for_fpr(r.score.values, target_fpr))):
                tpr, fpr = rates(ev.label, ev.score >= t)
                out.append(dict(n=n, method=name, tpr=tpr, fpr=fpr))
    R = pd.DataFrame(out)
    S = R.groupby(["n", "method"]).agg(repeats=("tpr", "size"), tpr_mean=("tpr", "mean"), tpr_sd=("tpr", "std"),
                                       fpr_mean=("fpr", "mean"), fpr_sd=("fpr", "std")).reset_index()
    return R, S


def apply_override(bundle_dir, level: str, threshold: float, note: str) -> dict:
    """Write (or update) models/bundle/overrides.json. The engine then reports that an override is active."""
    f = Path(bundle_dir) / "overrides.json"
    d = json.loads(f.read_text()) if f.exists() else {"thresholds": {}}
    d["thresholds"][level] = float(threshold)
    d["note"] = note
    f.write_text(json.dumps(d, indent=2))
    return d


def clear_override(bundle_dir) -> bool:
    f = Path(bundle_dir) / "overrides.json"
    if f.exists():
        f.unlink()
        return True
    return False
