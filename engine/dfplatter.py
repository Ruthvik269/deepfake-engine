"""DF-Platter (Narayan et al., CVPR 2023; IIT Jodhpur): deepfakes of subjects of Indian ethnicity. Used here for external testing only.

Layout of an extracted compression folder (C0, c23 or c40), from the dataset's page:
  real/<HR|LR>/<female|male>/*.mp4                    real videos
  SetA/<method>/<HR|LR>/<female|male>/x_y.mp4          single-subject fakes: background (and body) from video x, face from video y
  real_SetB, SetB, real_SetC, SetC                      multi-face videos (several people per frame)
Only the single-subject Set A is scanned by default: the engine scores one face per frame, so multi-face videos would be judged on
whichever face it happens to find. Folder names are matched without regard to case. Licence: non-commercial research, no
redistribution, and any public work must cite the paper."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .external import VIDEO_EXT, group_of
from .training.feature_analysis import group_bootstrap_auc

METHODS = ("faceshifter", "fsgan", "faceswap")
CITATION = ("K. Narayan, H. Agarwal, K. Thakral, S. Mittal, M. Vatsa and R. Singh, DF-Platter: Multi-subject Heterogeneous Deepfake Dataset, "
            "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2023.")


def _child(folder: Path, name: str) -> Path | None:
    """The sub-folder of `folder` called `name`, ignoring case."""
    if not folder.is_dir():
        return None
    return next((p for p in folder.iterdir() if p.is_dir() and p.name.lower() == name.lower()), None)


def _subdirs(folder: Path | None) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.is_dir()], key=lambda p: p.name.lower()) if folder and folder.is_dir() else []


def _videos(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)


def attributes(path) -> dict:
    """set, method, resolution and gender read from a DF-Platter path."""
    parts = [p.lower() for p in Path(str(path).replace("\\", "/")).parts]
    st = next((p for p in parts if p in ("real", "seta", "setb", "setc", "real_setb", "real_setc")), None)
    return {"set": {"seta": "SetA", "setb": "SetB", "setc": "SetC"}.get(st, st),
            "method": next((p for p in parts if p in METHODS), "real" if st and st.startswith("real") else None),
            "resolution": next((p.upper() for p in parts if p in ("hr", "lr")), None),
            "gender": next((p for p in parts if p in ("female", "male")), None)}


def _stratified(df: pd.DataFrame, n: int, keys: list[str], seed: int) -> pd.DataFrame:
    """At most n rows, spread as evenly as possible over the strata (round robin over shuffled strata)."""
    if not n or len(df) <= n:
        return df
    rng = np.random.default_rng(seed)
    strata = [g.iloc[rng.permutation(len(g))] for _, g in df.groupby(keys, sort=True)]
    picked, i = [], 0
    while len(picked) < n:
        added = False
        for g in strata:
            if i < len(g) and len(picked) < n:
                picked.append(g.index[i])
                added = True
        if not added:
            break
        i += 1
    return df.loc[picked]


def scan_dfplatter(root, sets=("SetA",), resolutions=("HR", "LR"), per_class: int = 0, seed: int = 0) -> pd.DataFrame:
    """Videos of an extracted DF-Platter compression folder: path, label (1 = fake), set, method, resolution, gender, group.
    group is the background video x (x for a real video x.mp4, x for a fake x_y.mp4), so a real video and the fakes built on it are
    resampled together. per_class > 0 keeps that many videos per class, spread evenly over method, resolution and gender."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder: point --dfplatter at the extracted C0, c23 or c40 folder")
    rows = []
    real = _child(root, "real")
    for res in resolutions:
        for gdir in _subdirs(_child(real, res) if real else None):
            rows += [{"path": str(v), "label": 0} for v in _videos(gdir)]
    for st in sets:
        sdir = _child(root, st)
        for mdir in _subdirs(sdir):
            for res in resolutions:
                for gdir in _subdirs(_child(mdir, res)):
                    rows += [{"path": str(v), "label": 1} for v in _videos(gdir)]
    if not rows:
        raise FileNotFoundError(f"no DF-Platter videos found under {root} (expected real/<HR|LR>/<gender>/ and SetA/<method>/<HR|LR>/<gender>/)")
    df = pd.DataFrame(rows)
    att = pd.DataFrame([attributes(p) for p in df.path])
    df = pd.concat([df, att], axis=1)
    df["group"] = df.path.map(group_of)
    if per_class:
        df = pd.concat([_stratified(df[df.label == 0], per_class, ["resolution", "gender"], seed),
                        _stratified(df[df.label == 1], per_class, ["method", "resolution", "gender"], seed)], ignore_index=True)
    return df.reset_index(drop=True)


def breakdown(rows: pd.DataFrame, n_boot: int = 200, min_per_class: int = 8) -> dict:
    """AUC and abstention by resolution, gender and generation method. rows: path, label, status, score (an evaluate_external result).
    Resolution and gender compare real and fake videos of that resolution or gender; a method compares its fakes with all real videos."""
    d = rows.copy()
    att = pd.DataFrame([attributes(p) for p in d.path], index=d.index)
    d = pd.concat([d, att], axis=1)
    d["group"] = d.path.map(group_of)
    ok = d[d.status == "ok"]

    def auc(sub):
        if (sub.label == 0).sum() < min_per_class or (sub.label == 1).sum() < min_per_class:
            return {"auc": None, "real": int((sub.label == 0).sum()), "fake": int((sub.label == 1).sum())}
        a, lo, hi = group_bootstrap_auc(sub.label.values, sub.score.values, sub.group.values, n_boot)
        return {"auc": a, "ci_low": lo, "ci_high": hi, "real": int((sub.label == 0).sum()), "fake": int((sub.label == 1).sum())}

    out = {"by_resolution": {}, "by_gender": {}, "by_method": {}, "abstained": {}}
    for col, key in (("resolution", "by_resolution"), ("gender", "by_gender")):
        for v in sorted(x for x in ok[col].dropna().unique()):
            out[key][v] = auc(ok[ok[col] == v])
    for m in sorted(x for x in ok.method.dropna().unique() if x != "real"):
        out["by_method"][m] = auc(ok[(ok.label == 0) | (ok.method == m)])
    for res in sorted(x for x in d.resolution.dropna().unique()):
        sub = d[d.resolution == res]
        out["abstained"][res] = {cls: f"{int((s.status != 'ok').sum())}/{len(s)}" for cls, s in (("real", sub[sub.label == 0]), ("fake", sub[sub.label == 1]))}
    return out
