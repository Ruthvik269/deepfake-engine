"""Evaluate the packaged engine on any external dataset arranged as folders of real and fake videos."""
from __future__ import annotations

import os

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from engine.training.feature_analysis import group_bootstrap_auc

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def scan_dirs(real_dirs, fake_dirs, limit: int = 0, seed: int = 0) -> pd.DataFrame:
    """Videos found (recursively) under the given folders; label 0 = real, 1 = fake. limit = max videos per class."""
    rows = []
    for label, dirs in ((0, real_dirs), (1, fake_dirs)):
        files = sorted({f for d in dirs for f in Path(d).rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXT})
        if limit and len(files) > limit:
            idx = np.random.default_rng(seed).choice(len(files), limit, replace=False)
            files = [files[i] for i in sorted(idx)]
        rows += [{"path": str(f), "label": label} for f in files]
    return pd.DataFrame(rows, columns=["path", "label"])


def scan_list(list_file, root=None, limit: int = 0, seed: int = 0):
    """Read a Celeb-DF style test list ('<label> <relative/path.mp4>' per line, either order) and return (DataFrame, info).

    The class is taken from the folder name in the path (a folder with 'synthesis' or 'fake' in its name = fake, one with 'real' = real),
    NOT from the label column, so it does not matter which number the list uses for which class. The label column is only compared
    against that, and the result is reported in info['label_note']. Files that do not exist are counted in info['missing'] and dropped."""
    list_file = Path(list_file)
    root = Path(root) if root else list_file.parent
    rows, unknown, col = [], 0, []
    for line in list_file.read_text(encoding="utf-8", errors="replace").splitlines():
        toks = line.replace("\\", "/").split()
        if not toks:
            continue
        rel = next((t for t in toks if Path(t).suffix.lower() in VIDEO_EXT), None)
        if rel is None:
            continue
        low = rel.lower()
        label = 1 if ("synthesis" in low or "fake" in low) else 0 if "real" in low else None
        if label is None:
            unknown += 1
            continue
        num = next((t for t in toks if t in ("0", "1")), None)
        if num is not None:
            col.append((int(num), label))
        rows.append({"path": str(root / rel), "label": label})
    df = pd.DataFrame(rows, columns=["path", "label"]).drop_duplicates("path")
    exists = df.path.map(lambda x: Path(x).is_file())
    info = {"listed": int(len(df)), "missing": int((~exists).sum()), "unknown_folder": unknown}
    df = df[exists].reset_index(drop=True)
    if col:
        same = sum(1 for n, l in col if n == l) / len(col)
        if same > 0.95:
            info["label_note"] = "the list's label column uses 1 = fake, 0 = real"
        elif same < 0.05:
            info["label_note"] = "the list's label column uses 1 = real, 0 = fake (labels here come from the folder names, so this does not matter)"
        else:
            info["label_note"] = f"WARNING: the list's label column agrees with the folder names for only {same:.0%} of lines; labels here come from the folder names, please check"
    if limit:
        keep = []
        for lab in (0, 1):
            d = df[df.label == lab]
            if len(d) > limit:
                d = d.iloc[sorted(np.random.default_rng(seed).choice(len(d), limit, replace=False))]
            keep.append(d)
        df = pd.concat(keep, ignore_index=True)
    return df, info


def require_real_videos(paths, min_bytes: int = 1024, max_share: float = 0.2) -> int:
    """Stop with a clear message when many video files are empty placeholders (for example after the 'replace videos with empty files' step
    that frees disk space). Returns the number of tiny files when they are few enough to carry on."""
    paths = [str(p) for p in paths]
    tiny = []
    for p in paths:
        try:
            if os.path.getsize(p) < min_bytes:
                tiny.append(p)
        except OSError:
            tiny.append(p)
    if paths and len(tiny) / len(paths) > max_share:
        raise SystemExit(f"{len(tiny)} of {len(paths)} video files are empty or tiny (under {min_bytes} bytes), for example:\n  {tiny[0]}\n"
                         "They were probably emptied to save disk space, so there is no video to read. Download them again (delete the empty files first, "
                         "because the downloader may skip files that already exist), or use a different set of videos.")
    return len(tiny)


def group_of(path: str) -> str:
    """Person/actor id from the file name: '01__scene' and '01_02__scene__x' -> '01'; 'id0_0001' -> 'id0'."""
    return Path(path).stem.split("__")[0].split("_")[0]


def _auc(d: pd.DataFrame, col: str, n_boot: int, use_groups: bool):
    if d.label.nunique() < 2:
        return None
    if n_boot <= 0:
        return float(roc_auc_score(d.label, d[col])), None, None
    g = d.group.values if use_groups else np.arange(len(d))
    return group_bootstrap_auc(d.label.values, d[col].values, g, n_boot)


def evaluate(rows: pd.DataFrame, n_boot: int = 200, use_groups: bool = True, min_per_class: int = 8) -> dict:
    """rows: path, label, status, verdict, score, raw, detected_level, flagged (one row per video)."""
    R = rows.copy()
    R["group"] = R.path.map(group_of)
    ok = R[R.status == "ok"].copy()
    if len(ok):
        ok["score"], ok["raw"], ok["flagged"] = ok.score.astype(float), ok.raw.astype(float), ok.flagged.astype(bool)
    out = {"videos": len(R), "real": int((R.label == 0).sum()), "fake": int((R.label == 1).sum()),
           "abstained_real": int(((R.label == 0) & (R.status == "abstained")).sum()), "abstained_fake": int(((R.label == 1) & (R.status == "abstained")).sum()),
           "failed": int(R.status.astype(str).str.startswith("failed").sum()),
           "scored_real": int((ok.label == 0).sum()), "scored_fake": int((ok.label == 1).sum()),
           "flagged_unfamiliar": float(ok.flagged.mean()) if len(ok) else float("nan"),
           "detected_levels": ok.detected_level.value_counts().to_dict() if len(ok) else {}}
    if len(ok) and "via_fallback" in ok and "face_found" in ok:                 # how much of the scored set needed the fallback detector
        share = ok.via_fallback.astype(float) / ok.face_found.astype(float).clip(lower=1)
        ok["mostly_fallback"] = share >= 0.5
        out["mostly_fallback"] = {"real": int(((ok.label == 0) & ok.mostly_fallback).sum()), "fake": int(((ok.label == 1) & ok.mostly_fallback).sum())}
        for name, d in (("fallback_subset", ok[ok.mostly_fallback]), ("direct_subset", ok[~ok.mostly_fallback])):
            if (d.label == 0).sum() >= min_per_class and (d.label == 1).sum() >= min_per_class:
                b = _auc(d, "score", n_boot, use_groups)
                out[name] = {"auc": b[0], "ci": None if b[1] is None else (b[1], b[2]), "real": int((d.label == 0).sum()), "fake": int((d.label == 1).sum())}
    if len(ok) and ok.label.nunique() == 2:
        a = _auc(ok, "score", n_boot, use_groups)
        out["auc_pooled"] = {"auc": a[0], "ci": None if a[1] is None else (a[1], a[2])}
        pred = ok.verdict == "likely manipulated"
        out["true_positive_rate"], out["false_positive_rate"] = float(pred[ok.label == 1].mean()), float(pred[ok.label == 0].mean())
        out["per_level"] = {}
        for lv, d in ok.groupby("detected_level"):
            if (d.label == 0).sum() >= min_per_class and (d.label == 1).sum() >= min_per_class:
                b = _auc(d, "raw", n_boot, use_groups)
                out["per_level"][lv] = {"auc": b[0], "ci": None if b[1] is None else (b[1], b[2]),
                                        "real": int((d.label == 0).sum()), "fake": int((d.label == 1).sum())}
    return out


def breakdown(rows: pd.DataFrame, low: float = 0.2, high: float = 0.8, n_boot: int = 200, min_per_class: int = 8) -> dict:
    """Split an external run by source folder, detected quality level and face-detector path, to see where it works and where it does not.
    rows: the per-video CSV written by evaluate_external.py. Scores are the calibrated scores; low/high are the band edges."""
    R = rows.copy()
    counts = R.groupby(["status", "label"]).size().rename("videos").reset_index()
    ok = R[R.status == "ok"].copy()
    ok["source"] = ok.path.map(lambda p: str(p).replace("\\", "/").split("/")[-2])
    ok["group"] = ok.path.map(group_of)

    def auc_of(d):
        if d.label.nunique() < 2 or (d.label == 0).sum() < min_per_class or (d.label == 1).sum() < min_per_class:
            return (np.nan, np.nan, np.nan)
        r = _auc(d, "score", n_boot, True)
        return r if r is not None else (np.nan, np.nan, np.nan)

    srcs = []
    for name, d in ok.groupby("source"):
        srcs.append({"source": name, "class": "fake" if d.label.iloc[0] == 1 else "real", "videos": len(d), "median_score": float(d.score.median()),
                     "high": float((d.score >= high).mean()), "middle": float(((d.score >= low) & (d.score < high)).mean()), "low": float((d.score < low).mean())})
    fakes = ok[ok.label == 1]
    rv = []
    for name, d in ok[ok.label == 0].groupby("source"):
        a, lo, hi = auc_of(pd.concat([d, fakes]))
        rv.append({"real source": name, "real": len(d), "fake": len(fakes), "auc_vs_all_fakes": a, "ci_low": lo, "ci_high": hi})
    a, lo, hi = auc_of(ok)
    levels = []
    for lv, d in ok.groupby("detected_level"):
        a2, l2, h2 = auc_of(d)
        levels.append({"detected level": lv, "real": int((d.label == 0).sum()), "fake": int((d.label == 1).sum()), "auc": a2, "ci_low": l2, "ci_high": h2})
    ok["path_used"] = np.where(ok.via_fallback > 0.5 * ok.face_found.clip(lower=1), "mostly fallback detector", "mostly direct tracker")
    paths = []
    for name, d in ok.groupby("path_used"):
        a3, l3, h3 = auc_of(d)
        paths.append({"face finding": name, "real": int((d.label == 0).sum()), "fake": int((d.label == 1).sum()), "auc": a3, "ci_low": l3, "ci_high": h3})
    fam = []
    if "flagged" in ok.columns:
        ok["is_flagged"] = ok.flagged.map(lambda v: str(v).strip().lower() == "true")
        for name, d in ok.groupby("is_flagged"):
            a5, l5, h5 = auc_of(d)
            fam.append({"engine familiarity check": "flagged unfamiliar" if name else "not flagged", "real": int((d.label == 0).sum()), "fake": int((d.label == 1).sum()),
                        "auc": a5, "ci_low": l5, "ci_high": h5})
    return {"status": counts, "overall": {"auc": a, "ci_low": lo, "ci_high": hi, "real": int((ok.label == 0).sum()), "fake": int((ok.label == 1).sum())},
            "sources": pd.DataFrame(srcs), "real_vs_fakes": pd.DataFrame(rv), "levels": pd.DataFrame(levels), "face_finding": pd.DataFrame(paths),
            "familiarity": pd.DataFrame(fam)}
