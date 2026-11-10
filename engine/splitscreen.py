"""A multi-person test set with known answers: FaceForensics++ test videos placed side by side.

Each composite holds two people. In "real+fake" composites exactly one side is fake, so we know which person the system should flag; in
"real+real" composites nobody is fake, which measures how often several faces raise a false alarm. Every video used is also re-encoded
alone with the same settings, so single and side-by-side results differ only in having two people, not in compression. Composites are
artificial (two separate recordings, a hard seam in the middle); they test detection, linking and per-person scoring, not realism."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .training.feature_analysis import group_bootstrap_auc


def _ffmpeg():
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg is not installed; it is needed to build the side-by-side videos")
    return ff


def _encode(args, out):
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0 or not Path(out).exists() or Path(out).stat().st_size == 0:
        raise RuntimeError(f"ffmpeg failed for {out}: {(r.stderr or '').strip()[-200:]}")


def reencode(src, out, height: int = 480, seconds: float = 10, crf: int = 23) -> None:
    """One video alone, with exactly the settings the composites get (scaled to `height`, H.264 CRF `crf`, 30 fps, no audio)."""
    _encode([_ffmpeg(), "-y", "-v", "error", "-i", str(src), "-t", str(seconds), "-vf", f"scale=-2:{height},setsar=1", "-r", "30",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", str(out)], out)


def compose(left, right, out, height: int = 480, seconds: float = 10, crf: int = 23) -> None:
    """Two videos side by side, both scaled to `height`, cut to the shorter one (at most `seconds`)."""
    fc = (f"[0:v]scale=-2:{height},setsar=1[l];[1:v]scale=-2:{height},setsar=1[r];"
          f"[l][r]hstack=inputs=2:shortest=1,scale=trunc(iw/2)*2:trunc(ih/2)*2")
    _encode([_ffmpeg(), "-y", "-v", "error", "-i", str(left), "-i", str(right), "-t", str(seconds), "-filter_complex", fc, "-r", "30",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", str(out)], out)


def pick_pairs(videos: pd.DataFrame, n_mixed: int = 40, n_control: int = 20, seed: int = 0) -> list[dict]:
    """videos: scan_videos() rows of one split (uid, label, method, group, path). Real+fake pairs cycle through the methods, put the fake
    on the left and right equally often, and never pair a fake with the person group it was made from; real+real pairs use two groups."""
    reals = videos[videos.label == 0].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    fakes = videos[videos.label == 1]
    methods = sorted(fakes.method.unique())
    pools = {m: fakes[fakes.method == m].sample(frac=1.0, random_state=seed).reset_index(drop=True) for m in methods}
    used_real, pairs = 0, []

    def next_real(avoid_groups):
        nonlocal used_real
        for _ in range(len(reals)):
            r = reals.iloc[used_real % len(reals)]
            used_real += 1
            if r.group not in avoid_groups:
                return r
        raise ValueError("not enough real videos from other person groups")

    for k in range(n_mixed):
        m = methods[k % len(methods)]
        pool = pools[m]
        f = pool.iloc[(k // len(methods)) % len(pool)]
        r = next_real({f.group})
        fake_left = k % 2 == 0
        left, right = (f, r) if fake_left else (r, f)
        pairs.append({"kind": "real+fake", "fake_side": "left" if fake_left else "right", "method": m,
                      "left_uid": left.uid, "right_uid": right.uid, "left_label": int(left.label), "right_label": int(right.label),
                      "left_group": str(left.group), "right_group": str(right.group), "left_path": str(left.path), "right_path": str(right.path)})
    for k in range(n_control):
        a = next_real(set())
        b = next_real({a.group})
        pairs.append({"kind": "real+real", "fake_side": None, "method": "none", "left_uid": a.uid, "right_uid": b.uid, "left_label": 0,
                      "right_label": 0, "left_group": str(a.group), "right_group": str(b.group), "left_path": str(a.path), "right_path": str(b.path)})
    return pairs


def side_of(box, width: int) -> str:
    """Which half of a side-by-side video a face box (x0, y0, x1, y1) is in."""
    return "left" if (box[0] + box[2]) / 2.0 < width / 2.0 else "right"


def summarize(faces: pd.DataFrame, composites: pd.DataFrame, singles: pd.DataFrame, n_boot: int = 200) -> dict:
    """faces: one row per judged face in a composite (composite, side, label, group, uid, score, most_suspicious);
    composites: one row per composite (composite, kind, fake_side, n_judged, sides_found, flagged);
    singles: one row per video re-encoded alone (uid, label, group, score, flagged; score NaN when the engine abstained)."""
    out = {"composites": composites.kind.value_counts().to_dict()}
    out["both_people_judged"] = float((composites.sides_found == 2).mean()) if len(composites) else float("nan")
    f = faces.dropna(subset=["score"])
    if f.label.nunique() == 2:
        a, lo, hi = group_bootstrap_auc(f.label.values, f.score.values, f.group.values, n_boot)
        out["face_auc_side_by_side"] = (a, lo, hi)
    s = singles.dropna(subset=["score"])
    s = s[s.uid.isin(set(f.uid))]
    if s.label.nunique() == 2:
        a, lo, hi = group_bootstrap_auc(s.label.values, s.score.values, s.group.values, n_boot)
        out["face_auc_alone"] = (a, lo, hi)
    m = f.merge(singles[["uid", "score"]].rename(columns={"score": "alone"}), on="uid").dropna(subset=["alone"])
    out["score_agreement_spearman"] = float(m.score.rank().corr(m.alone.rank())) if len(m) > 2 else float("nan")
    mixed = composites[(composites.kind == "real+fake") & (composites.sides_found == 2)]
    hit = []
    for c in mixed.itertuples():
        top = faces[(faces.composite == c.composite) & (faces.most_suspicious)]
        if len(top):
            hit.append(top.iloc[0].side == c.fake_side)
    out["fake_person_is_most_suspicious"] = (float(np.mean(hit)) if hit else float("nan"), len(hit))
    for kind in ("real+fake", "real+real"):
        k = composites[composites.kind == kind]
        out[f"flagged_{kind}"] = (float(k.flagged.mean()) if len(k) else float("nan"), len(k))
    r1 = singles[(singles.label == 0) & singles.score.notna()]
    out["flagged_real_alone"] = (float(r1.flagged.mean()) if len(r1) else float("nan"), len(r1))
    return out
