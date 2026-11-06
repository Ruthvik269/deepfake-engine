"""FaceForensics++ dataset index with the official, person-grouped splits.

Split files are JSON lists of ID pairs, e.g. [["071", "054"], ...]. Both videos of a
pair are in the same split, and the fakes made from them (071_054, 054_071) too, so
we use the pair as the *group* for GroupKFold. Never split randomly.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ORIG_RE = re.compile(r"^\d{3}$")
FAKE_RE = re.compile(r"^(\d{3})_(\d{3})$")
COMPRESSIONS = ("c0", "c23", "c40", "raw")
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
SPLIT_FILES = {"train": ("train.json",), "val": ("val.json", "validation.json"), "test": ("test.json",)}
COLUMNS = ["path", "uid", "video_id", "method", "label", "split", "group", "compression"]


def load_splits(split_dir) -> tuple[dict[str, str], dict[str, str]]:
    """Return (id -> split, id -> group). Raises if an id lands in two splits."""
    split_dir = Path(split_dir)
    id_split: dict[str, str] = {}
    id_group: dict[str, str] = {}
    for split, names in SPLIT_FILES.items():
        f = next((split_dir / n for n in names if (split_dir / n).exists()), None)
        if f is None:
            found = sorted(p.name for p in split_dir.iterdir()) if split_dir.exists() else "folder missing"
            raise FileNotFoundError(f"no {split} split file ({' or '.join(names)}) in {split_dir}; found: {found}")
        for a, b in json.loads(f.read_text()):
            group = "_".join(sorted((a, b)))
            for vid in (a, b):
                if vid in id_split and id_split[vid] != split:
                    raise ValueError(f"video id {vid} appears in both {id_split[vid]} and {split}")
                id_split[vid], id_group[vid] = split, group
    return id_split, id_group


def scan_videos(root, compression: str = "c23") -> pd.DataFrame:
    """Index the videos that are actually on disk. label: 0 = real, 1 = fake.

    video_id (e.g. 071_054) repeats across manipulation methods; uid = method/video_id is unique."""
    root = Path(root)
    id_split, id_group = load_splits(root / "splits")
    rows, skipped = [], 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
            continue
        rel = p.relative_to(root).parts
        if compression not in rel:
            continue
        if rel[0] == "original_sequences" and "youtube" in rel:
            if not ORIG_RE.match(p.stem):
                continue
            method, label, a, b = "original", 0, p.stem, p.stem
        elif rel[0] == "manipulated_sequences" and len(rel) > 1:
            m = FAKE_RE.match(p.stem)
            if not m:
                continue
            method, label = rel[1], 1
            a, b = m.groups()
        else:
            continue
        if a not in id_split or b not in id_split:
            skipped += 1
            continue
        if id_split[a] != id_split[b]:
            raise ValueError(f"{p.name}: source and target are in different splits")
        rows.append(dict(path=str(p), uid=f"{method}/{p.stem}", video_id=p.stem, method=method, label=label,
                         split=id_split[a], group=id_group[a], compression=compression))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.attrs["skipped"] = skipped
    return df
