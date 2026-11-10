"""Helpers for the web demo: the reference numbers shown beside every result, and the local sample clips.
Everything is read from local files, so the demo works with no internet."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path, PurePosixPath, PureWindowsPath

ALLOWED = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Measured results (see README and the paper). A file models/bundle/reference.json replaces this if it exists.
DEFAULT_REFERENCE = {
    "note": "Measured on held-out test videos. The detector was trained on FaceForensics++ only, so the other rows show how it copes with videos made differently.",
    "datasets": [
        {"name": "FaceForensics++ c23 (the kind of video it was trained on)", "auc": 0.980, "ci": [0.970, 0.989], "caught5": 88, "real_high": 0},
        {"name": "FaceForensics++ c40 (heavier compression)", "auc": 0.840, "ci": [0.808, 0.876], "caught5": 30, "real_high": None},
        {"name": "DeepFakeDetection (never seen)", "auc": 0.860, "ci": [0.817, 0.901], "caught5": 48, "real_high": 6},
        {"name": "Celeb-DF v2 (never seen)", "auc": 0.700, "ci": [0.650, 0.758], "caught5": 22, "real_high": 18},
    ],
    "compression": {
        "labels": ["orig.", "0", "4", "8", "12", "15", "18", "23"],
        "snr": [3.48, 3.52, 2.56, 1.35, -0.79, -1.12, -2.05, -3.05],
        "hr_error": [6.46, 5.84, 6.69, 5.99, 7.03, 6.12, 13.19, 17.03],
        "noise_floor": -3.0,
        "caption": "Median pulse signal-to-noise ratio of three clean videos re-encoded with H.264 (CRF 0 is lossless, a higher number is more compression). "
                   "By CRF 23 the pulse is at the noise floor, which is why this system does not use the pulse to decide.",
    },
    "tried": [
        "More training data helped on FaceForensics++ and DeepFakeDetection, but did not clearly help on Celeb-DF.",
        "Training on blurred and recompressed copies made every result worse.",
        "Combining several cues, or choosing the model by video quality, gave no gain over one model.",
        "Frozen general-purpose features (ImageNet and DINOv2 models) reached 0.60 to 0.68 on Celeb-DF.",
        "Training on self-blended fake faces, with no fake videos at all, gave about 0.69 on Celeb-DF.",
    ],
}


def load_reference(bundle_dir) -> dict:
    p = Path(bundle_dir) / "reference.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return DEFAULT_REFERENCE


def _manifest(samples_dir) -> list[dict]:
    p = Path(samples_dir) / "manifest.json"
    if not p.exists():
        return []
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in m if isinstance(e, dict) and e.get("name")] if isinstance(m, list) else []


def list_samples(samples_dir) -> list[dict]:
    """Video files in the folder, in manifest order first, then the rest alphabetically. Each: name, title, label (real / fake / unknown), note."""
    d = Path(samples_dir)
    if not d.is_dir():
        return []
    files = {f.name for f in d.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED}
    out, seen = [], set()
    for e in _manifest(d):
        if e["name"] in files and e["name"] not in seen:
            out.append({"name": e["name"], "title": e.get("title") or e["name"], "label": e.get("label", "unknown"), "note": e.get("note", ""),
                        "label_text": e.get("label_text", "")})
            seen.add(e["name"])
    out += [{"name": n, "title": n, "label": "unknown", "note": "", "label_text": ""} for n in sorted(files - seen)]
    return out


def sample_path(samples_dir, name) -> Path:
    """The file for a sample name. Only plain file names inside the folder are accepted (no paths, no '..')."""
    plain = bool(name) and PurePosixPath(name).name == name and PureWindowsPath(name).name == name      # no separators or drive letters on any system
    if not plain or Path(name).suffix.lower() not in ALLOWED:
        raise ValueError("not a valid sample name")
    p = Path(samples_dir) / name
    if not p.is_file():
        raise FileNotFoundError(name)
    return p


def preview_for(path: Path) -> Path:
    """The browser-friendly preview made by make_sample_set.py (samples/previews/<stem>.webm or .mp4) if there is one, else the clip itself.
    Only the page's video player uses it; the analysis always reads the original clip."""
    for suffix in (".webm", ".mp4"):
        prev = Path(path).parent / "previews" / (Path(path).stem + suffix)
        if prev.is_file():
            return prev
    return Path(path)


def transcode_recording(src, dst, crf: int = 23, fps: int = 30) -> None:
    """Make a browser webcam recording readable and comparable. Browser recordings (WebM) often have no frame count and a varying frame
    rate, which video readers handle badly, so the clip is re-encoded as H.264 at CRF 23 (the setting of the FaceForensics++ c23 training
    videos) with a constant frame rate. Raises RuntimeError with the reason if that is not possible."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg is not installed, so the webcam recording cannot be converted for analysis")
    cmd = [ff, "-y", "-v", "error", "-i", str(src), "-r", str(fps), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
           "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", str(dst)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise RuntimeError("converting the webcam recording took too long")
    if r.returncode != 0 or not Path(dst).exists() or Path(dst).stat().st_size == 0:
        raise RuntimeError("could not convert the webcam recording: " + (r.stderr or "").strip()[-200:])
