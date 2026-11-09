r"""Build the demo's sample clips from results you already have, so the demo shows a planned mix of outcomes.
  python scripts/make_sample_set.py                 # copy the clips into samples\ and write samples\manifest.json
  python scripts/make_sample_set.py --verify        # also run the engine on each clip and write samples\rehearsal.txt (what will happen on stage)
Picks from the Celeb-DF and DeepFakeDetection result files (a confident real clip, a caught fake, an uncertain fake, a false alarm, a clip with
no usable face), plus easy FaceForensics++ examples and your own clips if present. Titles are neutral; the known label and a note appear after the
analysis. The clips stay on this computer: the datasets' terms forbid sharing them, and samples\ is ignored by git."""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd


def _row(df, how):
    if df.empty:
        return None
    if how == "min":
        return df.nsmallest(1, "score").iloc[0]
    if how == "max":
        return df.nlargest(1, "score").iloc[0]
    return df.iloc[(df.score - 0.5).abs().argsort().to_numpy()[:1]].iloc[0]       # nearest the middle


def make_preview(src: Path, previews_dir: Path, seconds: int = 20) -> Path | None:
    """A copy every browser can play, for the page's video player only (the analysis always uses the original, so results are unchanged).
    Tries VP9 WebM first (plays in Chrome, Edge, Firefox and open-source builds), then H.264 MP4. Returns the file made, or None."""
    ff = shutil.which("ffmpeg")
    if not ff or not Path(src).exists():
        return None
    previews_dir.mkdir(parents=True, exist_ok=True)
    common = [ff, "-y", "-v", "error", "-i", str(src), "-t", str(seconds), "-vf", "scale=-2:'min(480,ih)'", "-pix_fmt", "yuv420p", "-an"]
    tries = ((".webm", ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1", "-b:v", "0", "-crf", "36"]),
             (".mp4", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart"]))
    for suffix, codec in tries:
        dst = previews_dir / (Path(src).stem + suffix)
        r = subprocess.run(common + codec + [str(dst)], capture_output=True)
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return dst
        dst.unlink(missing_ok=True)
    return None


def describe_outcome(label: str, r: dict) -> str:
    """A note that says what the engine actually did with a clip, so the presenter is never surprised (the known label is real / fake)."""
    if r.get("status") != "ok":
        return "No usable face is found, so the system gives no verdict instead of guessing."
    band = r.get("band") or {}
    name, primary = band.get("name"), band.get("primary")
    if name == "uncertain" and primary in ("high", "low"):
        s = (f"The system's two readings of the video quality disagree (one gives a {primary} score), so it says Middle score instead of making a risky call.")
    elif name == "uncertain":
        s = "The system is unsure: a middle score. This is the honest-uncertainty case."
    elif name == "high":
        s = "A fake the system catches: a high score." if label == "fake" else "A real video the system wrongly flags: a false alarm."
    elif name == "low":
        s = "The system rates it as likely genuine, which is correct." if label == "real" else "A fake the system misses: a low score."
    else:
        s = ""
    rel = (r.get("reliability") or {}).get("level")
    if rel == "unfamiliar":
        s += " It also warns that the video looks unlike the training videos."
    elif rel == "reduced":
        s += " It also warns that the reliability is reduced (for example a small face or low quality)."
    return s.strip()


def pick_samples(celeb: pd.DataFrame, dfd: pd.DataFrame) -> list[dict]:
    """celeb, dfd: rows of an evaluate_external result file (path, label, status, score). Returns the clips to show, in a good order."""
    out = []

    def add(r, key, label, note, source):
        if r is not None and str(r.path) not in {o["path"] for o in out}:
            out.append({"path": str(r.path), "key": key, "label": label, "note": note, "source": source})

    ok = celeb[celeb.status == "ok"]
    real, fake = ok[ok.label == 0], ok[ok.label == 1]
    add(_row(real, "min"), "celebdf_real_low", "real", "The system rates it as likely genuine, which is correct.", "Celeb-DF")
    add(_row(fake, "max"), "celebdf_fake_high", "fake", "A fake the system catches: a high score.", "Celeb-DF")
    add(_row(fake, "mid"), "celebdf_fake_middle", "fake", "A fake the system is unsure about: a middle score. This is the honest-uncertainty case.", "Celeb-DF")
    add(_row(real, "max"), "celebdf_real_high", "real", "A real video the system wrongly flags: a false alarm.", "Celeb-DF")
    d_ok = dfd[dfd.status == "ok"]
    add(_row(d_ok[d_ok.label == 1], "max"), "dfd_fake_high", "fake", "A DeepFakeDetection fake the system catches.", "DeepFakeDetection")
    ab = dfd[dfd.status != "ok"]
    if len(ab):
        first = ab.iloc[0]
        add(first, "dfd_no_face", "fake" if int(first.label) == 1 else "real",
            "No usable face is found, so the system gives no verdict instead of guessing.", "DeepFakeDetection")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--celebdf", default="cache/external/celebdf_v3.csv")
    ap.add_argument("--dfd", default="cache/external/dfd_v3.csv")
    ap.add_argument("--ff-root", default="data/FaceForensics")
    ap.add_argument("--ff-compression", default="c23")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--bundle", default="models/bundle")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    celeb, dfd = pd.read_csv(a.celebdf), pd.read_csv(a.dfd)
    picks = pick_samples(celeb, dfd)
    try:                                                                 # easy in-domain examples from the FaceForensics++ test split
        from engine.data.faceforensics import scan_videos
        df = scan_videos(a.ff_root, a.ff_compression)
        test = df[df.split == "test"].sort_values("uid")
        for key, label, sub, note in (("ff_real", "real", test[test.label == 0], "A real video from the training dataset's own family."),
                                      ("ff_fake", "fake", test[(test.label == 1) & (test.method == "Deepfakes")], "A Deepfakes fake from the dataset the system was trained on.")):
            if len(sub):
                picks.append({"path": str(sub.iloc[0].path), "key": key, "label": label, "note": note, "source": "FaceForensics++"})
    except Exception as e:
        print(f"FaceForensics++ examples skipped ({type(e).__name__}: {str(e)[:80]})")
    for path, key, label, note, src, ltext in (("data/clip.mp4", "own_clip", "real", "A short clip recorded with a webcam (real).", "own clip", "real (recorded by us)"),
                                               ("data/download.mp4", "tiny_clip", "fake", "A tiny, low-quality clip believed to be fake. Small faces make the system less reliable.",
                                                "own clip", "believed fake (from the internet; not verified)")):
        if Path(path).exists():
            picks.append({"path": path, "key": key, "label": label, "note": note, "source": src, "label_text": ltext})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, p in enumerate(picks, 1):
        src = Path(p["path"])
        if not src.exists():
            print(f"skipped {src} (not found)")
            continue
        name = f"{i:02d}_{p['key']}{src.suffix.lower()}"
        shutil.copy(src, out / name)
        manifest.append({"name": name, "title": f"Sample {i} ({p['source']})", "label": p["label"], "note": p["note"],
                         "label_text": p.get("label_text") or f"{p['label']} (from the {p['source']} dataset)"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(manifest)} sample clips written to {out}")
    made = sum(make_preview(out / m["name"], out / "previews") is not None for m in manifest)
    print(f"browser previews: {made} of {len(manifest)} made in {out / 'previews'}" +
          ("" if made == len(manifest) else "  (without ffmpeg some clips may not play in the page; the analysis is not affected)"))
    if a.verify:
        from engine.engine import Engine
        eng, lines = Engine(a.bundle), []
        for m in manifest:
            t0 = time.time()
            r = eng.analyze(str(out / m["name"]), with_pulse=False)
            m["note"] = describe_outcome(m["label"], r)                       # the note follows what the engine really did
            lines.append(f"{m['name']:34s} known {m['label']:7s} -> status {r['status']:9s} band {str((r.get('band') or {}).get('name')):9s} "
                         f"score {('%.2f' % r['score']) if r.get('score') is not None else 'n/a':5s} reliability {r['reliability']['level']:10s} {time.time() - t0:4.1f} s")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        (out / "rehearsal.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        print(f"\nsaved to {out / 'rehearsal.txt'}")


if __name__ == "__main__":
    main()
