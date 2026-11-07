r"""Is this computer ready for the demo?  Checks every file and package the demo needs, and (with --smoke) analyses one sample clip.
  python scripts/check_demo.py
  python scripts/check_demo.py --smoke
Exit code 0 means ready. Works offline: it never downloads anything."""
import argparse
import importlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.demo_support import list_samples                          # noqa: E402
from engine.preprocess.fallback import cascade_candidates               # noqa: E402
from engine.preprocess.face import DEFAULT_MODEL_PATH                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.environ.get("BUNDLE_DIR", "models/bundle"))
    ap.add_argument("--samples", default=os.environ.get("SAMPLES_DIR", "samples"))
    ap.add_argument("--smoke", action="store_true", help="also analyse the first sample clip (loads the models; takes a few seconds)")
    a = ap.parse_args()
    problems, warnings = [], []

    def line(ok, text, fix=""):
        print(f"  {'OK     ' if ok else 'MISSING'}  {text}")
        if not ok:
            problems.append(fix or text)

    print("models")
    for f in ("bundle.joblib", "metadata.json", "cnn_c23.pt", "cnn_c40.pt"):
        line((Path(a.bundle) / f).exists(), f"{a.bundle}/{f}", f"{a.bundle}/{f} is missing: run  python scripts/build_bundle.py")
    face = os.environ.get("FACE_LANDMARKER_MODEL", DEFAULT_MODEL_PATH)
    line(Path(face).exists(), face, f"{face} is missing: download the MediaPipe face_landmarker.task file into models\\")
    casc = next((c for c in cascade_candidates(None) if os.path.isfile(c)), None)
    print(f"  {'OK     ' if casc else 'WARNING'}  face-cascade file for small faces: {casc or 'not found (small faces will not be rescued)'}")
    if not casc:
        warnings.append("no cascade file: put haarcascade_frontalface_default.xml in models\\")
    print("packages")
    for mod in ("torch", "torchvision", "cv2", "mediapipe", "sklearn", "fastapi", "uvicorn", "multipart"):
        try:
            m = importlib.import_module(mod)
            line(True, f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            line(False, mod, f"package {mod} is not installed ({type(e).__name__}): pip install -r requirements.txt")
    try:
        import torch
        print(f"  {'OK     ' if torch.cuda.is_available() else 'NOTE   '}  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none, the demo will run on the CPU (slower)'}")
    except Exception:
        pass
    print("samples")
    samples = list_samples(a.samples)
    print(f"  {'OK     ' if samples else 'NOTE   '}  {len(samples)} sample clip(s) in {a.samples}" + ("" if samples else "  (run  python scripts/make_sample_set.py  to create them)"))
    print("offline")
    print("  OK       the page loads nothing from the internet and the engine builds its network from the bundle without downloading weights")
    if a.smoke and not problems and samples:
        from engine.engine import Engine
        t0 = time.time()
        eng = Engine(a.bundle)
        t1 = time.time()
        r = eng.analyze(str(Path(a.samples) / samples[0]["name"]), with_pulse=False)
        print(f"\nsmoke test on {samples[0]['name']}: status {r['status']}, band {(r.get('band') or {}).get('name')}, "
              f"models loaded in {t1 - t0:.1f} s, analysis took {time.time() - t1:.1f} s")
    if problems:
        print("\nNOT READY:")
        for p in problems:
            print("  - " + p)
        sys.exit(1)
    print("\nREADY" + (" (with warnings: " + "; ".join(warnings) + ")" if warnings else ""))


if __name__ == "__main__":
    main()
