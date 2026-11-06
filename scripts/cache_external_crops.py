r"""Cache face crops of an external test set, so models can be scored on it again and again without re-running face tracking.
  python scripts/cache_external_crops.py --name celebdf --list data\Celeb-DF-v2\List_of_testing_videos.txt
  python scripts/cache_external_crops.py --name dfd --real data\DFD\original_sequences --fake data\DFD\manipulated_sequences
Uses the same face tracker, fallback detector and crop settings as the engine. Saved under cache/external_crops/<name>/.
Resumable: if it stops, run the same command again and it continues. Nothing is scored or tuned here."""
import argparse
from pathlib import Path

from engine.external import scan_dirs, scan_list
from engine.training.ext_crops import cache_crops

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k):
        return x


def make_crops_fn(cascade, tracker="image"):
    from engine.preprocess.crops import extract_face_crops
    from engine.preprocess.face import FaceROIExtractor
    from engine.preprocess.fallback import FallbackLandmarks, haar_detector
    base = FaceROIExtractor(image_mode=(tracker == "image")).landmarks
    lm = base
    try:
        lm = FallbackLandmarks(base, haar_detector(cascade_path=cascade))
    except Exception as e:
        print(f"WARNING: fallback face detector unavailable ({type(e).__name__}: {e}); continuing without it")

    def fn(path):
        if hasattr(lm, "used"):
            lm.used = 0
        crops, _, _ = extract_face_crops(path, 12, 224, landmark_fn=lm)
        return crops, int(getattr(lm, "used", 0))
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--real", nargs="+", default=None)
    ap.add_argument("--fake", nargs="+", default=None)
    ap.add_argument("--list", default=None, help="Celeb-DF style test list")
    ap.add_argument("--root", default=None)
    ap.add_argument("--limit", type=int, default=0, help="max videos per class (random, fixed seed); 0 = all")
    ap.add_argument("--out", default="cache/external_crops")
    ap.add_argument("--cascade", default=None)
    ap.add_argument("--tracker", choices=["image", "video"], default="image", help="image: detect each sampled frame on its own (default); video: the older frame-to-frame tracking")
    a = ap.parse_args()
    if a.list:
        files, info = scan_list(a.list, a.root, a.limit)
        print(f"list: {info['listed']} videos listed, {info['missing']} not found on disk")
    elif a.real and a.fake:
        files = scan_dirs(a.real, a.fake, a.limit)
    else:
        raise SystemExit("give either --list, or both --real and --fake folders")
    print(f"{int((files.label == 0).sum())} real and {int((files.label == 1).sum())} fake videos")
    fn = make_crops_fn(a.cascade, a.tracker)
    bar = tqdm(total=len(files), desc="videos")
    df = cache_crops(files, Path(a.out) / a.name, lambda p: (bar.update(1), fn(p))[1], log=lambda *x: None)
    ok = df[df.status == "ok"]
    print(f"\ncached {len(ok)} of {len(df)} videos under {Path(a.out) / a.name}")
    print(f"with at least 4 crops (usable): {int((ok.found >= 4).sum())}; no face: {int((df.status == 'no_face').sum())}; "
          f"failed: {int(df.status.str.startswith('failed').sum())}")
    print(df.groupby("label").found.describe()[["count", "mean", "min"]].round(1).to_string())


if __name__ == "__main__":
    main()
