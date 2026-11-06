r"""Why does the main face tracker miss so many frames on other datasets?  Compares the old video-mode tracker (frame-to-frame tracking)
with an image-mode tracker (every sampled frame detected on its own) on the same sampled frames. Needs MediaPipe and the face model.
  python scripts/diagnose_tracker.py --list data\Celeb-DF-v2\List_of_testing_videos.txt --per-class 25
  python scripts/diagnose_tracker.py --real data\DFD\original_sequences --fake data\DFD\manipulated_sequences --per-class 25
Nothing is scored or saved except the printout. Each pattern line shows the 12 sampled frames: # = face found, . = missed."""
import argparse

import pandas as pd

from engine.external import scan_dirs, scan_list
from engine.tracker_diagnosis import diagnose, rescue_rate, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", nargs="+", default=None)
    ap.add_argument("--fake", nargs="+", default=None)
    ap.add_argument("--list", default=None, help="Celeb-DF style test list")
    ap.add_argument("--root", default=None)
    ap.add_argument("--per-class", type=int, default=25, help="videos per class to check (random, fixed seed)")
    ap.add_argument("--show", type=int, default=8, help="how many example patterns to print")
    a = ap.parse_args()
    if a.list:
        files, info = scan_list(a.list, a.root, a.per_class)
    elif a.real and a.fake:
        files = scan_dirs(a.real, a.fake, a.per_class)
    else:
        raise SystemExit("give either --list, or both --real and --fake folders")
    from engine.preprocess.face import FaceROIExtractor
    detectors = {"video_mode": FaceROIExtractor().landmarks, "image_mode": FaceROIExtractor(image_mode=True).landmarks}
    print(f"checking {len(files)} videos ({int((files.label == 0).sum())} real, {int((files.label == 1).sum())} fake) ...")
    per_video, patterns = diagnose(files, detectors, 12, log=print)
    pd.set_option("display.width", 200)
    S = summarize(per_video, list(detectors))
    print("\n== share of sampled frames where a face is found ==")
    print(S.round(3).to_string(index=False))
    print(f"\nframes that image mode finds but video mode misses: {rescue_rate(patterns, 'video_mode', 'image_mode'):.0%} of the image-mode hits")
    print("\n== example videos (# found, . missed) ==")
    for r in patterns.head(a.show).itertuples(index=False):
        print(f"video {r.video_mode}   image {r.image_mode}   {str(r.path)[-48:]}")
    print("\nIf video mode misses many frames that image mode finds, the old tracker settings were the problem, not the faces.")


if __name__ == "__main__":
    main()
