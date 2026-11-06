"""Save a frame with ROI polygons drawn, to check landmark placement by eye.
python scripts/visualize_rois.py clip.mp4 --frame 30 --out roi_check.png"""
import argparse

import cv2
import numpy as np

from engine.preprocess.face import FaceROIExtractor

COLORS = [(0, 255, 0), (255, 128, 0), (0, 128, 255)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--frame", type=int, default=30)
    ap.add_argument("--out", default="roi_check.png")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("could not read that frame")
    ext = FaceROIExtractor()
    lm = ext.landmarks(frame)
    if lm is None:
        raise SystemExit("no face found in that frame")
    for i, name in enumerate(ext.roi_names):
        hull = cv2.convexHull(lm[ext.rois[name]].astype(np.int32))
        cv2.polylines(frame, [hull], True, COLORS[i % 3], 2)
        cv2.putText(frame, name, tuple(hull[0, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[i % 3], 1)
    cv2.imwrite(a.out, frame)
    print("saved", a.out)


if __name__ == "__main__":
    main()
