"""Several people in one video: find every face in each sampled frame and link them across frames into one track per person.

The sampled frames are about a second apart, so faces are linked by where they are and how big they are (a face that moves less than
about one face-width between samples and keeps a similar size is taken to be the same person). This is position tracking, not face
recognition: two people who swap places between samples can be confused. Each track is then scored like a single-face video."""
from __future__ import annotations

import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from engine.branches.quality import frame_quality
from engine.preprocess.crops import face_box, sample_indices
from engine.preprocess.face import get_fps


def _center_width(box):
    x0, y0, x1, y1 = box
    return np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0]), float(max(x1 - x0, 1))


def associate(frame_boxes, max_dist: float = 1.0, max_scale: float = 2.0) -> list[list[tuple[int, int]]]:
    """frame_boxes: for each sampled frame, a list of boxes (x0, y0, x1, y1). Returns tracks, each a list of (frame index, box index).
    A face joins the track whose last box is nearest (centre distance in face widths <= max_dist, size ratio <= max_scale); the matching is
    one-to-one per frame (Hungarian). A track may skip frames where its face was missed. Unmatched faces start new tracks."""
    tracks: list[list[tuple[int, int]]] = []
    last: list[tuple[np.ndarray, float]] = []
    for fi, dets in enumerate(frame_boxes):
        if not dets:
            continue
        cw = [_center_width(b) for b in dets]
        matched = set()
        if tracks:
            cost = np.full((len(tracks), len(dets)), 1e6)
            for ti, (tc, tw) in enumerate(last):
                for di, (dc, dw) in enumerate(cw):
                    d = float(np.linalg.norm(tc - dc)) / ((tw + dw) / 2.0)
                    if d <= max_dist and max(tw, dw) / min(tw, dw) <= max_scale:
                        cost[ti, di] = d
            for ti, di in zip(*linear_sum_assignment(cost)):
                if cost[ti, di] < 1e6:
                    tracks[ti].append((fi, di))
                    last[ti] = cw[di]
                    matched.add(di)
        for di in range(len(dets)):
            if di not in matched:
                tracks.append([(fi, di)])
                last.append(cw[di])
    return tracks


def _pts_box(pts):
    x0, y0 = np.min(pts, 0)
    x1, y1 = np.max(pts, 0)
    return float(x0), float(y0), float(x1), float(y1)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def tiles(W: int, H: int, overlap: float = 0.5) -> list[tuple[int, int, int, int]]:
    """Overlapping sub-images (x0, y0, x1, y1) in which faces look bigger to the detector. A wide frame (16:9 or wider, such as two videos
    side by side) becomes square tiles along its width; a tall one square tiles along its height; a 4:3 or squarer frame four overlapping
    quarters (faces 1.67 times bigger)."""
    if W >= 1.6 * H or H >= 1.6 * W:                         # 16:9 and wider (two videos side by side): square tiles
        s = min(W, H)
        long_side = max(W, H)
        step = max(1, int(s * (1 - overlap)))
        starts = list(range(0, long_side - s + 1, step))
        if starts[-1] != long_side - s:
            starts.append(long_side - s)
        return [(x, 0, x + s, H) for x in starts] if W > H else [(0, y, W, y + s) for y in starts]
    tw, th = int(W * 0.6), int(H * 0.6)
    return [(0, 0, tw, th), (W - tw, 0, W, th), (0, H - th, tw, H), (W - tw, H - th, W, H)]


class MultiFaceLandmarks:
    """Find every face in a frame: the landmark model on the whole frame, on overlapping tiles (faces look bigger there), and on a zoomed
    copy of each region a second detector proposes that is still missing. The landmark model must confirm every face, so a false proposal
    is rejected. Duplicates (boxes overlapping by more than `iou`) are merged, keeping the larger box. `found_extra` counts faces that only
    the tiles or the zoomed second chance found."""

    def __init__(self, base_fn, detect_all_fn=None, use_tiles: bool = True, context: float = 2.0, zoom_side: int = 320,
                 iou: float = 0.3, max_faces: int = 5):
        self.base_fn, self.detect_all_fn, self.use_tiles = base_fn, detect_all_fn, use_tiles
        self.context, self.zoom_side, self.iou, self.max_faces = context, zoom_side, iou, max_faces
        self.found_extra = 0

    def _merge(self, cands):
        kept = []
        for pts, extra in sorted(cands, key=lambda c: -np.prod(np.ptp(c[0], 0))):
            b = _pts_box(pts)
            if (b[2] - b[0]) < 8 or (b[3] - b[1]) < 8:
                continue
            if all(_iou(b, _pts_box(k[0])) <= self.iou for k in kept):
                kept.append((pts, extra))
        return kept[:self.max_faces]

    def __call__(self, frame):
        H, W = frame.shape[:2]
        cands = [(np.asarray(p, float), False) for p in (self.base_fn(frame) or [])]
        if self.use_tiles:
            for x0, y0, x1, y1 in tiles(W, H):
                for p in self.base_fn(np.ascontiguousarray(frame[y0:y1, x0:x1])) or []:
                    cands.append((np.asarray(p, float) + np.array([x0, y0], float), True))
        if self.detect_all_fn is not None:
            have = [_pts_box(c[0]) for c in cands]
            for x, y, w, h in self.detect_all_fn(frame) or []:
                if any(_iou((x, y, x + w, y + h), b) > 0.1 for b in have):
                    continue
                side = max(w, h) * self.context
                cx, cy = x + w / 2, y + h / 2
                x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
                crop = frame[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                scale = self.zoom_side / max(crop.shape[:2])
                zoomed = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
                found = [np.asarray(p, float) for p in (self.base_fn(zoomed) or [])]
                if found:                                     # the face nearest the centre of the zoomed copy
                    c = np.array(zoomed.shape[1::-1], float) / 2
                    p = min(found, key=lambda q: float(np.linalg.norm(q.mean(0) - c)))
                    cands.append((p / scale + np.array([x0, y0], float), True))
        kept = self._merge(cands)
        self.found_extra += sum(1 for _, extra in kept if extra)
        return [p for p, _ in kept]


def extract_face_tracks(path: str, k: int = 12, size: int = 224, margin: float = 0.25, multi_landmark_fn=None,
                        max_faces: int = 5, max_dist: float = 1.0):
    """Return (tracks, info). Each track: {"crops" (n, size, size, 3) uint8 RGB, "quals" [...], "frames" [sample positions], "boxes" [...],
    "area" mean face-box share of the frame}; tracks are ordered by how many frames they cover, then by face size (the main person first).
    multi_landmark_fn(frame_bgr) -> list of (N, 2) point arrays; default: MediaPipe with up to max_faces faces."""
    if multi_landmark_fn is None:
        from engine.preprocess.face import FaceROIExtractor
        multi_landmark_fn = FaceROIExtractor(image_mode=True, max_faces=max_faces).all_landmarks
    if not os.path.isfile(path):
        raise FileNotFoundError(f"video file not found: {path} (current folder: {os.getcwd()})")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"the file exists but OpenCV cannot decode it as a video: {path}")
    fps, n = get_fps(cap), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = sample_indices(n, k).tolist() if n > 0 else []
    want_set, per_frame, i, H, W = set(want), [], 0, 0, 0
    while want_set and i <= max(want_set):
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        if i in want_set:
            faces = []
            for pts in multi_landmark_fn(frame) or []:
                x0, y0, x1, y1 = face_box(np.asarray(pts, float), W, H, margin)
                if x1 - x0 >= 16 and y1 - y0 >= 16:
                    native = frame[y0:y1, x0:x1]
                    faces.append({"box": (x0, y0, x1, y1),
                                  "qual": frame_quality(cv2.cvtColor(native, cv2.COLOR_BGR2GRAY), (x1 - x0) * (y1 - y0) / float(W * H)),
                                  "crop": cv2.cvtColor(cv2.resize(native, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)})
            per_frame.append(faces)
        i += 1
    cap.release()
    links = associate([[f["box"] for f in faces] for faces in per_frame], max_dist=max_dist)
    tracks = []
    for link in links:
        items = [per_frame[fi][di] for fi, di in link]
        tracks.append({"crops": np.array([it["crop"] for it in items], dtype=np.uint8), "quals": [it["qual"] for it in items],
                       "frames": [fi for fi, _ in link], "boxes": [it["box"] for it in items],
                       "area": float(np.mean([(b[2] - b[0]) * (b[3] - b[1]) for b in (it["box"] for it in items)]) / max(W * H, 1))})
    tracks.sort(key=lambda t: (-len(t["frames"]), -t["area"]))
    info = {"n_frames": n, "fps": fps, "height": H, "width": W, "sampled": len(per_frame),
            "faces_per_frame": [len(f) for f in per_frame], "tracks": len(tracks)}
    return tracks, info
