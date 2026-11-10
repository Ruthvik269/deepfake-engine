"""Face tracking and skin-ROI colour traces (MediaPipe Face Mesh + OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np

# Landmark index sets (MediaPipe 468/478-point mesh). The ROI is the convex hull
# of the points. VERIFY on your own frames with scripts/visualize_rois.py.
ROI_LANDMARKS: dict[str, list[int]] = {
    "forehead": [10, 67, 69, 104, 108, 109, 151, 337, 299, 297, 338],
    "left_cheek": [116, 117, 118, 100, 126, 209, 49, 203, 205, 187, 123],
    "right_cheek": [345, 346, 347, 329, 355, 429, 279, 423, 425, 411, 352],
}


def get_fps(cap: cv2.VideoCapture, default: float = 30.0) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    return float(fps) if fps and np.isfinite(fps) and fps > 1 else default


def roi_mean_rgb(frame_bgr: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Mean RGB inside the convex hull of pts (N, 2). Returns NaNs if the ROI is empty."""
    H, W = frame_bgr.shape[:2]
    hull = cv2.convexHull(pts.astype(np.int32))
    x, y, w, h = cv2.boundingRect(hull)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return np.full(3, np.nan)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(mask, (hull - np.array([x0, y0])).astype(np.int32), 255)
    if not mask.any():
        return np.full(3, np.nan)
    b, g, r, _ = cv2.mean(frame_bgr[y0:y1, x0:x1], mask)
    return np.array([r, g, b])


DEFAULT_MODEL_PATH = "models/face_landmarker.task"


class FaceROIExtractor:
    """Uses the legacy MediaPipe `solutions` API when present (no model file needed),
    otherwise the newer Tasks API, which needs a face_landmarker.task model file
    (see README for the download link)."""

    def __init__(self, rois: dict[str, list[int]] | None = None, model_path: str | None = None, image_mode: bool = False, max_faces: int = 1):
        import os
        import mediapipe as mp  # imported lazily so signal code works without it

        self.mp = mp
        self.rois = rois or ROI_LANDMARKS
        self.roi_names = list(self.rois)
        self._t_ms = 0
        self.image_mode = image_mode      # True: every frame is detected on its own (for sparse, non-consecutive frames); False: tracks across consecutive frames
        self.max_faces = max(1, int(max_faces))  # 1 (default) keeps the original single-face behaviour exactly
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
        if self.legacy:
            self.mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=image_mode, max_num_faces=self.max_faces, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5,
            )
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = model_path or os.environ.get("FACE_LANDMARKER_MODEL", DEFAULT_MODEL_PATH)
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"{model_path} not found. This MediaPipe version needs the face_landmarker.task "
                    "model file - see README ('Face model') for the download link.")
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.IMAGE if image_mode else vision.RunningMode.VIDEO, num_faces=self.max_faces)
            self.mesh = vision.FaceLandmarker.create_from_options(opts)

    def close(self) -> None:
        """Release the MediaPipe model now. Left to interpreter exit, MediaPipe's clean-up can wait forever on a worker thread
        that is already shutting down, so short-lived extractors (tests, scripts) should be closed or used in a `with` block."""
        mesh, self.mesh = getattr(self, "mesh", None), None
        if mesh is not None:
            mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def all_landmarks(self, frame_bgr: np.ndarray, fps: float = 30.0) -> list[np.ndarray]:
        """Every face found in the frame (up to max_faces), each as (N, 2) pixel points, in the detector's order."""
        H, W = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.legacy:
            res = self.mesh.process(rgb)
            faces = [f.landmark for f in res.multi_face_landmarks] if res.multi_face_landmarks else []
        else:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            if self.image_mode:                               # independent frames: detect each one, no tracking state
                res = self.mesh.detect(img)
            else:                                             # consecutive frames: timestamps must increase
                self._t_ms += max(1, int(round(1000.0 / fps)))
                res = self.mesh.detect_for_video(img, self._t_ms)
            faces = list(res.face_landmarks) if res.face_landmarks else []
        return [np.array([[p.x * W, p.y * H] for p in lm]) for lm in faces]

    def landmarks(self, frame_bgr: np.ndarray, fps: float = 30.0) -> np.ndarray | None:
        """The first face found (with max_faces=1, the only one), as before."""
        faces = self.all_landmarks(frame_bgr, fps)
        return faces[0] if faces else None

    def process_frame(self, frame_bgr: np.ndarray, fps: float = 30.0):
        lm = self.landmarks(frame_bgr, fps)
        if lm is None:
            return np.full((len(self.roi_names), 3), np.nan), None
        out = np.stack([roi_mean_rgb(frame_bgr, lm[self.rois[n]]) for n in self.roi_names])
        return out, lm

    def process_video(self, path: str, max_seconds: float | None = None):
        """Return (traces (T, R, 3), valid (T,), fps). Frames are streamed, not stored."""
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"cannot open video: {path}")
        fps = get_fps(cap)
        limit = int(max_seconds * fps) if max_seconds else None
        traces, valid = [], []
        while limit is None or len(traces) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            t, lm = self.process_frame(frame, fps)
            traces.append(t)
            valid.append(lm is not None)
        cap.release()
        return np.array(traces), np.array(valid), fps
