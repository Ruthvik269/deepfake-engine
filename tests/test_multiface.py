import cv2
import numpy as np
import pytest

from engine.preprocess.crops import extract_face_crops
from engine.preprocess.multiface import associate, extract_face_tracks


def box(cx, cy, w):
    return (cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2)


def as_sets(tracks):
    return sorted(tuple(t) for t in tracks)


def test_two_still_faces_make_two_tracks():
    frames = [[box(100, 100, 60), box(300, 100, 60)] for _ in range(12)]
    t = associate(frames)
    assert len(t) == 2 and all(len(x) == 12 for x in t) and {d for _, d in t[0]} == {0} and {d for _, d in t[1]} == {1}


def test_moving_faces_and_detector_order_changes_keep_identity():
    frames = []
    for i in range(12):
        a, b = box(100 + 8 * i, 100, 60), box(300 - 8 * i, 110, 64)
        frames.append([a, b] if i % 2 == 0 else [b, a])                      # the detector lists them in a different order
    t = associate(frames)
    assert len(t) == 2
    for tr in t:
        xs = [frames[fi][di][0] for fi, di in tr]
        assert all(abs(xs[j + 1] - xs[j]) < 20 for j in range(len(xs) - 1))  # each track follows one face smoothly


def test_missed_frames_newcomers_jumps_and_size_jumps():
    frames = [[box(100, 100, 60)] for _ in range(12)]
    frames[3] = []
    frames[4] = []                                                            # missed twice, then found again nearby
    for i in range(6, 12):
        frames[i].append(box(400, 120, 50))                                   # a second person appears halfway
    t = associate(frames)
    assert len(t) == 2 and len(t[0]) == 10 and [fi for fi, _ in t[1]] == list(range(6, 12))
    far = [[box(100, 100, 60)]] * 3 + [[box(600, 100, 60)]] * 3                # jumps ten face-widths: not the same face
    assert len(associate(far)) == 2
    grow = [[box(100, 100, 40)]] * 3 + [[box(100, 100, 140)]] * 3             # size jumps 3.5x: not the same face
    assert len(associate(grow)) == 2
    assert associate([[] for _ in range(5)]) == []


def test_close_faces_are_matched_one_to_one():
    frames = [[box(100, 100, 60), box(170, 100, 60)], [box(110, 100, 60), box(175, 100, 60)], [box(115, 100, 60), box(185, 100, 60)]]
    t = associate(frames)
    assert len(t) == 2 and all(len(x) == 3 for x in t)
    assert as_sets(t) == [((0, 0), (1, 0), (2, 0)), ((0, 1), (1, 1), (2, 1))]


def two_person_video(path, n=60, third_from=None):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for i in range(n):
        f = np.full((240, 320, 3), 60, np.uint8)
        f[80:160, 30 + i // 10:110 + i // 10] = (0, 0, 230)                  # red square (BGR), drifting right
        f[90:170, 200:280] = (230, 0, 0)                                      # blue square
        if third_from is not None and i >= third_from:
            f[10:50, 140:180] = (0, 230, 0)                                   # a small green square near the end
        w.write(f)
    w.release()


def color_faces(frame):
    out = []
    for ch in (2, 0, 1):                                                      # red, blue, green squares stand in for faces
        m = (frame[:, :, ch] > 150) & (frame.sum(2) < 400)
        ys, xs = np.nonzero(m)
        if len(xs) > 50:
            out.append(np.array([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.min(), ys.max()], [xs.max(), ys.max()]], float))
    return out


def test_extract_tracks_from_a_two_person_video(tmp_path):
    v = tmp_path / "two.avi"
    two_person_video(v, third_from=52)
    tracks, info = extract_face_tracks(str(v), multi_landmark_fn=color_faces)
    assert info["sampled"] == 12 and len(tracks) == 3
    red, blue, green = tracks[0], tracks[1], tracks[2]
    assert len(red["frames"]) == 12 and len(blue["frames"]) == 12 and len(green["frames"]) < 4           # the short track is last
    assert red["crops"].shape == (12, 224, 224, 3)
    assert red["crops"][..., 0].mean() > red["crops"][..., 2].mean() and blue["crops"][..., 2].mean() > blue["crops"][..., 0].mean()


def test_one_face_gives_exactly_the_old_crops(tmp_path):
    v = tmp_path / "one.avi"
    two_person_video(v)
    first = lambda f: (color_faces(f) or [None])[0]                           # noqa: E731
    old, _, _ = extract_face_crops(str(v), landmark_fn=first)
    tracks, _ = extract_face_tracks(str(v), multi_landmark_fn=lambda f: [p for p in [first(f)] if p is not None])
    assert len(tracks) == 1 and np.array_equal(tracks[0]["crops"], old)


def test_face_extractor_default_still_finds_one_face():
    pytest.importorskip("mediapipe")
    import os
    from engine.preprocess.face import DEFAULT_MODEL_PATH, FaceROIExtractor
    if not os.path.exists(os.environ.get("FACE_LANDMARKER_MODEL", DEFAULT_MODEL_PATH)):
        pytest.skip("face_landmarker.task not available")
    blank = np.zeros((240, 320, 3), np.uint8)
    with FaceROIExtractor(image_mode=True) as one, FaceROIExtractor(image_mode=True, max_faces=5) as many:   # closed here, not at exit
        assert one.max_faces == 1 and many.max_faces == 5
        assert one.landmarks(blank) is None and many.all_landmarks(blank) == []
    assert one.mesh is None and many.mesh is None
    one.close()                                                               # closing twice is harmless


from engine.preprocess.multiface import MultiFaceLandmarks, tiles   # noqa: E402


def picky(min_share=0.15, max_width=None):
    """Stand-in detector that, like MediaPipe, misses faces that are small relative to the image (or images that are too large)."""
    def fn(img):
        if max_width and img.shape[1] > max_width:
            return []
        return [p for p in color_faces(img) if (p[:, 0].max() - p[:, 0].min()) >= min_share * img.shape[1]]
    return fn


def wide_frame():
    f = np.full((480, 1600, 3), 60, np.uint8)
    f[180:300, 300:420] = (0, 0, 230)                                         # red face, 120 px in a 1600 px frame (7.5%)
    f[200:320, 1150:1270] = (230, 0, 0)                                       # blue face
    return f


def test_tiles_cover_wide_tall_and_ordinary_frames():
    t = tiles(1600, 480)
    assert len(t) == 6 and all(x1 - x0 == 480 and y1 - y0 == 480 for x0, y0, x1, y1 in t) and t[0][0] == 0 and t[-1][2] == 1600
    assert len(tiles(480, 1600)) == 6 and all(x1 - x0 == 480 for x0, y0, x1, y1 in tiles(480, 1600))
    assert tiles(1280, 720) == [(0, 0, 720, 720), (360, 0, 1080, 720), (560, 0, 1280, 720)]   # 16:9: square tiles
    q = tiles(640, 480)                                                                       # 4:3: four quarters
    assert len(q) == 4 and q[0] == (0, 0, 384, 288) and q[-1] == (256, 192, 640, 480)


def test_tiles_find_small_faces_the_whole_frame_misses():
    base = picky()
    assert base(wide_frame()) == []                                           # the failure seen in the side-by-side test
    m = MultiFaceLandmarks(base)
    faces = m(wide_frame())
    boxes = sorted((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in faces)
    assert len(faces) == 2 and m.found_extra == 2                              # found in several tiles, kept once each
    assert np.allclose(boxes[0], (300, 180, 419, 299), atol=2) and np.allclose(boxes[1], (1150, 200, 1269, 319), atol=2)


def test_zoomed_second_chance_and_false_proposals():
    base = picky(min_share=0.0, max_width=400)                                 # only works on small images
    proposals = [(300, 180, 120, 120), (1150, 200, 120, 120), (700, 20, 60, 60)]   # the last one is empty background
    m = MultiFaceLandmarks(base, detect_all_fn=lambda f: proposals, use_tiles=False)
    faces = m(wide_frame())
    assert len(faces) == 2                                                    # the empty proposal is rejected by the landmark model
    centres = sorted(p.mean(0)[0] for p in faces)
    assert abs(centres[0] - 360) < 4 and abs(centres[1] - 1210) < 4


def test_wide_two_person_video_gives_two_full_tracks(tmp_path):
    v = tmp_path / "wide.avi"
    w = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1600, 480))
    for i in range(40):
        f = wide_frame()
        w.write(np.roll(f, i, axis=1))                                         # both people drift a little
    w.release()
    assert extract_face_tracks(str(v), multi_landmark_fn=picky())[0] == []     # without the tiles: nobody
    tracks, _ = extract_face_tracks(str(v), multi_landmark_fn=MultiFaceLandmarks(picky()))
    assert len(tracks) == 2 and all(len(t["frames"]) == 12 for t in tracks)
