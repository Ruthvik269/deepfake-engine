import cv2
import numpy as np
import pandas as pd

from engine.tracker_diagnosis import diagnose, read_sampled_frames, rescue_rate, summarize


def make_video(path, n=60):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 4 % 255, np.uint8))
    w.release()


def test_reads_the_frames_the_crop_extractor_would_sample(tmp_path):
    make_video(tmp_path / "a.avi")
    frames = read_sampled_frames(str(tmp_path / "a.avi"), 12)
    assert len(frames) == 12 and frames[0].shape == (48, 64, 3)


def test_alternating_video_mode_tracker_is_exposed_by_an_image_mode_one(tmp_path):
    for n in ("a", "b"):
        make_video(tmp_path / f"{n}.avi")
    calls = {"video": 0}

    def video_mode(frame):                      # state persists across videos, like the real tracker; misses every other frame
        calls["video"] += 1
        return np.zeros((3, 2)) if calls["video"] % 2 == 1 else None

    def image_mode(frame):
        return np.zeros((3, 2))
    files = pd.DataFrame({"path": [str(tmp_path / "a.avi"), str(tmp_path / "b.avi"), str(tmp_path / "missing.avi")], "label": [0, 1, 1]})
    logged = []
    per_video, patterns = diagnose(files, {"video_mode": video_mode, "image_mode": image_mode}, 12, log=logged.append)
    assert len(per_video) == 2 and len(logged) == 1 and "missing.avi" in logged[0]            # an unreadable video is skipped and reported
    assert list(per_video.video_mode_found) == [6, 6] and list(per_video.image_mode_found) == [12, 12]
    assert patterns.video_mode.iloc[0] == "#.#.#.#.#.#." and patterns.image_mode.iloc[0] == "#" * 12
    S = summarize(per_video, ["video_mode", "image_mode"]).set_index("tracker")
    assert S.loc["video_mode", "frames_found"] == 0.5 and S.loc["image_mode", "frames_found"] == 1.0
    assert S.loc["video_mode", "videos_with_4_plus"] == 1.0 and S.loc["video_mode", "videos_with_all"] == 0.0 and S.loc["image_mode", "videos_with_all"] == 1.0
    assert rescue_rate(patterns, "video_mode", "image_mode") == 0.5
    assert np.isnan(rescue_rate(pd.DataFrame({"a": ["..."], "b": ["..."]}), "a", "b"))
