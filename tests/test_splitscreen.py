import shutil
import subprocess

import cv2
import numpy as np
import pandas as pd
import pytest

from engine.splitscreen import compose, pick_pairs, reencode, side_of, summarize


def videos():
    rows = []
    for i in range(12):
        rows.append({"uid": f"original/{i:03d}", "label": 0, "method": "original", "group": f"g{i}", "path": f"r{i}.mp4"})
        for m in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"):
            rows.append({"uid": f"{m}/{i:03d}", "label": 1, "method": m, "group": f"g{i}", "path": f"{m}{i}.mp4"})
    return pd.DataFrame(rows)


def test_pairs_are_balanced_and_never_pair_a_fake_with_its_own_source():
    p = pick_pairs(videos(), n_mixed=8, n_control=4, seed=1)
    mixed, ctrl = [x for x in p if x["kind"] == "real+fake"], [x for x in p if x["kind"] == "real+real"]
    assert len(mixed) == 8 and len(ctrl) == 4
    assert sorted({x["method"] for x in mixed}) == ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    assert [x["fake_side"] for x in mixed].count("left") == 4                                   # fake on each side equally often
    for x in mixed:
        fake = "left" if x["left_label"] == 1 else "right"
        assert fake == x["fake_side"] and x["left_group"] != x["right_group"] and x["left_label"] + x["right_label"] == 1
    assert all(x["left_label"] == x["right_label"] == 0 and x["left_group"] != x["right_group"] for x in ctrl)
    assert p == pick_pairs(videos(), n_mixed=8, n_control=4, seed=1)                            # reproducible


def test_side_of():
    assert side_of((10, 0, 100, 50), 640) == "left" and side_of((400, 0, 500, 50), 640) == "right"


def _clip(path, colour, size=(320, 240), n=40):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    for _ in range(n):
        w.write(np.full((size[1], size[0], 3), colour, np.uint8))
    w.release()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_compose_and_reencode_use_the_same_settings(tmp_path):
    a, b = tmp_path / "a.avi", tmp_path / "b.avi"
    _clip(a, (0, 0, 200))
    _clip(b, (200, 0, 0), size=(640, 360), n=30)                                  # different size and length
    compose(a, b, tmp_path / "c.mp4", height=120, seconds=10)
    reencode(a, tmp_path / "s.mp4", height=120, seconds=10)

    def probe(p):
        return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height,r_frame_rate",
                               "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip()
    assert probe(tmp_path / "c.mp4") == "h264,374,120,30/1"                       # 160 + 213 wide (rounded to even), both 120 high
    assert probe(tmp_path / "s.mp4") == "h264,160,120,30/1"
    cap = cv2.VideoCapture(str(tmp_path / "c.mp4"))
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    ok, frame = cap.read()
    cap.release()
    assert ok and 80 <= n <= 92 and frame[60, 20, 2] > 150 and frame[60, 360, 0] > 150   # cut to the shorter clip (3 s); red left, blue right


def test_summary_counts_hits_false_alarms_and_aucs():
    faces = pd.DataFrame([
        {"composite": "c1", "side": "left", "label": 1, "group": "g1", "uid": "F/1", "score": 0.9, "most_suspicious": True},
        {"composite": "c1", "side": "right", "label": 0, "group": "g2", "uid": "o/2", "score": 0.1, "most_suspicious": False},
        {"composite": "c2", "side": "left", "label": 0, "group": "g3", "uid": "o/3", "score": 0.7, "most_suspicious": True},
        {"composite": "c2", "side": "right", "label": 1, "group": "g4", "uid": "F/4", "score": 0.6, "most_suspicious": False},
        {"composite": "c3", "side": "left", "label": 0, "group": "g5", "uid": "o/5", "score": 0.2, "most_suspicious": True},
        {"composite": "c3", "side": "right", "label": 0, "group": "g6", "uid": "o/6", "score": 0.15, "most_suspicious": False}])
    comps = pd.DataFrame([
        {"composite": "c1", "kind": "real+fake", "fake_side": "left", "n_judged": 2, "sides_found": 2, "flagged": True},
        {"composite": "c2", "kind": "real+fake", "fake_side": "right", "n_judged": 2, "sides_found": 2, "flagged": False},
        {"composite": "c3", "kind": "real+real", "fake_side": None, "n_judged": 2, "sides_found": 2, "flagged": False}])
    singles = pd.DataFrame([{"uid": u, "label": int(u.startswith("F")), "group": f"g{u[-1]}", "score": s, "flagged": s > 0.72}
                            for u, s in (("F/1", 0.95), ("o/2", 0.05), ("o/3", 0.3), ("F/4", 0.8), ("o/5", 0.1), ("o/6", 0.2))])
    s = summarize(faces, comps, singles, n_boot=20)
    assert s["composites"] == {"real+fake": 2, "real+real": 1} and s["both_people_judged"] == 1.0
    assert s["fake_person_is_most_suspicious"] == (0.5, 2)                        # right in c1, wrong in c2
    assert s["flagged_real+fake"] == (0.5, 2) and s["flagged_real+real"] == (0.0, 1) and s["flagged_real_alone"][1] == 4
    assert "face_auc_side_by_side" in s and s["face_auc_alone"][0] == 1.0 and -1 <= s["score_agreement_spearman"] <= 1
