import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from engine.demo_support import DEFAULT_REFERENCE, list_samples, load_reference, sample_path

spec = importlib.util.spec_from_file_location("make_sample_set", Path(__file__).parent.parent / "scripts" / "make_sample_set.py")
mss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mss)


def test_default_reference_is_consistent():
    c = DEFAULT_REFERENCE["compression"]
    assert len(c["labels"]) == len(c["snr"]) == len(c["hr_error"]) == 8 and c["snr"][-1] < c["noise_floor"] + 0.5
    for d in DEFAULT_REFERENCE["datasets"]:
        assert d["ci"][0] < d["auc"] < d["ci"][1] and 0 < d["auc"] <= 1
    assert len(DEFAULT_REFERENCE["tried"]) >= 4


def test_reference_file_overrides_the_default_and_a_broken_file_falls_back(tmp_path):
    assert load_reference(tmp_path) is DEFAULT_REFERENCE                       # no file: the built-in numbers
    (tmp_path / "reference.json").write_text(json.dumps({"note": "mine", "datasets": [], "compression": {}, "tried": []}))
    assert load_reference(tmp_path)["note"] == "mine"
    (tmp_path / "reference.json").write_text("{ not json")
    assert load_reference(tmp_path) is DEFAULT_REFERENCE


def test_sample_listing_order_and_filtering(tmp_path):
    for n in ("b.mp4", "a.mp4", "c.AVI", "notes.txt", "manifest.json"):
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    assert [s["name"] for s in list_samples(tmp_path)] == ["a.mp4", "b.mp4", "c.AVI"]          # videos only, alphabetical without a manifest
    (tmp_path / "manifest.json").write_text(json.dumps([{"name": "c.AVI", "title": "First", "label": "fake", "note": "n"}, {"name": "gone.mp4"}, "junk"]))
    s = list_samples(tmp_path)
    assert [x["name"] for x in s] == ["c.AVI", "a.mp4", "b.mp4"] and s[0]["title"] == "First" and s[0]["label"] == "fake" and s[1]["label"] == "unknown"
    assert s[0]["label_text"] == "" and s[1]["label_text"] == ""                     # absent in an old manifest: the page falls back to the label
    assert list_samples(tmp_path / "missing") == []
    (tmp_path / "manifest.json").write_text("not json")
    assert len(list_samples(tmp_path)) == 3


def test_sample_path_rejects_anything_but_a_plain_video_name(tmp_path):
    (tmp_path / "ok.mp4").write_bytes(b"x")
    (tmp_path / "notes.txt").write_bytes(b"x")
    assert sample_path(tmp_path, "ok.mp4") == tmp_path / "ok.mp4"
    for bad in ("../ok.mp4", "sub/ok.mp4", "..", "", "notes.txt", "C:\\x.mp4", None):
        with pytest.raises(ValueError):
            sample_path(tmp_path, bad)
    with pytest.raises(FileNotFoundError):
        sample_path(tmp_path, "missing.mp4")


def test_pick_samples_chooses_the_planned_mix():
    celeb = pd.DataFrame({"path": [f"c{i}.mp4" for i in range(8)], "label": [0, 0, 0, 1, 1, 1, 1, 0], "status": "ok",
                          "score": [0.1, 0.3, 0.9, 0.95, 0.5, 0.2, 0.7, 0.4]})
    dfd = pd.DataFrame({"path": ["d0.mp4", "d1.mp4", "d2.mp4"], "label": [1, 1, 0], "status": ["ok", "ok", "abstained"], "score": [0.85, 0.3, float("nan")]})
    picks = mss.pick_samples(celeb, dfd)
    by = {p["key"]: p for p in picks}
    assert by["celebdf_real_low"]["path"] == "c0.mp4" and by["celebdf_fake_high"]["path"] == "c3.mp4"
    assert by["celebdf_fake_middle"]["path"] == "c4.mp4" and by["celebdf_real_high"]["path"] == "c2.mp4"
    assert by["dfd_fake_high"]["path"] == "d0.mp4" and by["dfd_no_face"]["path"] == "d2.mp4" and by["dfd_no_face"]["label"] == "real"
    assert len({p["path"] for p in picks}) == len(picks)                      # no clip is picked twice
    only_real = celeb[celeb.label == 0]
    assert all(p["label"] == "real" for p in mss.pick_samples(only_real, dfd.iloc[:0]) if p["key"].startswith("celebdf"))   # missing classes do not crash


def test_describe_outcome_follows_what_the_engine_did():
    d = mss.describe_outcome
    ok = lambda name, primary=None, rel="typical": {"status": "ok", "band": {"name": name, "primary": primary or name}, "reliability": {"level": rel}}   # noqa: E731
    assert "no verdict" in d("real", {"status": "abstained"})
    assert "catches" in d("fake", ok("high")) and "false alarm" in d("real", ok("high"))
    assert "correct" in d("real", ok("low")) and "misses" in d("fake", ok("low"))
    assert "honest-uncertainty" in d("fake", ok("uncertain"))
    conflict = d("real", ok("uncertain", primary="high"))
    assert "disagree" in conflict and "high" in conflict and "false alarm" not in conflict           # the case that looked like a false alarm on paper
    assert "unlike the training videos" in d("fake", ok("high", rel="unfamiliar")) and "reliability is reduced" in d("fake", ok("uncertain", rel="reduced"))


def _mp4v_clip(path, n=12):
    import cv2
    import numpy as np
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 72))       # MPEG-4 part 2: browsers cannot play this
    for i in range(n):
        w.write(np.full((72, 96, 3), 20 + 10 * i, np.uint8))
    w.release()


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
def test_make_preview_gives_a_browser_playable_copy(tmp_path):
    import subprocess
    src = tmp_path / "clip.mp4"
    _mp4v_clip(src)
    made = mss.make_preview(src, tmp_path / "previews")
    assert made is not None and made.exists() and made.suffix in (".webm", ".mp4")
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt", "-of", "csv=p=0", str(made)],
                          capture_output=True, text=True).stdout.strip()
    assert info in ("vp9,yuv420p", "h264,yuv420p")
    assert mss.make_preview(tmp_path / "missing.mp4", tmp_path / "previews") is None


def test_preview_for_prefers_the_preview_copy(tmp_path):
    from engine.demo_support import preview_for
    clip = tmp_path / "a.avi"
    clip.write_bytes(b"x")
    assert preview_for(clip) == clip                                           # no preview yet: the clip itself
    (tmp_path / "previews").mkdir()
    (tmp_path / "previews" / "a.mp4").write_bytes(b"y")
    assert preview_for(clip) == tmp_path / "previews" / "a.mp4"
    (tmp_path / "previews" / "a.webm").write_bytes(b"z")
    assert preview_for(clip) == tmp_path / "previews" / "a.webm"                # WebM is preferred



def test_every_shipped_reference_file_is_well_formed():
    from pathlib import Path
    files = list(Path("models").glob("bundle*/reference.json"))
    for f in files:
        ref = json.loads(f.read_text(encoding="utf-8"))
        assert {"note", "datasets", "compression", "tried"} <= set(ref)
        for d in ref["datasets"]:
            assert 0 < d["auc"] <= 1 and (d["ci"] is None or d["ci"][0] < d["auc"] < d["ci"][1])


def test_sample_set_records_where_each_label_comes_from(tmp_path, monkeypatch):
    import sys
    import cv2
    root = tmp_path / "proj"
    (root / "data").mkdir(parents=True)
    vids = {}
    for n in ("c_real.mp4", "c_fake.mp4", "d_fake.mp4", "clip.mp4", "download.mp4"):
        p = root / "data" / n
        _mp4v_clip(p)
        vids[n] = str(p)
    celeb = pd.DataFrame({"path": [vids["c_real.mp4"], vids["c_fake.mp4"]], "label": [0, 1], "status": "ok", "score": [0.1, 0.9]})
    dfd = pd.DataFrame({"path": [vids["d_fake.mp4"]], "label": [1], "status": ["ok"], "score": [0.95]})
    celeb.to_csv(tmp_path / "celeb.csv", index=False)
    dfd.to_csv(tmp_path / "dfd.csv", index=False)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["x", "--celebdf", str(tmp_path / "celeb.csv"), "--dfd", str(tmp_path / "dfd.csv"), "--ff-root", "missing", "--out", "samples"])
    mss.main()
    m = json.loads((root / "samples" / "manifest.json").read_text(encoding="utf-8"))
    by = {e["name"].split("_", 1)[1].rsplit(".", 1)[0]: e for e in m}
    assert by["celebdf_fake_high"]["label_text"] == "fake (from the Celeb-DF dataset)"
    assert by["own_clip"]["label_text"] == "real (recorded by us)"
    assert by["tiny_clip"]["label_text"].startswith("believed fake") and "not verified" in by["tiny_clip"]["label_text"]


def _webm(tmp_path):
    """A WebM clip like a browser recording (VP9 or VP8, no audio)."""
    import shutil
    import subprocess
    src = tmp_path / "src.mp4"
    _mp4v_clip(src, n=20)
    for codec in ("libvpx-vp9", "libvpx"):
        out = tmp_path / "rec.webm"
        r = subprocess.run([shutil.which("ffmpeg"), "-y", "-v", "error", "-i", str(src), "-c:v", codec, "-an", str(out)], capture_output=True)
        if r.returncode == 0 and out.exists():
            return out
    pytest.skip("this ffmpeg has no WebM encoder")


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
def test_webcam_recording_is_converted_to_readable_h264(tmp_path):
    import subprocess
    import cv2
    from engine.demo_support import transcode_recording
    out = tmp_path / "rec.mp4"
    transcode_recording(_webm(tmp_path), out)
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt,r_frame_rate", "-of", "csv=p=0", str(out)],
                          capture_output=True, text=True).stdout.strip()
    assert info == "h264,yuv420p,30/1"
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 and cap.read()[0]
    cap.release()
    with pytest.raises(RuntimeError, match="could not convert"):
        bad = tmp_path / "bad.webm"
        bad.write_bytes(b"not a video")
        transcode_recording(bad, tmp_path / "bad.mp4")


def test_webcam_conversion_explains_a_missing_ffmpeg(tmp_path, monkeypatch):
    import engine.demo_support as ds
    monkeypatch.setattr(ds.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg is not installed"):
        ds.transcode_recording(tmp_path / "x.webm", tmp_path / "x.mp4")
