import sys

import numpy as np

sys.path.insert(0, "tests")
from engine.engine import Engine                                                   # noqa: E402
from test_engine_bundle import bundle_dir, make_cache                              # noqa: E402,F401  (fixtures)
from test_multiface import color_faces, two_person_video                           # noqa: E402


def colour_scorer(level, crops):
    """Stand-in model: the red person is 'fake', the blue person is 'real'."""
    r, b = crops[..., 0].mean(axis=(1, 2)), crops[..., 2].mean(axis=(1, 2))
    return np.where(r > b, 0.97, 0.03)


def engine(bundle_dir, multi=color_faces, **kw):  # noqa: F811
    first = lambda f: (color_faces(f) or [None])[0]                               # noqa: E731
    return Engine(bundle_dir, cnn_scorer=colour_scorer, landmark_fn=first, multi_landmark_fn=multi, fallback=False,
                  pulse_fn=lambda p: {"usable": False, "note": "stub"}, cam_fn=lambda lv, c: np.ones((len(c), c.shape[1], c.shape[2])), **kw)


def test_each_person_is_judged_and_the_fake_one_decides(bundle_dir, tmp_path):  # noqa: F811
    v = tmp_path / "two.avi"
    two_person_video(v, third_from=52)
    r = engine(bundle_dir).analyze_faces(str(v), explain=True)
    assert r["status"] == "ok" and r["mode"] == "multi_face" and len(r["faces"]) == 2 and r["faces_seen_briefly"] == 1
    red, blue = r["faces"]
    assert red["band"]["name"] == "high" and blue["band"]["name"] == "low"
    assert r["most_suspicious"] == 1 and r["score"] == red["score"] and r["verdict"] == red["verdict"] == "likely manipulated"
    assert red["face"]["thumbnail"].startswith("data:image/jpeg") and len(red["face"]["frames"]) == 12
    assert len(red["explanation"]["images"]) == 3 and blue["explanation"]["skipped"]                  # heatmaps per person; none for a low score
    assert any("2 people were analysed separately" in w for w in r["warnings"]) and any("not judged" in w for w in r["warnings"])


def test_one_person_gives_the_same_verdict_as_analyze(bundle_dir, tmp_path):  # noqa: F811
    v = tmp_path / "one.avi"
    two_person_video(v)
    first = lambda f: [p for p in [(color_faces(f) or [None])[0]] if p is not None]  # noqa: E731
    e = engine(bundle_dir, multi=first)
    single, multi = e.analyze(str(v), with_pulse=False), e.analyze_faces(str(v))
    face = multi["faces"][0]
    assert len(multi["faces"]) == 1 and not multi["warnings"]
    for k in ("score", "verdict", "threshold", "band", "second_opinion", "reliability", "quality"):
        assert face[k] == single[k], k
    assert face["cues"]["cnn"] == single["cues"]["cnn"]


def test_no_lasting_face_means_no_verdict(bundle_dir, tmp_path):  # noqa: F811
    v = tmp_path / "two.avi"
    two_person_video(v)
    r = engine(bundle_dir, multi=lambda f: []).analyze_faces(str(v))
    assert r["status"] == "abstained" and r["verdict"] is None and r["faces"] == [] and r["faces_seen_briefly"] == 0
    blink = {"n": 0}

    def rare(f):                                                                   # a face found in only 3 of the 12 sampled frames
        blink["n"] += 1
        return color_faces(f)[:1] if blink["n"] <= 3 else []
    r2 = engine(bundle_dir, multi=rare).analyze_faces(str(v))
    assert r2["status"] == "abstained" and r2["faces_seen_briefly"] == 1
