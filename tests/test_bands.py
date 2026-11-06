import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "tests")
from engine.bands import band_occupancy
from engine.bundle import Bundle
from engine.bundle_builder import _bands, build_bundle
from engine.engine import Engine, band_reading, format_report
from test_engine_bundle import bundle_dir, make_cache, make_video  # noqa: F401  (fixtures)


def test_bands_are_built_from_validation_and_reported_on_test(bundle_dir):  # noqa: F811
    b = Bundle.load(bundle_dir)
    for lv in b.levels:
        bd = b.d["bands"][lv]
        assert bd["t_low"] == 0.20 and bd["t_high"] == 0.80
        for cls in ("real", "fake"):
            r = bd["rates_test"][cls]
            assert abs(r["high"] + r["uncertain"] + r["low"] - 1.0) < 1e-9 and r["n"] > 0
        assert bd["rates_test"]["fake"]["high"] >= bd["rates_test"]["real"]["high"]       # the high band favours fakes
        assert bd["rates_test"]["real"]["low"] >= bd["rates_test"]["fake"]["low"]         # the low band favours real videos
    assert b.band("c23", 0.9995 - 1e-4)[0] in ("high", "uncertain", "low")


def test_band_edges_never_cross_even_for_a_weak_cue():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(40), np.ones(40)]
    weak = rng.random(80) * 0.2 + 0.4 + 0.02 * y
    bd = _bands(weak, y, weak, y)
    assert bd["t_low"] <= bd["t_high"]


def test_engine_reports_band_reading_and_report_text(bundle_dir, tmp_path):  # noqa: F811
    v = tmp_path / "v.avi"; make_video(v)
    pts = np.array([[100.0, 70.0], [220.0, 190.0]])
    r = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.97), landmark_fn=lambda f: pts, fallback=False).analyze(str(v), with_pulse=False)
    rd = r["band"]["reading"]
    assert r["band"]["name"] in ("high", "uncertain", "low") and "%" in rd
    assert any(w in rd for w in ("not proof", "weak evidence", "cannot separate"))
    assert r["band"]["edges"]["low"] <= r["band"]["edges"]["high"] and "verdict" in r
    assert "band:" in format_report(r)


def test_band_reading_wording():
    ref = {"rates_test": {"real": {"high": 0.05, "uncertain": 0.28, "low": 0.67, "n": 18}, "fake": {"high": 0.51, "uncertain": 0.38, "low": 0.11, "n": 72}}}
    t = band_reading("high", ref, "c23")
    assert "5% of real and 51% of fake" in t and "18 real, 72 fake" in t and "not proof" in t
    assert "67% of real and 11% of fake" in band_reading("low", ref, "c23")


def test_band_occupancy_on_external_scores():
    df = pd.DataFrame({"label": [0, 0, 0, 0, 1, 1, 1, 1], "score": [0.1, 0.2, 0.5, 0.95, 0.3, 0.6, 0.9, 0.97]})
    t = band_occupancy(df, 0.25, 0.9).set_index("class")
    assert t.loc["real", "low"] == 0.5 and t.loc["real", "high"] == 0.25 and t.loc["fake", "high"] == 0.5 and abs(t.loc["fake"][["high", "uncertain", "low"]].sum() - 1) < 1e-9


def test_small_face_rule_familiarity_and_calibrated_frames(bundle_dir, tmp_path, monkeypatch):  # noqa: F811
    b = Bundle.load(bundle_dir)
    p10 = b.d["crop_px_p10"]["c23"]
    assert b.small_face("c23", p10 - 1) == p10 and b.small_face("c23", p10 + 1) is None and b.small_face("c23", None) is None
    q = {c: 100.0 for c in b.d["quality_cols"]} | {"q_bitrate_kbps": 580.0}
    fam = b.familiarity(q)
    assert fam["nearest_level"] in b.levels and set(fam["z"]) == {"sharpness", "blockiness", "crop_px", "bitrate_kbps", "height", "fps"}
    v = tmp_path / "v.avi"; make_video(v)
    pts = np.array([[100.0, 100.0], [130.0, 130.0]])                                # a 30 px face: box about 45 px, below the training p10
    monkeypatch.setattr(Bundle, "out_of_range", lambda self, q: [])               # isolate the small-face rule
    r = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.7), landmark_fn=lambda f: pts, fallback=False).analyze(str(v), with_pulse=False)
    assert r["reliability"]["level"] == "reduced" and any("enlarged" in x for x in r["reliability"]["reasons"])
    cal = r["cues"]["cnn"]["per_frame_calibrated"]
    assert len(cal) == len(r["cues"]["cnn"]["per_frame"]) and all(0 < c < 1 for c in cal) and r["quality"]["familiarity"]["limit"] > 0
    assert "familiarity check:" in format_report(r)


def _disagreement_setup(bundle_dir, tmp_path, monkeypatch, bands_by_level):
    b = Bundle.load(bundle_dir)
    light, heavy = b.levels[0], b.levels[1]
    v = tmp_path / "v.avi"; make_video(v)
    pts = np.array([[100.0, 70.0], [220.0, 190.0]])
    monkeypatch.setattr(Bundle, "out_of_range", lambda self, q: [])
    monkeypatch.setattr(Bundle, "small_face", lambda self, level, px: None)
    fam = dict(b.familiarity({c: 100.0 for c in b.d["quality_cols"]}))
    scorer = lambda lv, c: np.full(len(c), 0.9 if lv == heavy else 0.4)
    eng = Engine(bundle_dir, cnn_scorer=scorer, landmark_fn=lambda f: pts, fallback=False)
    monkeypatch.setattr(Bundle, "band", lambda self, level, score: (bands_by_level[level], self.d["bands"][level]))
    return b, light, heavy, v, fam, eng


def test_disagreeing_quality_checks_with_the_same_band(bundle_dir, tmp_path, monkeypatch):  # noqa: F811
    b = Bundle.load(bundle_dir)
    bands = {b.levels[0]: "low", b.levels[1]: "low"}
    b, light, heavy, v, fam, eng = _disagreement_setup(bundle_dir, tmp_path, monkeypatch, bands)
    monkeypatch.setattr(Bundle, "detect_level", lambda self, q: (light, 0.99))
    monkeypatch.setattr(Bundle, "familiarity", lambda self, q: dict(fam, nearest_level=heavy))
    r = eng.analyze(str(v), with_pulse=False)
    assert r["reliability"]["level"] == "reduced" and any("disagree" in x for x in r["reliability"]["reasons"])
    assert r["band"]["name"] == "low" and "may not apply" in r["band"]["reading"] and f"Treated as {heavy}-like" in r["band"]["reading"]
    so = r["second_opinion"]
    assert so["level"] == heavy and 0 < so["score"] < 1 and so["band"] == "low"


def test_disagreeing_quality_checks_with_different_bands_report_a_middle_score(bundle_dir, tmp_path, monkeypatch):  # noqa: F811
    b = Bundle.load(bundle_dir)
    bands = {b.levels[0]: "low", b.levels[1]: "uncertain"}
    b, light, heavy, v, fam, eng = _disagreement_setup(bundle_dir, tmp_path, monkeypatch, bands)
    monkeypatch.setattr(Bundle, "detect_level", lambda self, q: (light, 0.99))
    monkeypatch.setattr(Bundle, "familiarity", lambda self, q: dict(fam, nearest_level=heavy))
    r = eng.analyze(str(v), with_pulse=False)
    assert r["band"]["name"] == "uncertain" and r["band"]["primary"] == "low"
    assert "differently depending" in r["band"]["reading"] and "does not commit" in r["band"]["reading"]
    # the reverse direction (classifier heavier than the measurements) is common on ordinary videos and must stay quiet
    monkeypatch.setattr(Bundle, "detect_level", lambda self, q: (heavy, 0.99))
    monkeypatch.setattr(Bundle, "familiarity", lambda self, q: dict(fam, nearest_level=light))
    r2 = eng.analyze(str(v), with_pulse=False)
    assert r2["second_opinion"] is None and not any("disagree" in x for x in r2["reliability"]["reasons"])
    assert r2["band"]["name"] == r2["band"]["primary"]


def test_missing_file_is_reported_as_missing(bundle_dir, tmp_path):  # noqa: F811
    import pytest
    eng = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.zeros(len(c)), landmark_fn=lambda f: None, fallback=False)
    with pytest.raises(FileNotFoundError, match="not found"):
        eng.analyze(str(tmp_path / "nope.mp4"), with_pulse=False)
    bad = tmp_path / "bad.mp4"; bad.write_bytes(b"not a video")
    with pytest.raises(IOError, match="cannot decode"):
        eng.analyze(str(bad), with_pulse=False)


def test_middle_band_exists_by_construction_even_for_a_near_perfect_model():
    y = np.r_[np.zeros(50), np.ones(50)]
    perfect = np.r_[np.full(50, 0.02), np.full(50, 0.98)]
    bd = _bands(perfect, y, perfect, y)
    assert bd["t_low"] < bd["t_high"] and bd["rates_test"]["fake"]["high"] == 1.0 and bd["rates_test"]["real"]["low"] == 1.0
    assert bd["rates_test"]["real"]["uncertain"] == 0.0                         # empty occupancy, but the band itself has width
    assert all(v >= 0 for r in bd["rates_test"].values() for v in (r["high"], r["uncertain"], r["low"]))     # no "-0%"
    import pytest
    with pytest.raises(ValueError):
        _bands(perfect, y, perfect, y, low_p=0.9, high_p=0.5)
