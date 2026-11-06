import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, "tests")
from api.app import app, get_engine
from engine.engine import Engine
from test_engine_bundle import bundle_dir, make_cache, make_video  # noqa: F401  (fixtures)


@pytest.fixture()
def client(bundle_dir):  # noqa: F811
    pts = np.array([[100, 70], [220, 190]], float)
    eng = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.9), landmark_fn=lambda f: pts, pulse_fn=lambda p: {"usable": False, "note": "stub"})
    app.dependency_overrides[get_engine] = lambda: eng
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_analyze_endpoint(client, tmp_path):
    v = tmp_path / "v.avi"; make_video(v)
    r = client.post("/analyze", files={"file": ("clip.avi", v.read_bytes(), "video/x-msvideo")})
    j = r.json()
    assert r.status_code == 200 and j["status"] == "ok" and j["verdict"] == "likely manipulated" and "disclaimer" in j


def test_rejects_bad_type_and_serves_page(client):
    r = client.post("/analyze", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    page = client.get("/")
    assert page.status_code == 200 and "Multi-cue deepfake detection" in page.text and client.get("/health").json() == {"ok": True}


def test_unreadable_video_gives_422(client):
    r = client.post("/analyze", files={"file": ("broken.mp4", b"not a video", "video/mp4")})
    assert r.status_code == 422
