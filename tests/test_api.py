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
    eng = Engine(bundle_dir, cnn_scorer=lambda lv, c: np.full(len(c), 0.9), landmark_fn=lambda f: pts, pulse_fn=lambda p: {"usable": False, "note": "stub"},
                 cam_fn=lambda lv, c: np.ones((len(c), c.shape[1], c.shape[2])), multi_landmark_fn=lambda f: [pts])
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


def test_reference_samples_and_sample_analysis(client, tmp_path, monkeypatch):
    import json
    d = tmp_path / "samples"
    d.mkdir()
    v = tmp_path / "v.avi"
    make_video(v)
    (d / "a.avi").write_bytes(v.read_bytes())
    (d / "b.avi").write_bytes(v.read_bytes())
    (d / "notes.txt").write_text("x")
    (d / "manifest.json").write_text(json.dumps([{"name": "b.avi", "title": "Second", "label": "fake", "note": "n"}]))
    monkeypatch.setenv("SAMPLES_DIR", str(d))
    listed = client.get("/api/samples").json()["samples"]
    assert [s["name"] for s in listed] == ["b.avi", "a.avi"] and listed[0]["label"] == "fake" and listed[1]["label"] == "unknown"
    r = client.post("/analyze_sample?name=b.avi&pulse=false")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["sample"]["title"] == "Second"
    assert client.get("/sample/b.avi").status_code == 200
    assert client.get("/sample/missing.avi").status_code == 404
    assert client.get("/sample/notes.txt").status_code in (400, 404)
    assert client.post("/analyze_sample?name=../x.avi").status_code == 400                # no path tricks
    assert client.post("/analyze_sample?name=missing.avi").status_code == 404
    ref = client.get("/api/reference").json()
    assert ref["datasets"][0]["auc"] > 0.9 and len(ref["compression"]["labels"]) == len(ref["compression"]["snr"])
    assert 'id="samplecard"' in client.get("/").text and "http://" not in client.get("/").text and "https://" not in client.get("/").text   # nothing external


def test_sample_route_serves_the_browser_preview_when_there_is_one(client, tmp_path, monkeypatch):
    d = tmp_path / "samples"
    (d / "previews").mkdir(parents=True)
    (d / "a.avi").write_bytes(b"original clip")
    monkeypatch.setenv("SAMPLES_DIR", str(d))
    assert client.get("/sample/a.avi").content == b"original clip"
    (d / "previews" / "a.mp4").write_bytes(b"preview copy")
    r = client.get("/sample/a.avi")
    assert r.content == b"preview copy" and r.headers["content-type"].startswith("video/mp4")
    (d / "previews" / "a.webm").write_bytes(b"webm copy")
    r = client.get("/sample/a.avi")
    assert r.content == b"webm copy" and r.headers["content-type"].startswith("video/webm")
    assert [s["name"] for s in client.get("/api/samples").json()["samples"]] == ["a.avi"]       # previews are not listed as samples


def test_explain_flag_reaches_the_engine(client, tmp_path):
    v = tmp_path / "v.avi"
    make_video(v)
    plain = client.post("/analyze", files={"file": ("clip.avi", v.read_bytes(), "video/x-msvideo")}).json()
    heat = client.post("/analyze?explain=true", files={"file": ("clip.avi", v.read_bytes(), "video/x-msvideo")}).json()
    assert plain["explanation"] is None and len(heat["explanation"]["images"]) == 3


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
def test_webcam_upload_is_converted_analysed_and_cleaned_up(client, tmp_path, monkeypatch):
    import shutil
    import subprocess
    import tempfile
    v = tmp_path / "v.avi"
    make_video(v)
    webm = tmp_path / "rec.webm"
    subprocess.run([shutil.which("ffmpeg"), "-y", "-v", "error", "-i", str(v), "-c:v", "libvpx-vp9", "-an", str(webm)], check=True)
    tmpdir = tmp_path / "t"
    tmpdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmpdir))
    r = client.post("/analyze?webcam=true&explain=true&pulse=false", files={"file": ("webcam.webm", webm.read_bytes(), "video/webm")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["status"] == "ok" and "deleted" in j["recording"]["note"]
    assert list(tmpdir.iterdir()) == []                                              # the recording and its converted copy are both gone
    bad = client.post("/analyze?webcam=true", files={"file": ("webcam.webm", b"not a video", "video/webm")})
    assert bad.status_code == 422 and "convert" in bad.json()["detail"] and list(tmpdir.iterdir()) == []


def test_webcam_card_is_hidden_unless_asked_for(client):
    page = client.get("/").text
    assert 'id="camcard" class="card hidden"' in page and "has('webcam')" in page


def test_faces_option_returns_one_result_per_person(client, tmp_path, monkeypatch):
    import json
    v = tmp_path / "v.avi"
    make_video(v)
    single = client.post("/analyze", files={"file": ("clip.avi", v.read_bytes(), "video/x-msvideo")}).json()
    multi = client.post("/analyze?faces=true&explain=true", files={"file": ("clip.avi", v.read_bytes(), "video/x-msvideo")}).json()
    assert "mode" not in single and multi["mode"] == "multi_face" and len(multi["faces"]) == 1 and multi["most_suspicious"] == 1
    assert multi["faces"][0]["score"] == single["score"] and multi["faces"][0]["face"]["thumbnail"].startswith("data:image/jpeg")
    d = tmp_path / "samples"
    d.mkdir()
    (d / "a.avi").write_bytes(v.read_bytes())
    monkeypatch.setenv("SAMPLES_DIR", str(d))
    r = client.post("/analyze_sample?name=a.avi&faces=true").json()
    assert r["mode"] == "multi_face" and r["sample"]["name"] == "a.avi"


def test_people_view_is_hidden_unless_asked_for(client):
    page = client.get("/").text
    assert '<label id="facesbox" class="hidden">' in page and "has('faces')" in page and 'id="peoplecard" class="card hidden"' in page
