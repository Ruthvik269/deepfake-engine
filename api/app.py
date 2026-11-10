"""Web demo.  uvicorn api.app:app --port 8000   then open http://127.0.0.1:8000   (or run scripts\\run_demo.ps1)
Environment: BUNDLE_DIR (default models/bundle), SAMPLES_DIR (default samples), MAX_MB (default 200), DEMO_WARMUP=1 loads the models at start-up.
Everything runs on this computer; nothing is downloaded or sent anywhere."""
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from engine.demo_support import ALLOWED, list_samples, load_reference, preview_for, sample_path, transcode_recording

_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from engine.engine import Engine
        _engine = Engine(os.environ.get("BUNDLE_DIR", "models/bundle"))
    return _engine


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("DEMO_WARMUP") == "1":                   # load the models in the background so the first analysis is not slow
        threading.Thread(target=get_engine, daemon=True).start()
    yield


app = FastAPI(title="Multi-cue deepfake detection demo", lifespan=lifespan)


def samples_dir() -> str:
    return os.environ.get("SAMPLES_DIR", "samples")


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/reference")
def reference():
    return load_reference(os.environ.get("BUNDLE_DIR", "models/bundle"))


@app.get("/api/samples")
def samples():
    return {"samples": list_samples(samples_dir())}


def _sample_or_error(name: str) -> Path:
    try:
        return sample_path(samples_dir(), name)
    except ValueError:
        raise HTTPException(400, "not a valid sample name")
    except FileNotFoundError:
        raise HTTPException(404, f"sample {name!r} not found")


@app.get("/sample/{name}")
def sample_file(name: str):
    f = preview_for(_sample_or_error(name))
    return FileResponse(f, media_type="video/webm" if f.suffix.lower() == ".webm" else "video/mp4")


@app.post("/analyze_sample")
def analyze_sample(name: str, pulse: bool = False, explain: bool = False, faces: bool = False, engine=Depends(get_engine)):
    path = _sample_or_error(name)
    try:
        result = engine.analyze_faces(str(path), explain=explain) if faces else engine.analyze(str(path), with_pulse=pulse, explain=explain)
    except IOError as e:
        raise HTTPException(422, f"could not read this video: {e}")
    result["sample"] = next((x for x in list_samples(samples_dir()) if x["name"] == name), None)
    return result


@app.post("/analyze")
def analyze(file: UploadFile = File(...), pulse: bool = True, explain: bool = False, webcam: bool = False, faces: bool = False,
            engine=Depends(get_engine)):
    """webcam=true: a recording made in the page; it is converted to H.264 (CRF 23, constant frame rate) first, and both files are deleted afterwards."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"unsupported file type {suffix!r}; use one of {sorted(ALLOWED)}")
    limit = int(os.environ.get("MAX_MB", "200")) * 1024 * 1024
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        size = 0
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"file larger than {limit // (1024 * 1024)} MB")
            tmp.write(chunk)
        tmp.close()
        path = tmp.name
        if webcam:
            path = tmp.name + ".mp4"
            try:
                transcode_recording(tmp.name, path)
            except RuntimeError as e:
                raise HTTPException(422, str(e))
        try:
            result = engine.analyze_faces(path, explain=explain) if faces else engine.analyze(path, with_pulse=pulse, explain=explain)
        except IOError as e:
            raise HTTPException(422, f"could not read this video: {e}")
        if webcam:
            result["recording"] = {"note": "Recorded on this laptop just now and deleted after the analysis."}
        return result
    finally:
        tmp.close()
        os.unlink(tmp.name)
        Path(tmp.name + ".mp4").unlink(missing_ok=True)
