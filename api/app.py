"""Web demo.  uvicorn api.app:app --port 8000   then open http://127.0.0.1:8000
Environment: BUNDLE_DIR (default models/bundle), MAX_MB (default 200)."""
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

ALLOWED = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
app = FastAPI(title="Multi-cue deepfake detection demo")
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from engine.engine import Engine
        _engine = Engine(os.environ.get("BUNDLE_DIR", "models/bundle"))
    return _engine


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/analyze")
def analyze(file: UploadFile = File(...), pulse: bool = True, engine=Depends(get_engine)):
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
        try:
            return engine.analyze(tmp.name, with_pulse=pulse)
        except IOError as e:
            raise HTTPException(422, f"could not read this video: {e}")
    finally:
        tmp.close()
        os.unlink(tmp.name)
