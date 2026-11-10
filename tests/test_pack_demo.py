import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("pack_demo", Path(__file__).parent.parent / "scripts" / "pack_demo.py")
pd_ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pd_)
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def test_freeze_is_split_into_torch_and_the_rest():
    lines = ["torch==2.14.1+cu126", "torchvision==0.29.1+cu126", "numpy==2.3.1", "fastapi==0.162.0", "nvidia-cudnn-cu12==9.1.0",
             "-e git+https://github.com/x/deepfake-engine@abc#egg=deepfake_engine", "mypkg @ file:///C:/x", "# comment", ""]
    torch_pins, rest = pd_.split_freeze(lines)
    assert torch_pins == ["torch==2.14.1", "torchvision==0.29.1"]          # local tag dropped: the CPU or GPU index picks the build
    assert rest == ["numpy==2.3.1", "fastapi==0.162.0"]


def _repo(root: Path):
    def w(rel, data=b"x"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    for f in ("engine/engine.py", "api/app.py", "scripts/run_demo.ps1", "scripts/check_demo.py", "scripts/setup_demo.ps1", "README.md"):
        w(f)
    (root / ".gitignore").write_text("models/\nsamples/\ndata/\ncache/\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"], cwd=root, check=True)
    for f in pd_.REQUIRED + ["models/haarcascade_frontalface_default.xml", "samples/manifest.json", "samples/01_a.mp4",
                             "samples/previews/01_a.webm", "data/big.mp4", "cache/x.npy"]:
        w(f, b"y" * 100)
    w("engine/new_module.py")                                                   # code that was never committed


def test_pack_holds_code_models_and_samples_but_not_data(tmp_path):
    root, out = tmp_path / "proj", tmp_path / "pack"
    _repo(root)
    info = pd_.build_pack(root, out, ["torch==2.14.1+cu126", "numpy==2.3.1"], "3.14.3")
    for f in ["engine/engine.py", "scripts/run_demo.ps1", "models/bundle/cnn_c23.pt", "models/face_landmarker.task",
              "models/haarcascade_frontalface_default.xml", "samples/01_a.mp4", "samples/previews/01_a.webm", "setup_demo.ps1",
              "torch.txt", "requirements.demo.txt", "PYTHON_VERSION.txt", "SETUP.txt"]:
        assert (out / f).exists(), f
    assert not (out / "data").exists() and not (out / "cache").exists()
    assert (out / "torch.txt").read_text().split() == ["torch==2.14.1"] and (out / "PYTHON_VERSION.txt").read_text().strip() == "3.14.3"
    assert info["samples"] and info["untracked_code"] == ["engine/new_module.py"] and not (out / "engine/new_module.py").exists()
    assert "3.14.3" in (out / "SETUP.txt").read_text() and info["missing_optional"] == ["models/bundle/reference.json"]
    pd_.build_pack(root, out, [], "3.14.3")                                     # packing again replaces the old pack cleanly


def test_missing_model_files_stop_the_pack_with_a_clear_message(tmp_path):
    root = tmp_path / "proj"
    _repo(root)
    (root / "models/bundle/cnn_c40.pt").unlink()
    with pytest.raises(SystemExit, match="missing models/bundle/cnn_c40.pt"):
        pd_.build_pack(root, tmp_path / "pack", [], "3.14.3")
