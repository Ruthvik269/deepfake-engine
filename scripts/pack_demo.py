r"""Pack everything the demo needs into one folder for a backup laptop (copy it to a USB stick).
  python scripts/pack_demo.py                 # makes demo_pack\ (run in the project root with the venv active)
  python scripts/pack_demo.py --zip           # also demo_pack.zip
The pack holds the code (git-tracked files), the files git does not hold (models\bundle, the face model, the cascade file, samples\ with
their previews), your exact package versions (PyTorch kept separate so the other laptop can get its GPU or CPU build) and your Python
version. On the other laptop: see SETUP.txt inside the pack. The sample clips come from datasets whose terms forbid sharing: copy the
pack only to your own team's laptops."""
import argparse
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRED = ["models/bundle/bundle.joblib", "models/bundle/metadata.json", "models/bundle/cnn_c23.pt", "models/bundle/cnn_c40.pt",
            "models/face_landmarker.task"]
OPTIONAL = ["models/haarcascade_frontalface_default.xml", "models/bundle/reference.json"]
TORCH = {"torch", "torchvision", "torchaudio"}

SETUP_TXT = """Backup laptop setup (Windows), about 10-20 minutes, internet needed once for the packages.

1. Copy this whole folder to the laptop, for example to C:\\deepfake-demo, and open PowerShell in it.
2. If `uv --version` does not work, install uv (it installs the right Python automatically):
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   then close and reopen PowerShell in this folder.
3. Run:
     powershell -ExecutionPolicy Bypass -File setup_demo.ps1
   (add -Cpu to force the CPU build of PyTorch). It ends with READY or with what is missing.
4. Start the demo (works offline from now on):
     powershell -ExecutionPolicy Bypass -File scripts\\run_demo.ps1 -Smoke
Python version used on the main laptop: {python}
"""


def split_freeze(lines):
    """pip freeze lines -> (torch pins without local tags such as +cu126, the other pins). Leaves out editable or local installs and
    nvidia-* runtime packages (they come with the GPU build of PyTorch)."""
    torch_pins, rest = [], []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-e ") or " @ " in line:
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if not m:
            continue
        name, version = m.group(1), m.group(2)
        if name.lower().startswith("nvidia-"):
            continue
        if name.lower() in TORCH:
            torch_pins.append(f"{name}=={version.split('+')[0]}")
        else:
            rest.append(line)
    return torch_pins, rest


def tracked_files(root: Path) -> list[str]:
    r = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("git ls-files failed: run this in the project folder (a git repository). " + r.stderr.strip()[:200])
    return [f for f in r.stdout.splitlines() if f.strip()]


def untracked_code(root: Path) -> list[str]:
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        if line.startswith("?? "):
            f = line[3:].strip()
            if f.endswith((".py", ".ps1", ".html", ".md", ".ini", ".toml", ".txt")) and f.split("/")[0] in {"engine", "api", "scripts", "tests"}:
                out.append(f)
    return out


def build_pack(root, out, freeze_lines, python_version: str) -> dict:
    root, out = Path(root), Path(out)
    missing = [p for p in REQUIRED if not (root / p).exists()]
    if missing:
        raise SystemExit("cannot pack: missing " + ", ".join(missing))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    files = tracked_files(root)
    for f in files:
        src = root / f
        if src.is_file():
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / f)
    shutil.copytree(root / "models" / "bundle", out / "models" / "bundle", dirs_exist_ok=True)
    for p in REQUIRED + OPTIONAL:
        if (root / p).exists() and not (out / p).exists():
            (out / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / p, out / p)
    has_samples = (root / "samples").is_dir()
    if has_samples:
        shutil.copytree(root / "samples", out / "samples", dirs_exist_ok=True)
    torch_pins, rest = split_freeze(freeze_lines)
    (out / "torch.txt").write_text("\n".join(torch_pins) + "\n", encoding="utf-8")
    (out / "requirements.demo.txt").write_text("\n".join(rest) + "\n", encoding="utf-8")
    (out / "PYTHON_VERSION.txt").write_text(python_version + "\n", encoding="utf-8")
    (out / "SETUP.txt").write_text(SETUP_TXT.format(python=python_version), encoding="utf-8")
    if (root / "scripts" / "setup_demo.ps1").exists():
        shutil.copy2(root / "scripts" / "setup_demo.ps1", out / "setup_demo.ps1")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return {"files": len(files), "torch": torch_pins, "packages": len(rest), "samples": has_samples, "mb": size / 1e6,
            "missing_optional": [p for p in OPTIONAL if not (root / p).exists()], "untracked_code": untracked_code(root)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo_pack")
    ap.add_argument("--zip", action="store_true")
    a = ap.parse_args()
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    info = build_pack(Path.cwd(), a.out, freeze, platform.python_version())
    print(f"packed {info['files']} code files, models, {'samples' if info['samples'] else 'NO samples (run make_sample_set.py first)'} "
          f"and {info['packages']} pinned packages into {a.out} ({info['mb']:.0f} MB)")
    print("PyTorch pins:", ", ".join(info["torch"]) or "none found (is the venv active?)")
    if info["missing_optional"]:
        print("note, not found (the demo still works):", ", ".join(info["missing_optional"]))
    if info["untracked_code"]:
        print("WARNING: these code files are not in git, so they were NOT packed; commit them and pack again:", ", ".join(info["untracked_code"]))
    if a.zip:
        z = shutil.make_archive(a.out, "zip", a.out)
        print("zip:", z)
    print("Next: copy the folder to the other laptop and follow SETUP.txt inside it.")


if __name__ == "__main__":
    main()
