from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.dfplatter import CITATION, attributes, breakdown, scan_dfplatter


def touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * 2048)


def small_tree(root):
    """The documented layout, with deliberately mixed-case folder names and a multi-face set that must be ignored."""
    for rel in ("Real/HR/female/101.mp4", "Real/HR/female/102.mp4", "Real/HR/male/201.mp4", "Real/LR/female/101.mp4",
                "seta/fsgan/HR/female/101_102.mp4", "seta/FaceShifter/LR/male/201_202.mp4", "seta/faceshifter/hr/female/102_101.mp4",
                "real_SetB/HR/5.mp4", "SetB/HR/fsgan/5_01.mp4", "Real/HR/female/notes.txt"):
        touch(root / rel)


def test_scan_reads_set_a_and_real_videos_only(tmp_path):
    small_tree(tmp_path)
    df = scan_dfplatter(tmp_path)
    assert int((df.label == 0).sum()) == 4 and int((df.label == 1).sum()) == 3          # Set B, real_SetB and the text file are left out
    f = df[df.path.str.endswith("101_102.mp4")].iloc[0]
    assert (f.label, f.set, f.method, f.resolution, f.gender, f.group) == (1, "SetA", "fsgan", "HR", "female", "101")
    posix = df.path.map(lambda p: Path(p).as_posix())                                  # compare paths the same way on Windows and Linux
    r = df[posix.str.endswith("LR/female/101.mp4")].iloc[0]
    assert (r.label, r.set, r.method, r.resolution, r.group) == (0, "real", "real", "LR", "101")   # same group as the fakes built on video 101
    assert set(df[df.label == 1].method) == {"fsgan", "faceshifter"}
    hr = scan_dfplatter(tmp_path, resolutions=("HR",))
    assert set(hr.resolution) == {"HR"} and len(hr) == 5


def test_scan_errors_are_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a folder"):
        scan_dfplatter(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="expected real"):
        scan_dfplatter(tmp_path / "empty")


def test_balanced_sample_spreads_over_method_resolution_and_gender(tmp_path):
    for m in ("faceshifter", "fsgan", "faceswap"):
        for res in ("HR", "LR"):
            for g in ("female", "male"):
                for i in range(5):
                    touch(tmp_path / "SetA" / m / res / g / f"{i}_{i + 50}.mp4")
    for res in ("HR", "LR"):
        for g in ("female", "male"):
            for i in range(5):
                touch(tmp_path / "real" / res / g / f"{i}.mp4")
    df = scan_dfplatter(tmp_path, per_class=12, seed=1)
    fakes, reals = df[df.label == 1], df[df.label == 0]
    assert len(fakes) == 12 and fakes.groupby(["method", "resolution", "gender"]).size().eq(1).all()      # one per stratum
    assert len(reals) == 12 and reals.groupby(["resolution", "gender"]).size().eq(3).all()
    assert df.path.equals(scan_dfplatter(tmp_path, per_class=12, seed=1).path)                             # reproducible


def test_attributes_and_breakdown():
    assert attributes(r"D:\data\DF-Platter\c23\SetA\fsgan\LR\male\7_9.mp4") == {"set": "SetA", "method": "fsgan", "resolution": "LR", "gender": "male"}
    rng = np.random.default_rng(0)
    rows = []
    for res in ("HR", "LR"):
        for g in ("female", "male"):
            for i in range(12):
                rows.append({"path": f"c23/real/{res}/{g}/{i}.mp4", "label": 0, "status": "ok", "score": rng.uniform(0, 0.5)})
                rows.append({"path": f"c23/SetA/fsgan/{res}/{g}/{i}_{i + 1}.mp4", "label": 1, "status": "ok", "score": rng.uniform(0.4, 1)})
    rows.append({"path": "c23/real/LR/male/99.mp4", "label": 0, "status": "abstained", "score": np.nan})
    b = breakdown(pd.DataFrame(rows), n_boot=20)
    assert set(b["by_resolution"]) == {"HR", "LR"} and set(b["by_gender"]) == {"female", "male"} and set(b["by_method"]) == {"fsgan"}
    assert b["by_resolution"]["HR"]["auc"] > 0.8 and b["by_resolution"]["HR"]["real"] == 24
    assert b["abstained"]["LR"] == {"real": "1/25", "fake": "0/24"} and b["abstained"]["HR"] == {"real": "0/24", "fake": "0/24"}
    assert "DF-Platter" in CITATION and "2023" in CITATION


def _zip(path, names):
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, b"video" * 300)


def _load_extract():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("dfx", Path(__file__).parent.parent / "scripts" / "dfplatter_extract.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_extract_plan_picks_a_balanced_sample_and_finds_the_top_folder():
    dfx = _load_extract()
    names = [f"C23/real/{r}/{g}/{i}.mp4" for r in ("HR", "LR") for g in ("female", "male") for i in range(6)]
    names += [f"C23/SetA/{m}/{r}/{g}/{i}_{i + 9}.mp4" for m in ("fsgan", "faceshifter") for r in ("HR", "LR") for g in ("female", "male") for i in range(6)]
    names += ["C23/SetB/HR/fsgan/1_01.mp4", "C23/real_SetB/HR/1.mp4", "C23/readme.txt", "C23/SetA/unknown/HR/male/1_2.mp4"]
    chosen = dfx.plan(names, per_class=8, seed=0)
    assert len(chosen) == 16 and all("SetB" not in n and "unknown" not in n and n.endswith(".mp4") for n in chosen)
    assert sum("/real/" in n for n in chosen) == 8 and sum("/SetA/" in n for n in chosen) == 8
    assert chosen == dfx.plan(names, per_class=8, seed=0)
    assert dfx.top_folder(chosen) == "C23" and dfx.top_folder(["real/HR/female/1.mp4"]) == ""
    assert dfx.plan(["notes.txt"]) == []


def test_extract_writes_only_the_chosen_files(tmp_path, monkeypatch):
    import sys
    dfx = _load_extract()
    names = [f"c23/real/HR/{g}/{i}.mp4" for g in ("female", "male") for i in range(4)] + [f"c23/SetA/fsgan/HR/{g}/{i}_{i + 5}.mp4" for g in ("female", "male") for i in range(4)]
    zp = tmp_path / "c23.zip"
    _zip(zp, names)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--zip", str(zp), "--out", str(out), "--per-class", "3"])
    dfx.main()
    got = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*.mp4"))
    assert len(got) == 6 and all(g.startswith("c23/") for g in got) and (out / "dfplatter_files.txt").exists()
    df = scan_dfplatter(out / "c23")                                                 # the extracted folder is what the evaluation reads
    assert int((df.label == 0).sum()) == 3 and int((df.label == 1).sum()) == 3
