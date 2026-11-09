import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("retrain_all", Path(__file__).parent.parent / "scripts" / "retrain_all.py")
ra = importlib.util.module_from_spec(spec); spec.loader.exec_module(ra)

sys.path.insert(0, str(Path(__file__).parent))
from engine.training.learning_curve import run_learning_curve  # noqa: E402
from test_learning_curve import make_set  # noqa: E402


def test_steps_and_options():
    s = ra.build_steps()
    names = [n for n, _ in s]
    assert names[0] == "extract_c40_features" and "build_bundle" in names and names.index("finetune_c23") < names.index("build_bundle") < names.index("validate_c23")
    assert names[-3:] == ["external_dfd_v2", "operating_points", "band_report"]
    short = [n for n, _ in ra.build_steps(include_c40_extract=False, include_external=False)]
    assert short[0] == "finetune_c23" and "external_dfd_v2" not in short and len(short) == 5
    assert ["--epochs", "3"] == ra.build_steps(epochs=3)[1][1][1:3]


def test_run_stops_at_the_first_failure_and_logs(tmp_path, capsys):
    steps = [("one", ["-c", "print('hello from one')"]), ("two", ["-c", "import sys; sys.exit(3)"]), ("three", ["-c", "print('never')"])]
    code = ra.run(steps, logdir=str(tmp_path))
    out = capsys.readouterr().out
    assert code == 3 and "FAILED" in out and "--from-step 2" in out and "never" not in out
    assert "hello from one" in (tmp_path / "one.log").read_text() and not (tmp_path / "three.log").exists()
    assert ra.run(steps, start=3, logdir=str(tmp_path)) == 0 and "never" in capsys.readouterr().out         # resume works
    assert ra.run(steps, dry=True, logdir=str(tmp_path)) == 0


def test_learning_curve_reports_each_row_as_it_finishes():
    Xtr, mtr = make_set(20, seed=0); Xva, mva = make_set(8, seed=1); Xte, mte = make_set(10, seed=2)
    seen = []
    run_learning_curve(Xtr, mtr, Xva, mva, Xte, mte, [0.5, 1.0], lambda X, m, a, b: ({"n": m.group.nunique()}, "cpu"),
                       lambda model, X, dev: np.random.default_rng(0).random(len(X)), n_boot=20, log=lambda *a: None, on_row=lambda t: seen.append(len(t)))
    assert seen == [1, 2]


def test_full_mode_never_overwrites_the_demo_bundle_and_compares_old_and_new():
    s = ra.build_full_steps(epochs=4, out="models/bundle_v2", old_bundle="models/bundle")
    names = [n for n, _ in s]
    assert names[:2] == ["extract_c23", "extract_c40"] and names.index("finetune_c40") < names.index("build_bundle") < names.index("validate_c23_new")
    args = dict(s)
    assert ["--out", "models/bundle_v2"] == args["build_bundle"][1:3]
    assert args["validate_c23_new"][-1] == "models/bundle_v2" and args["validate_c23_old"][-1] == "models/bundle"
    assert "--memmap" in args["finetune_c23"] and "--memmap" in args["finetune_c40"] and ["--epochs", "4"] == args["finetune_c23"][1:3]
    assert args["external_celebdf_new"][-1] == "models/bundle_v2" and "--list" in args["external_celebdf_new"]
    assert not any(a == "models/bundle" for n, cmd in s if not n.endswith("_old") for a in cmd)                # only the _old steps read the demo bundle
    import pytest
    with pytest.raises(ValueError, match="must not overwrite"):
        ra.build_full_steps(out="models/bundle", old_bundle="models/bundle")


def test_step_output_is_streamed_while_the_step_is_still_running(tmp_path):
    import threading
    import time
    steps = [("slow", ["-c", "import time; print('first line'); time.sleep(2.0); print('second line')"])]
    t = threading.Thread(target=ra.run, args=(steps,), kwargs={"logdir": str(tmp_path), "argv": ["x"]})
    t.start()
    time.sleep(1.2)
    mid = (tmp_path / "slow.log").read_text() if (tmp_path / "slow.log").exists() else ""
    t.join()
    assert "first line" in mid and "second line" not in mid                    # seen before the step finished
    assert "second line" in (tmp_path / "slow.log").read_text()


def test_resume_hint_keeps_the_original_options(tmp_path, capsys):
    assert ra.resume_command(["scripts/retrain_all.py", "--full", "--from-step", "3"], 5) == "python scripts/retrain_all.py --full --from-step 5"
    assert ra.resume_command(["scripts/retrain_all.py", "--full", "--from-step=3", "--epochs", "4"], 4) == "python scripts/retrain_all.py --full --epochs 4 --from-step 4"
    ra.run([("bad", ["-c", "import sys; sys.exit(2)"])], logdir=str(tmp_path), argv=["scripts/retrain_all.py", "--full"])
    assert "python scripts/retrain_all.py --full --from-step 1" in capsys.readouterr().out     # never a resume that drops --full
