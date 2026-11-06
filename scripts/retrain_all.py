r"""Retrain the final models on all downloaded data and re-check everything, one step after another, logging each step.
Before running: download c40 videos too (same --num_videos as c23) and make sure the c23 crops exist.
  python scripts/retrain_all.py --dry-run          # just list the steps
  python scripts/retrain_all.py                    # run all (hours)
  python scripts/retrain_all.py --from-step 4      # resume after a failure
Logs: logs/<step>.log. It stops at the first failing step and tells you how to resume."""
import argparse
import subprocess
import sys
import time
from pathlib import Path


def build_steps(epochs=6, dfd_real=r"data\DFD\original_sequences", dfd_fake=r"data\DFD\manipulated_sequences",
                include_c40_extract=True, include_external=True):
    steps = []
    if include_c40_extract:
        steps.append(("extract_c40_features", ["scripts/extract_frame_features.py", "--compression", "c40"]))
    steps += [
        ("finetune_c23", ["scripts/finetune_spatial.py", "--epochs", str(epochs), "--eval-compression", "c40"]),
        ("finetune_c40", ["scripts/finetune_spatial.py", "--compression", "c40", "--eval-compression", "c23", "--epochs", str(epochs)]),
        ("build_bundle", ["scripts/build_bundle.py"]),
        ("validate_c23", ["scripts/validate_engine.py", "--compression", "c23"]),
        ("validate_c40", ["scripts/validate_engine.py", "--compression", "c40"]),
    ]
    if include_external:
        steps += [
            ("external_dfd_v2", ["scripts/evaluate_external.py", "--name", "dfd_v2", "--real", dfd_real, "--fake", dfd_fake]),
            ("operating_points", ["scripts/operating_points.py", "--ext", "dfd=cache/external/dfd.csv", "--ext", "dfd_v2=cache/external/dfd_v2.csv"]),
            ("band_report", ["scripts/band_report.py", "--ext", "dfd_v2=cache/external/dfd_v2.csv"]),
        ]
    return steps


def run(steps, start=1, dry=False, logdir="logs", python=None):
    """Runs steps[start-1:], streaming output to the console and logs/<name>.log. Returns 0, or the failing step's exit code."""
    python = python or sys.executable
    Path(logdir).mkdir(exist_ok=True)
    for i, (name, args) in enumerate(steps, 1):
        cmd = [python] + args
        print(f"\n=== step {i}/{len(steps)}: {name}\n    {' '.join(cmd)}", flush=True)
        if i < start or dry:
            continue
        t0 = time.time()
        with open(Path(logdir) / f"{name}.log", "w", encoding="utf-8") as log:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                sys.stdout.write(line); log.write(line)
            code = p.wait()
        mins = (time.time() - t0) / 60
        if code != 0:
            print(f"\nstep {i} ({name}) FAILED with exit code {code} after {mins:.1f} min. See {logdir}/{name}.log. "
                  f"Fix it, then resume with:  python scripts/retrain_all.py --from-step {i}", flush=True)
            return code
        print(f"--- step {i} done in {mins:.1f} min", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--from-step", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-c40-extract", action="store_true", help="the c40 crops and features already exist")
    ap.add_argument("--skip-external", action="store_true")
    ap.add_argument("--dfd-real", default=r"data\DFD\original_sequences")
    ap.add_argument("--dfd-fake", default=r"data\DFD\manipulated_sequences")
    a = ap.parse_args()
    steps = build_steps(a.epochs, a.dfd_real, a.dfd_fake, not a.skip_c40_extract, not a.skip_external)
    code = run(steps, a.from_step, a.dry_run)
    if code == 0 and not a.dry_run:
        print("\nAll steps finished. Paste the summaries of: finetune_c23, finetune_c40, build_bundle, validate_c23, validate_c40, external_dfd_v2.")
    sys.exit(code)


if __name__ == "__main__":
    main()
