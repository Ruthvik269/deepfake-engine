r"""Retrain the final models on all downloaded data and re-check everything, one step after another, logging each step.
Before running: download c40 videos too (same --num_videos as c23) and make sure the c23 crops exist.
  python scripts/retrain_all.py --dry-run          # just list the steps
  python scripts/retrain_all.py                    # run all (hours)
  python scripts/retrain_all.py --from-step 4      # resume after a failure
Logs: logs/<step>.log. It stops at the first failing step and tells you how to resume.

Full-data mode (after downloading all FaceForensics++ videos at c23 and c40):
  python scripts/retrain_all.py --full --dry-run
  python scripts/retrain_all.py --full
It extracts crops for the new videos (already cached ones are skipped), trains both levels with the training crops kept on disk
(--memmap), writes the new bundle to models/bundle_v2 so the demo's models/bundle is NOT touched, then scores BOTH the new and the
current bundle on the same full test split, and the new bundle on DeepFakeDetection and Celeb-DF."""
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


def build_full_steps(epochs=6, out="models/bundle_v2", old_bundle="models/bundle", memmap="cache/memmap", tag="full",
                     dfd_real=r"data\DFD\original_sequences", dfd_fake=r"data\DFD\manipulated_sequences",
                     celebdf_list=r"data\Celeb-DF-v2\List_of_testing_videos.txt"):
    """Steps for retraining on the full dataset. The new bundle goes to `out`; the current one (`old_bundle`) is only read, and is scored
    on the same full test split so old and new can be compared fairly."""
    if Path(out).resolve() == Path(old_bundle).resolve():
        raise ValueError(f"the new bundle must not overwrite the demo's bundle ({old_bundle}); choose another --out")
    e = str(epochs)
    return [
        ("extract_c23", ["scripts/extract_frame_features.py", "--compression", "c23"]),
        ("extract_c40", ["scripts/extract_frame_features.py", "--compression", "c40"]),
        ("finetune_c23", ["scripts/finetune_spatial.py", "--epochs", e, "--eval-compression", "c40", "--memmap", memmap]),
        ("finetune_c40", ["scripts/finetune_spatial.py", "--compression", "c40", "--eval-compression", "c23", "--epochs", e, "--memmap", memmap]),
        ("build_bundle", ["scripts/build_bundle.py", "--out", out]),
        ("validate_c23_new", ["scripts/validate_engine.py", "--compression", "c23", "--bundle", out]),
        ("validate_c40_new", ["scripts/validate_engine.py", "--compression", "c40", "--bundle", out]),
        ("validate_c23_old", ["scripts/validate_engine.py", "--compression", "c23", "--bundle", old_bundle]),
        ("validate_c40_old", ["scripts/validate_engine.py", "--compression", "c40", "--bundle", old_bundle]),
        ("external_dfd_new", ["scripts/evaluate_external.py", "--name", f"dfd_{tag}", "--real", dfd_real, "--fake", dfd_fake, "--bundle", out]),
        ("external_celebdf_new", ["scripts/evaluate_external.py", "--name", f"celebdf_{tag}", "--list", celebdf_list, "--bundle", out]),
    ]


def resume_command(argv, step: int) -> str:
    """The command that resumes this exact run (same options, e.g. --full) from `step`."""
    args, skip = [], False
    for x in argv[1:]:
        if skip:
            skip = False
            continue
        if x == "--from-step":
            skip = True
            continue
        if x.startswith("--from-step="):
            continue
        args.append(x)
    return " ".join(["python", "scripts/retrain_all.py"] + args + ["--from-step", str(step)])


def build_arch_steps(arch="efficientnet_b0", out="models/bundle_v3", old_bundle="models/bundle", tag="effb0", batch=32,
                     dfd_real=r"data\DFD\original_sequences", dfd_fake=r"data\DFD\manipulated_sequences",
                     celebdf_list=r"data\Celeb-DF-v2\List_of_testing_videos.txt"):
    """Steps that turn another network into a full engine bundle and test it like the current one: train it at both levels
    (a level whose weights already exist is only re-scored), build the bundle in `out`, validate it on the full FaceForensics++
    test split at both levels and on DeepFakeDetection and Celeb-DF. The demo's bundle is only read."""
    if Path(out).resolve() == Path(old_bundle).resolve():
        raise ValueError(f"the new bundle must not overwrite the demo's bundle ({old_bundle}); choose another --out")
    preds = f"cache/baselines/{arch}_preds"
    b = str(batch)
    return [
        (f"{tag}_c23", ["scripts/baseline_compare.py", "--arch", arch, "--compression", "c23", "--batch", b]),
        (f"{tag}_c40", ["scripts/baseline_compare.py", "--arch", arch, "--compression", "c40", "--batch", b, "--external"]),
        (f"build_bundle_{tag}", ["scripts/build_bundle.py", "--arch", arch, "--weights-dir", "cache/baselines", "--out", out]),
        (f"validate_c23_{tag}", ["scripts/validate_engine.py", "--compression", "c23", "--bundle", out, "--offline-preds", preds]),
        (f"validate_c40_{tag}", ["scripts/validate_engine.py", "--compression", "c40", "--bundle", out, "--offline-preds", preds]),
        (f"external_dfd_{tag}", ["scripts/evaluate_external.py", "--name", f"dfd_{tag}", "--real", dfd_real, "--fake", dfd_fake, "--bundle", out]),
        (f"external_celebdf_{tag}", ["scripts/evaluate_external.py", "--name", f"celebdf_{tag}", "--list", celebdf_list, "--bundle", out]),
    ]


def run(steps, start=1, dry=False, logdir="logs", python=None, argv=None):
    """Runs steps[start-1:], streaming output to the console and logs/<name>.log as it happens. Returns 0, or the failing step's exit code."""
    import os
    python = python or sys.executable
    argv = argv if argv is not None else sys.argv
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}             # without this a step's output is held back until it ends
    Path(logdir).mkdir(exist_ok=True)
    for i, (name, args) in enumerate(steps, 1):
        cmd = [python, "-u"] + args
        print(f"\n=== step {i}/{len(steps)}: {name}\n    {' '.join(cmd)}", flush=True)
        if i < start or dry:
            continue
        t0 = time.time()
        with open(Path(logdir) / f"{name}.log", "w", encoding="utf-8") as log:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
            for line in p.stdout:
                sys.stdout.write(line); sys.stdout.flush(); log.write(line); log.flush()
            code = p.wait()
        mins = (time.time() - t0) / 60
        if code != 0:
            print(f"\nstep {i} ({name}) FAILED with exit code {code} after {mins:.1f} min. See {logdir}/{name}.log. "
                  f"Fix it, then resume with:  {resume_command(argv, i)}", flush=True)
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
    ap.add_argument("--full", action="store_true", help="full-data mode: new bundle in --out, old bundle untouched (see the top of this file)")
    ap.add_argument("--out", default="models/bundle_v2")
    ap.add_argument("--memmap", default="cache/memmap")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--celebdf-list", default=r"data\Celeb-DF-v2\List_of_testing_videos.txt")
    ap.add_argument("--arch", default=None, help="another network (for example efficientnet_b0): train, bundle into --out and test it; see build_arch_steps")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    if a.arch:
        out = a.out if a.out != "models/bundle_v2" else "models/bundle_v3"
        steps = build_arch_steps(a.arch, out, "models/bundle", a.tag if a.tag != "full" else "effb0", a.batch, a.dfd_real, a.dfd_fake, a.celebdf_list)
    elif a.full:
        steps = build_full_steps(a.epochs, a.out, "models/bundle", a.memmap, a.tag, a.dfd_real, a.dfd_fake, a.celebdf_list)
    else:
        steps = build_steps(a.epochs, a.dfd_real, a.dfd_fake, not a.skip_c40_extract, not a.skip_external)
    code = run(steps, a.from_step, a.dry_run)
    if code == 0 and not a.dry_run:
        if a.arch:
            print("\nAll steps finished. Paste the output of:  python scripts/compare_bundles.py"
                  "\nThe demo still uses models/bundle until you decide to switch.")
        elif a.full:
            print("\nAll steps finished. Paste the summaries of: finetune_c23, finetune_c40, build_bundle, the four validate_ steps and the two external_ steps."
                  "\nThe demo still uses models/bundle until you decide to switch.")
        else:
            print("\nAll steps finished. Paste the summaries of: finetune_c23, finetune_c40, build_bundle, validate_c23, validate_c40, external_dfd_v2.")
    sys.exit(code)


if __name__ == "__main__":
    main()
