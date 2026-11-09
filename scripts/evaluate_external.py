r"""Run the packaged engine on an external dataset and report how it holds up (no training, no tuning).
  python scripts/evaluate_external.py --name dfd --real data\DFD\original_sequences --fake data\DFD\manipulated_sequences
Folders are searched recursively.
Celeb-DF: python scripts/evaluate_external.py --name celebdf --list data\\Celeb-DF-v2\\List_of_testing_videos.txt Per-video results are saved to cache/external/<name>.csv.
DF-Platter (single-subject Set A, a balanced sample): python scripts/evaluate_external.py --name dfplatter --dfplatter data\\DF-Platter\\c23 --limit 200
Videos where no face is found are abstained and reported separately; they are NOT counted as correct."""
import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from engine.engine import Engine
from engine.dfplatter import CITATION, breakdown as dfp_breakdown, scan_dfplatter
from engine.external import evaluate, require_real_videos, scan_dirs, scan_list

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k):
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="a label for this dataset, used in the output file name")
    ap.add_argument("--real", nargs="+", default=None)
    ap.add_argument("--fake", nargs="+", default=None)
    ap.add_argument("--list", default=None, help="a Celeb-DF style test list ('label path' per line) instead of --real/--fake folders")
    ap.add_argument("--root", default=None, help="folder the paths in --list are relative to (default: the list file's own folder)")
    ap.add_argument("--dfplatter", default=None, help="an extracted DF-Platter compression folder (for example data\\DF-Platter\\c23)")
    ap.add_argument("--res", nargs="+", default=["HR", "LR"], help="DF-Platter resolutions to include")
    ap.add_argument("--limit", type=int, default=0, help="max videos per class (random, fixed seed; spread over method, resolution and gender for DF-Platter); 0 = all")
    ap.add_argument("--bundle", default="models/bundle")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--cascade", default=None, help="path to haarcascade_frontalface_default.xml if OpenCV cannot find its own copy")
    ap.add_argument("--no-fallback", action="store_true", help="disable the fallback face detector")
    ap.add_argument("--no-groups", action="store_true", help="bootstrap over videos instead of over people")
    a = ap.parse_args()
    if a.dfplatter:
        files = scan_dfplatter(a.dfplatter, resolutions=a.res, per_class=a.limit)        # single-subject Set A only (see engine/dfplatter.py)
        print("DF-Platter videos by class, resolution and method:")
        print(files.groupby(["label", "resolution", "method"]).size().to_string())
    elif a.list:
        files, info = scan_list(a.list, a.root, a.limit)
        print(f"list: {info['listed']} videos listed, {info['missing']} not found on disk"
              + (f", {info['unknown_folder']} in unrecognised folders" if info["unknown_folder"] else ""))
        if info.get("label_note"):
            print(info["label_note"])
    elif a.real and a.fake:
        files = scan_dirs(a.real, a.fake, a.limit)
    else:
        raise SystemExit("give either --list, or both --real and --fake folders")
    require_real_videos(files.path)
    if files.empty or files.label.nunique() < 2:
        raise SystemExit(f"need videos of both classes; found {int((files.label == 0).sum())} real and {int((files.label == 1).sum())} fake")
    print(f"{int((files.label == 0).sum())} real and {int((files.label == 1).sum())} fake videos")
    eng = Engine(a.bundle, fallback=not a.no_fallback, cascade_path=a.cascade)
    if not a.no_fallback:
        eng._landmarks()                                     # builds the fallback now so a problem shows up immediately
        if eng.fallback_error:
            print(f"WARNING: fallback face detector unavailable ({eng.fallback_error}); continuing without it")
    rows = []
    for r in tqdm(list(files.itertuples()), desc="videos"):
        try:
            res = eng.analyze(r.path, with_pulse=False)
        except Exception as e:
            rows.append(dict(path=r.path, label=r.label, status=f"failed: {type(e).__name__}: {str(e)[:120]}"))
            if len(rows) == 5 and all(str(x["status"]).startswith("failed") for x in rows):
                raise SystemExit("the first 5 videos all failed, so something is wrong. Error: " + rows[0]["status"])
            continue
        if res["status"] != "ok":
            rows.append(dict(path=r.path, label=r.label, status=res["status"]))
            continue
        rows.append(dict(path=r.path, label=r.label, status="ok", verdict=res["verdict"], score=res["score"], raw=res["cues"]["cnn"]["raw_score"],
                         detected_level=res["quality"]["detected_level"], flagged=bool(res["quality"]["out_of_range"]),
                         face_found=res["frames"]["face_found"], via_fallback=res["frames"]["via_fallback"]))
    R = pd.DataFrame(rows)
    out = Path("cache/external"); out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / f"{a.name}.csv", index=False)
    fails = Counter(x for x in R.status.astype(str) if x.startswith("failed"))
    if fails:
        print("errors:", dict(fails.most_common(3)))
    s = evaluate(R, a.boot, not a.no_groups)
    print(f"\n== {a.name}: {s['videos']} videos ==")
    print(f"abstained (no usable face): real {s['abstained_real']}/{s['real']}, fake {s['abstained_fake']}/{s['fake']}")
    if s["failed"]:
        print(f"FAILED with an error: {s['failed']} videos (see the status column in cache/external/{a.name}.csv); these are not abstentions")
    print(f"scored: {s['scored_real']} real, {s['scored_fake']} fake; detected quality levels: {s['detected_levels']}; flagged unfamiliar: {s['flagged_unfamiliar']:.0%}")
    if "mostly_fallback" in s:
        print(f"scored videos where most faces came from the fallback detector: {s['mostly_fallback']['real']} real, {s['mostly_fallback']['fake']} fake")
    if "auc_pooled" in s:
        p = s["auc_pooled"]
        ci = f" (95% interval {p['ci'][0]:.3f} to {p['ci'][1]:.3f}, {'by person-group' if not a.no_groups else 'by video'})" if p["ci"] else ""
        print(f"AUC over all scored videos: {p['auc']:.3f}{ci}")
        print(f"at the engine's own thresholds: catches {s['true_positive_rate']:.0%} of fakes, flags {s['false_positive_rate']:.0%} of real videos")
        for name in ("direct_subset", "fallback_subset"):
            if name in s:
                d = s[name]
                print(f"  AUC, {'faces found directly' if name == 'direct_subset' else 'faces found by the fallback'}: {d['auc']:.3f} ({d['real']} real, {d['fake']} fake)")
        for lv, d in s["per_level"].items():
            print(f"  AUC for videos detected as {lv}-like: {d['auc']:.3f} ({d['real']} real, {d['fake']} fake)")
    else:
        print("not enough scored videos of both classes to compute an AUC")
    if a.dfplatter:
        b = dfp_breakdown(R, a.boot)
        fmt = lambda d: (f"{d['auc']:.3f} ({d['ci_low']:.3f} to {d['ci_high']:.3f})" if d.get("auc") is not None else "too few") + f"  [{d['real']} real, {d['fake']} fake]"   # noqa: E731
        print("\nDF-Platter breakdown (AUC with 95% interval by person-group):")
        for key, title in (("by_resolution", "resolution"), ("by_gender", "gender"), ("by_method", "method (its fakes against all real videos)")):
            for k, d in b[key].items():
                print(f"  {title} {k}: {fmt(d)}")
        for res, d in b["abstained"].items():
            print(f"  abstained at {res}: real {d['real']}, fake {d['fake']}")
        print("\nAny public work using these results must cite: " + CITATION)
    print("\nFor reference, on FaceForensics++ test videos: AUC 0.98 (c23-like), 0.81 (c40-like). The models never saw this dataset.")
    print("If abstentions differ between real and fake videos, the scored subset is biased; say so when reporting.")


if __name__ == "__main__":
    main()
