"""Run the packaged engine on FaceForensics++ videos and compare with the offline experiment.
python scripts/validate_engine.py --compression c23 --split test
It should reproduce the experiment: similar AUC, very high rank correlation, small score differences.
About 2 to 4 seconds per video; use --limit-per-method 5 for a quick first run."""
import argparse

import pandas as pd

from engine.data import scan_videos
from engine.engine import Engine
from engine.validation import summarize

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **k):
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--bundle", default="models/bundle")
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--offline-preds", default=None, help="folder with the bundle network's finetune_preds_<level>.csv (default: --cache)")
    ap.add_argument("--limit-per-method", type=int, default=0)
    a = ap.parse_args()
    df = scan_videos(a.root, a.compression)
    df = df[df.split == a.split]
    if a.limit_per_method:
        df = pd.concat([g.head(a.limit_per_method) for _, g in df.groupby("method")])
    eng = Engine(a.bundle)
    rows = []
    for r in tqdm(list(df.itertuples()), desc="videos"):
        try:
            res = eng.analyze(r.path, with_pulse=False)
        except Exception as e:
            print(f"{r.uid}: failed ({str(e)[:60]})")
            continue
        if res["status"] != "ok":
            rows.append(dict(uid=r.uid, label=r.label, status=res["status"]))
            continue
        rows.append(dict(uid=r.uid, label=r.label, method=r.method, status="ok", verdict=res["verdict"], raw=res["cues"]["cnn"]["raw_score"],
                         detected_level=res["quality"]["detected_level"], flagged=bool(res["quality"]["out_of_range"])))
    R = pd.DataFrame(rows)
    off = pd.read_csv(f"{a.offline_preds or a.cache}/finetune_preds_{a.compression}.csv", dtype={"uid": str})
    off = off[(off.trained_on == a.compression) & (off.evaluated_on == a.compression)]
    s = summarize(R, off, a.compression)
    print(f"\n{s['videos']} {a.split} videos at {a.compression} ({s['abstained']} abstained)")
    print(f"quality level detected correctly: {s['level_detected_correctly']:.0%}; flagged unfamiliar: {s['flagged_unfamiliar']:.1%}")
    print(f"engine AUC: {s['auc_engine']:.3f}; at its threshold: catches {s['true_positive_rate']:.0%} of fakes, flags {s['false_positive_rate']:.0%} of real videos")
    if "spearman_engine_vs_offline" in s:
        print(f"vs the offline experiment on the same {s['matched_with_offline']} videos: AUC {s['auc_engine_same_videos']:.3f} (engine) vs "
              f"{s['auc_offline_same_videos']:.3f} (offline); rank correlation {s['spearman_engine_vs_offline']:.3f}; "
              f"score difference median {s['median_abs_score_diff']:.3f}, max {s['max_abs_score_diff']:.3f}")


if __name__ == "__main__":
    main()
