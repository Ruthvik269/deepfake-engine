"""Package the trained models for the engine and the web demo.
Needs (from earlier steps): cache/ff/frame_features_c23.csv and _c40.csv, cache/ff/finetune_preds_c23.csv and _c40.csv,
cache/ff/models/resnet18_c23.pt and _c40.pt (written by scripts/finetune_spatial.py runs at each level).
python scripts/build_bundle.py"""
import argparse
import json

from engine.bundle_builder import build_bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--out", default="models/bundle")
    a = ap.parse_args()
    meta = build_bundle(a.cache, a.out)
    print(f"bundle written to {a.out}")
    fam = meta["familiarity"]
    print(f"  familiarity check: {fam['flagged_share_heldout']:.1%} of held-out FaceForensics++ videos would be flagged as unusual "
          f"(this should be small); limits {{{', '.join(f'{k}: {v:.1f}' for k, v in fam['limits'].items())}}}")
    for lv, r in meta["reference"].items():
        print(f"  {lv}: AUC val {r['auc_val']:.3f}, test {r['auc_test']:.3f}; at the chosen threshold, test balanced accuracy "
              f"{r['balanced_accuracy_test']:.2f} (TPR {r['true_positive_rate_test']:.2f}, FPR {r['false_positive_rate_test']:.2f}; "
              f"{r['n_real_test']} real / {r['n_fake_test']} fake test videos)")


if __name__ == "__main__":
    main()
