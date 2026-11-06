"""Does more training data help?  Needs PyTorch and the cached face crops (scripts/extract_frame_features.py).
  python scripts/learning_curve.py --smoke                      # tiny run first
  python scripts/learning_curve.py --fractions 0.25 0.5 1.0 --epochs 6
Each size trains a fresh ResNet-18 on that share of the training PEOPLE; all models are scored on the same validation and test
videos. Validation picks the epoch; the test split is only scored. One run per size: differences of a few points are noise."""
import argparse
from pathlib import Path

from engine.training.finetune import fine_tune, load_split_crops, predict
from engine.training.learning_curve import run_learning_curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/FaceForensics")
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--cache", default="cache/ff")
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    maxv = 0
    if a.smoke:
        a.epochs, a.batch, a.fractions, maxv = 1, 8, [0.5, 1.0], 12
    print("loading crops ...")
    Xtr, mtr = load_split_crops(a.root, a.compression, a.cache, ["train"], maxv)
    Xva, mva = load_split_crops(a.root, a.compression, a.cache, ["val"], maxv)
    Xte, mte = load_split_crops(a.root, a.compression, a.cache, ["test"], maxv)
    print(f"train {mtr.uid.nunique()} videos / {len(mtr)} crops; val {mva.uid.nunique()} videos; test {mte.uid.nunique()} videos "
          f"({(mte.drop_duplicates('uid').label == 0).sum()} real, {(mte.drop_duplicates('uid').label == 1).sum()} fake)")

    def train_fn(X, m, Xv, mv):
        model, dev, _ = fine_tune(X, m, Xv, mv, a.epochs, a.batch, a.lr, seed=a.seed, log=lambda t: print('   ' + t))
        return model, dev

    out = Path(a.cache) / f"learning_curve_{a.compression}.csv"
    T = run_learning_curve(Xtr, mtr, Xva, mva, Xte, mte, a.fractions, train_fn, predict, seed=a.seed,
                           on_row=lambda t: t.to_csv(out, index=False))
    print(f"\nsaved to {out}")
    show = T.copy()
    for c in [c for c in show.columns if c.startswith("caught_at") or c in ("val_auc", "test_auc")]:
        show[c] = show[c].map("{:.3f}".format) if c.endswith("auc") else show[c].map("{:.0%}".format)
    print("\n" + show.to_string(index=False))
    print("\nIf test AUC and the catch rates keep rising with more training people, collecting more data is worth it; if they flatten, it is not.")


if __name__ == "__main__":
    main()
