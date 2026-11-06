r"""Where does the engine work on an external dataset, and where not?  Reads the per-video CSV that evaluate_external.py wrote.
  python scripts/analyze_external.py --csv cache/external/celebdf.csv
Splits the scored videos by source folder (e.g. Celeb-real, YouTube-real, Celeb-synthesis), by detected quality level and by how the face
was found. Nothing is re-run and nothing is tuned; this only describes the run."""
import argparse

import pandas as pd

from engine.external import breakdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--low", type=float, default=0.20, help="low band edge (calibrated score)")
    ap.add_argument("--high", type=float, default=0.80, help="high band edge (calibrated score)")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    B = breakdown(pd.read_csv(a.csv), a.low, a.high, a.boot)
    pd.set_option("display.width", 200)
    f = lambda d: d.round(3).to_string(index=False)
    print("== videos by status (label 0 = real, 1 = fake) =="); print(f(B["status"]))
    o = B["overall"]
    print(f"\n== overall: {o['real']} real, {o['fake']} fake scored; AUC {o['auc']:.3f} (95% interval {o['ci_low']:.3f} to {o['ci_high']:.3f}, by person-group) ==")
    print(f"\n== score bands by source folder (low < {a.low}, high >= {a.high}) =="); print(f(B["sources"]))
    print("\n== AUC of each real source against all fakes =="); print(f(B["real_vs_fakes"]))
    print("\n== by detected quality level =="); print(f(B["levels"]))
    print("\n== by how the face was found =="); print(f(B["face_finding"]))
    if len(B["familiarity"]):
        print("\n== by the engine's own familiarity check (does its warning track where it fails?) =="); print(f(B["familiarity"]))
    print("\nIf one real source scores much higher than another, the model is reacting to where a video came from, not only to manipulation.")


if __name__ == "__main__":
    main()
