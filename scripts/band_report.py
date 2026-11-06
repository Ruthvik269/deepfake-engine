r"""Do the score bands, fixed on FaceForensics++ validation data, carry over to another dataset?
  python scripts/band_report.py --ext dfd=cache/external/dfd.csv
Prints the share of real and fake videos in each band for the FaceForensics++ test videos (stored in the bundle) and for
each external result file (scored by the same engine, calibrated `score` column). Nothing is tuned on the external data."""
import argparse
from pathlib import Path

import pandas as pd

from engine.bands import band_occupancy
from engine.bundle import Bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="models/bundle")
    ap.add_argument("--ext", action="append", default=[], help="name=path to an evaluate_external.py result file")
    ap.add_argument("--level", default="c23", help="quality level whose bands to use (external videos detected at other levels are left out)")
    a = ap.parse_args()
    b = Bundle.load(a.bundle)
    bd = b.d.get("bands", {}).get(a.level)
    if bd is None:
        raise SystemExit("this bundle has no bands; rebuild it with scripts/build_bundle.py")
    print(f"bands for {a.level}-like video, fixed on the calibrated score (equal-prior probability of fake): low below {bd['t_low']:.2f}, "
          f"high from {bd['t_high']:.2f}, middle in between.")
    if "val_real_above_high" in bd:
        print(f"on the validation videos: {bd['val_real_above_high']:.1%} of real videos reach the high band, {bd['val_fake_below_low']:.1%} of fakes fall in the low band\n")
    rows = []
    for cls in ("real", "fake"):
        r = bd["rates_test"][cls]
        rows.append({"set": "FaceForensics++ test", "class": cls, "videos": r["n"], "high": r["high"], "uncertain": r["uncertain"], "low": r["low"]})
    for spec in a.ext:
        name, path = spec.split("=", 1)
        if not Path(path).exists():
            print(f"(skipped {name}: {path} not found)")
            continue
        R = pd.read_csv(path)
        R = R[(R.status == "ok") & (R.detected_level == a.level)]
        for _, row in band_occupancy(R, bd["t_low"], bd["t_high"]).iterrows():
            rows.append({"set": name, **row.to_dict()})
    T = pd.DataFrame(rows)
    for c in ("high", "uncertain", "low"):
        T[c] = T[c].map(lambda x: f"{x:.0%}")
    print(T.to_string(index=False))
    print("\nEach row sums to 100%. A good band system puts few real and many fake videos in 'high', and the reverse in 'low'.")


if __name__ == "__main__":
    main()
