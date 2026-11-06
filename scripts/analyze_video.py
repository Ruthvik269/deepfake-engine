"""Run the engine on a video.  python scripts/analyze_video.py clip.mp4 [--no-pulse] [--json]"""
import argparse
import json

from engine.engine import Engine, format_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--bundle", default="models/bundle")
    ap.add_argument("--no-pulse", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = ap.parse_args()
    r = Engine(a.bundle).analyze(a.video, with_pulse=not a.no_pulse)
    print(json.dumps(r, indent=2) if a.json else format_report(r))


if __name__ == "__main__":
    main()
