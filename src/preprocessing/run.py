"""CLI: python -m src.preprocessing.run --video ... --out ..."""
from __future__ import annotations

import argparse
from pathlib import Path

from .core import process_video


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build 12-frame A and 60-image B inputs for TempCompass"
    )
    parser.add_argument("--video", type=Path, required=True, help="Path to a video file")
    parser.add_argument(
        "--out", type=Path, required=True, help="Output folder for images and manifest.json"
    )
    args = parser.parse_args()

    result = process_video(args.video, args.out)
    print(f"Video: {result['video']['path']}")
    print(
        "Duration (estimated): "
        f"{result['video']['duration_seconds_estimated']:.3f}s"
    )
    print(f"A: {len(result['A'])} images, B: {len(result['B'])} images")
    print(f"Saved: {(args.out / 'manifest.json').resolve()}")


if __name__ == "__main__":
    main()
