from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from cutter import cut_and_concat
from detector import detect_segments


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-trim a swimming video to only the parts containing a person."
    )
    parser.add_argument("input", type=Path, help="Path to input video")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output path (default: output/<input-stem>_trimmed.mp4)",
    )
    parser.add_argument("--conf", type=float, default=0.25,
                        help="YOLO confidence threshold (default 0.25)")
    parser.add_argument("--sample-fps", type=float, default=1.0,
                        help="Frames per second to sample for detection (default 1.0)")
    parser.add_argument("--merge-gap", type=float, default=3.0,
                        help="Merge hits separated by <= this many seconds (default 3.0)")
    parser.add_argument("--min-segment", type=float, default=2.0,
                        help="Drop segments shorter than this (seconds, default 2.0)")
    parser.add_argument("--pad", type=float, default=1.5,
                        help="Padding before/after each segment (seconds, default 1.5)")
    parser.add_argument("--bitrate", type=str, default="8M",
                        help="Output video bitrate (default 8M)")

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: input not found: {args.input}", file=sys.stderr)
        return 1

    output = args.output or Path("output") / f"{args.input.stem}_trimmed.mp4"

    t0 = time.time()
    print(f"Input:  {args.input}")
    print(f"Output: {output}")
    print()

    print("Phase 1: detecting swimmer in frames...")
    segments = detect_segments(
        args.input,
        conf=args.conf,
        sample_fps=args.sample_fps,
        merge_gap=args.merge_gap,
        min_segment=args.min_segment,
        pad=args.pad,
    )
    t_detect = time.time() - t0
    print(f"  -> found {len(segments)} segment(s) in {t_detect:.1f}s")

    if not segments:
        print("No swimmer detected. Nothing to output.", file=sys.stderr)
        return 2

    total_kept = sum(e - s for s, e in segments)
    print(f"  -> total kept: {total_kept:.1f}s")
    for i, (s, e) in enumerate(segments):
        print(f"     [{i + 1:>3}] {s:7.2f} - {e:7.2f}   ({e - s:5.2f}s)")
    print()

    print("Phase 2: cutting and concatenating...")
    cut_and_concat(args.input, segments, output, video_bitrate=args.bitrate)

    elapsed = time.time() - t0
    print()
    print(f"Done in {elapsed:.1f}s -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
