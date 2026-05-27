from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from cutter import cut_and_concat
from detector import detect_segments

CONFIG_PATH = Path(__file__).parent / "config.json"
VIDEO_EXTENSIONS = {".mov", ".mp4", ".avi", ".mkv", ".m4v", ".mts"}


def load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            return json.load(f)
    return {}


def process_file(input_path: Path, output: Path, args) -> int:
    scale = int(args.resolution.lower().rstrip("p")) if args.resolution else None
    t0 = time.time()

    print(f"Input:  {input_path}")
    print(f"Output: {output}")
    print()

    print("Phase 1: detecting swimmer in frames...")
    segments = detect_segments(
        input_path,
        conf=args.conf,
        sample_fps=args.sample_fps,
        merge_gap=args.merge_gap,
        min_segment=args.min_segment,
        pad=args.pad,
        model_name=args.model,
    )
    t_detect = time.time() - t0
    print(f"  -> found {len(segments)} segment(s) in {t_detect:.1f}s")

    if not segments:
        print("No swimmer detected. Skipping.", file=sys.stderr)
        print()
        return 2

    total_kept = sum(e - s for s, e in segments)
    print(f"  -> total kept: {total_kept:.1f}s")
    for i, (s, e) in enumerate(segments):
        print(f"     [{i + 1:>3}] {s:7.2f} - {e:7.2f}   ({e - s:5.2f}s)")
    print()

    print("Phase 2: cutting and concatenating...")
    cut_and_concat(input_path, segments, output, video_bitrate=args.bitrate, scale=scale)

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s -> {output}")
    print()
    return 0


def main() -> int:
    cfg = load_config()

    parser = argparse.ArgumentParser(
        description="Auto-trim swimming videos to only the parts containing a person. "
                    "Pass a single video file or a directory to batch-process all videos in it."
    )
    parser.add_argument("input", type=Path, help="Path to input video or directory of videos")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output path or directory (default: output/)",
    )
    parser.add_argument("--conf", type=float, default=cfg.get("conf", 0.25),
                        help="YOLO confidence threshold")
    parser.add_argument("--sample-fps", type=float, default=cfg.get("sample_fps", 1.0),
                        help="Frames per second to sample for detection")
    parser.add_argument("--merge-gap", type=float, default=cfg.get("merge_gap", 3.0),
                        help="Merge hits separated by <= this many seconds")
    parser.add_argument("--min-segment", type=float, default=cfg.get("min_segment", 2.0),
                        help="Drop segments shorter than this (seconds)")
    parser.add_argument("--pad", type=float, default=cfg.get("pad", 1.5),
                        help="Padding before/after each segment (seconds)")
    parser.add_argument("--bitrate", type=str, default=cfg.get("bitrate", "2M"),
                        help="Output video bitrate")
    parser.add_argument("--model", type=str, default=cfg.get("model", "yolov8m.pt"),
                        help="YOLO model weights (yolov8n.pt/s.pt/m.pt/l.pt)")
    parser.add_argument("--resolution", type=str, default=cfg.get("resolution", "480p"),
                        help="Output resolution e.g. 480p, 720p, 1080p (default 480p)")

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: input not found: {args.input}", file=sys.stderr)
        return 1

    # Batch mode: input is a directory
    if args.input.is_dir():
        videos = sorted(
            f for f in args.input.iterdir()
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not videos:
            print(f"No video files found in {args.input}", file=sys.stderr)
            return 1

        out_dir = args.output or Path("output")
        print(f"Batch mode: {len(videos)} video(s) found in '{args.input}'")
        print(f"Output dir: {out_dir}")
        print("=" * 60)
        print()

        failed = []
        for i, video in enumerate(videos):
            print(f"[{i + 1}/{len(videos)}] {video.name}")
            print("-" * 60)
            output = out_dir / f"{video.stem}_trimmed.mp4"
            rc = process_file(video, output, args)
            if rc not in (0, 2):
                failed.append(video.name)

        print("=" * 60)
        print(f"Batch complete: {len(videos) - len(failed)}/{len(videos)} succeeded.")
        return 1 if failed else 0

    # Single file mode
    output = args.output or Path("output") / f"{args.input.stem}_trimmed.mp4"
    return process_file(args.input, output, args)


if __name__ == "__main__":
    sys.exit(main())
