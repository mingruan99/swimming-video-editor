from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path


def cut_and_concat(
    input_path: str | Path,
    segments: list[tuple[float, float]],
    output_path: str | Path,
    video_bitrate: str = "2M",
    scale: int | None = None,
) -> None:
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not segments:
        raise RuntimeError("No segments to cut — detector found nothing.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        clip_paths: list[Path] = []

        for i, (start, end) in enumerate(segments):
            clip_path = tmp_dir / f"clip_{i:04d}.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel", "error",
                "-ss", f"{start:.3f}",
                "-to", f"{end:.3f}",
                "-i", str(input_path),
                "-map", "0:v:0",
                "-map", "0:a:0?",
                "-c:v", "h264_videotoolbox",
                "-b:v", video_bitrate,
                *(["-vf", f"scale=-2:{scale}"] if scale else []),
                "-c:a", "aac",
                "-b:a", "192k",
                "-movflags", "+faststart",
                str(clip_path),
            ]
            print(f"[{i + 1}/{len(segments)}] Encoding {start:.1f}s - {end:.1f}s ({end - start:.1f}s)")
            subprocess.run(cmd, check=True)
            clip_paths.append(clip_path)

        list_file = tmp_dir / "concat.txt"
        list_file.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in clip_paths) + "\n"
        )

        concat_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-c", "copy",
            "-movflags", "+faststart",
            str(output_path),
        ]
        print(f"Concatenating {len(clip_paths)} clips -> {output_path}")
        subprocess.run(concat_cmd, check=True)
