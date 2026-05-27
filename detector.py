from __future__ import annotations

from pathlib import Path

import cv2
from tqdm import tqdm
from ultralytics import YOLO


PERSON_CLASS_ID = 0


def detect_segments(
    input_path: str | Path,
    conf: float = 0.25,
    sample_fps: float = 1.0,
    merge_gap: float = 3.0,
    min_segment: float = 2.0,
    pad: float = 1.5,
    batch_size: int = 16,
    model_name: str = "yolov8m.pt",
) -> list[tuple[float, float]]:
    input_path = str(input_path)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / source_fps if source_fps > 0 else 0.0

    stride = max(1, int(round(source_fps / sample_fps)))
    sample_indices = list(range(0, total_frames, stride))

    model = YOLO(model_name)

    hit_times: list[float] = []
    batch_frames: list = []
    batch_times: list[float] = []

    def flush_batch():
        if not batch_frames:
            return
        results = model(
            batch_frames,
            classes=[PERSON_CLASS_ID],
            conf=conf,
            verbose=False,
        )
        for t, r in zip(batch_times, results):
            if r.boxes is not None and len(r.boxes) > 0:
                hit_times.append(t)
        batch_frames.clear()
        batch_times.clear()

    with tqdm(total=len(sample_indices), desc="Detecting", unit="frame") as pbar:
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                pbar.update(1)
                continue
            batch_frames.append(frame)
            batch_times.append(idx / source_fps)
            if len(batch_frames) >= batch_size:
                flush_batch()
            pbar.update(1)
        flush_batch()

    cap.release()

    return _coalesce(hit_times, merge_gap, min_segment, pad, duration)


def _coalesce(
    hit_times: list[float],
    merge_gap: float,
    min_segment: float,
    pad: float,
    duration: float,
) -> list[tuple[float, float]]:
    if not hit_times:
        return []

    hit_times.sort()
    segments: list[list[float]] = []
    cur_start = hit_times[0]
    cur_end = hit_times[0]

    for t in hit_times[1:]:
        if t - cur_end <= merge_gap:
            cur_end = t
        else:
            segments.append([cur_start, cur_end])
            cur_start = t
            cur_end = t
    segments.append([cur_start, cur_end])

    out: list[tuple[float, float]] = []
    for s, e in segments:
        if e - s < min_segment:
            # still keep singletons longer than min_segment after padding
            if (e + pad) - (s - pad) < min_segment:
                continue
        start = max(0.0, s - pad)
        end = min(duration, e + pad) if duration > 0 else e + pad
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))

    return out
