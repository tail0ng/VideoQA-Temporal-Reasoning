"""TempCompass 12-frame and 2x2-crop preprocessing (WBS 6.1–6.4)."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

NUM_FRAMES = 12
CROP_NAMES = ("top_left", "top_right", "bottom_left", "bottom_right")


class VideoProcessingError(RuntimeError):
    """Raised when a video cannot be inspected, decoded, or saved."""


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps_nominal: float
    frame_count: int
    duration_seconds_estimated: float


def inspect_video(video_path: str | Path) -> VideoInfo:
    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoProcessingError(f"Cannot open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (
            not math.isfinite(fps)
            or fps <= 0
            or frame_count < 1
            or width < 2
            or height < 2
        ):
            raise VideoProcessingError("Missing/invalid FPS, frame count, or dimensions")
        if frame_count < NUM_FRAMES:
            raise VideoProcessingError(
                f"Video must contain at least {NUM_FRAMES} frames; "
                f"metadata reports {frame_count}"
            )
        return VideoInfo(
            str(path), width, height, fps, frame_count, frame_count / fps
        )
    finally:
        capture.release()


def midpoint_timestamps(
    duration_seconds: float, count: int = NUM_FRAMES
) -> list[float]:
    """Return the midpoint of each equal-duration interval."""
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive integer")
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive and finite")
    return [duration_seconds * (index + 0.5) / count for index in range(count)]


def split_2x2(image: np.ndarray) -> dict[str, np.ndarray]:
    """Split an image into quadrants without resizing or losing odd-edge pixels."""
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("Expected HxW or HxWxC numpy array")
    height, width = image.shape[:2]
    if height < 2 or width < 2:
        raise ValueError("Image must be at least 2x2")

    middle_y, middle_x = height // 2, width // 2
    return {
        "top_left": image[:middle_y, :middle_x].copy(),
        "top_right": image[:middle_y, middle_x:].copy(),
        "bottom_left": image[middle_y:, :middle_x].copy(),
        "bottom_right": image[middle_y:, middle_x:].copy(),
    }


def reassemble_2x2(crops: Mapping[str, np.ndarray]) -> np.ndarray:
    """Reassemble 2x2 crops; primarily useful for checking pixel coverage."""
    top = np.concatenate((crops["top_left"], crops["top_right"]), axis=1)
    bottom = np.concatenate((crops["bottom_left"], crops["bottom_right"]), axis=1)
    return np.concatenate((top, bottom), axis=0)


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise VideoProcessingError(f"Cannot save image: {path}")


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def process_video(
    video_path: str | Path,
    output_dir: str | Path,
    count: int = NUM_FRAMES,
    *,
    include_crops: bool = True,
) -> dict[str, Any]:
    """Write sampled frames, 2x2 crops, and ordered A/B inference metadata.

    A contains 12 full frames. B contains those same frames plus 48 crops,
    ordered as full, top-left, top-right, bottom-left, bottom-right per sample.
    Manifest image paths are relative to the output directory. Set
    include_crops=False to construct A alone, without paying B's crop cost.
    """
    if type(count) is not int or count != NUM_FRAMES:
        raise ValueError("This study fixes count=12; change the protocol before changing code")

    info = inspect_video(video_path)
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    timestamps = midpoint_timestamps(info.duration_seconds_estimated, count)
    capture = cv2.VideoCapture(info.path)
    samples: list[dict[str, Any]] = []
    entries_a: list[dict[str, Any]] = []
    entries_b: list[dict[str, Any]] = []
    try:
        if not capture.isOpened():
            raise VideoProcessingError(f"Cannot open video for decoding: {info.path}")

        for sample_index, target_seconds in enumerate(timestamps):
            capture.set(cv2.CAP_PROP_POS_MSEC, target_seconds * 1000.0)
            ok, frame = capture.read()
            if not ok or frame is None:
                nearest_index = round(target_seconds * info.fps_nominal)
                nearest_index = max(0, min(info.frame_count - 1, nearest_index))
                capture.set(cv2.CAP_PROP_POS_FRAMES, nearest_index)
                ok, frame = capture.read()
            if not ok or frame is None:
                raise VideoProcessingError(
                    f"Decode failed for sample {sample_index} at {target_seconds:.3f}s"
                )

            reported_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            reported_seconds = (
                round(reported_ms / 1000.0, 6)
                if math.isfinite(reported_ms) and reported_ms > 0
                else None
            )
            next_frame_position = float(capture.get(cv2.CAP_PROP_POS_FRAMES))
            decoded_index = (
                int(round(next_frame_position)) - 1
                if math.isfinite(next_frame_position) and next_frame_position >= 1
                else None
            )

            frame_path = root / "frames" / f"frame_{sample_index:02d}.png"
            _write_png(frame_path, frame)
            metadata = {
                "sample_index": sample_index,
                "target_timestamp_s": round(target_seconds, 6),
                "reported_timestamp_s": reported_seconds,
                "decoded_frame_index": decoded_index,
            }
            full_entry = {
                **metadata,
                "role": "full",
                "image_path": _relative(frame_path, root),
            }
            samples.append(metadata)
            entries_a.append(full_entry)
            if include_crops:
                entries_b.append(full_entry.copy())

            for crop_name, crop in (split_2x2(frame).items() if include_crops else ()):
                crop_path = (
                    root / "crops" / f"frame_{sample_index:02d}_{crop_name}.png"
                )
                _write_png(crop_path, crop)
                entries_b.append(
                    {
                        **metadata,
                        "role": crop_name,
                        "image_path": _relative(crop_path, root),
                    }
                )
    finally:
        capture.release()

    manifest = {
        "protocol": ("TempCompass 12-midpoint frames, A=12 full"
                     + (", B=12 full+48 2x2 crops" if include_crops else "")),
        "video": asdict(info),
        "timestamp_source_note": (
            "Duration is estimated as nominal frame_count/fps. OpenCV seeking and "
            "reported timestamps may be approximate for VFR/compressed video; "
            "verify reported timestamps on real samples."
        ),
        "samples": samples,
        "A": entries_a,
    }
    if include_crops:
        manifest["B"] = entries_b
    if len(entries_a) != NUM_FRAMES or (include_crops and len(entries_b) != 60):
        raise AssertionError("Incorrect manifest length")

    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
