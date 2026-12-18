import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.preprocessing import (
    VideoProcessingError,
    midpoint_timestamps,
    process_video,
    reassemble_2x2,
    split_2x2,
)


class PreprocessingTests(unittest.TestCase):
    def test_midpoints_are_centers_of_12_equal_intervals(self):
        self.assertEqual(midpoint_timestamps(12.0), [i + 0.5 for i in range(12)])
        timestamps = midpoint_timestamps(7.3)
        self.assertEqual(len(timestamps), 12)
        self.assertTrue(all(0 < timestamp < 7.3 for timestamp in timestamps))
        with self.assertRaises(ValueError):
            midpoint_timestamps(0)
        with self.assertRaises(ValueError):
            midpoint_timestamps(12, count=0)

    def test_crop_roundtrip_preserves_even_and_odd_dimensions(self):
        for height, width in ((8, 10), (7, 9), (2, 2), (3, 5)):
            image = np.arange(height * width * 3, dtype=np.uint8).reshape(
                height, width, 3
            )
            crops = split_2x2(image)
            self.assertEqual(
                list(crops),
                ["top_left", "top_right", "bottom_left", "bottom_right"],
            )
            self.assertTrue(np.array_equal(image, reassemble_2x2(crops)))

    def test_rejects_missing_empty_corrupt_and_short_videos(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaises(FileNotFoundError):
                process_video(root / "missing.mp4", root / "missing-output")

            empty_video = root / "empty.mp4"
            empty_video.touch()
            corrupt_video = root / "corrupt.mp4"
            corrupt_video.write_text("not a video", encoding="utf-8")
            for video_path in (empty_video, corrupt_video):
                with self.subTest(video=video_path.name):
                    with self.assertRaises(VideoProcessingError):
                        process_video(video_path, root / f"{video_path.stem}-output")

            short_video = root / "short.avi"
            self._write_video(short_video, frame_count=11)
            short_output = root / "short-output"
            with self.assertRaisesRegex(VideoProcessingError, "at least 12 frames"):
                process_video(short_video, short_output)
            self.assertFalse(short_output.exists())

    def test_rejects_nonfinite_timestamps_and_non_protocol_sample_count(self):
        for duration in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                midpoint_timestamps(duration)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video_path = root / "sample.avi"
            self._write_video(video_path, frame_count=12)
            with self.assertRaisesRegex(ValueError, "fixes count=12"):
                process_video(video_path, root / "output", count=6)

    @staticmethod
    def _write_video(
        video_path: Path,
        frame_count: int,
        width: int = 64,
        height: int = 48,
    ) -> None:
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            12.0,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError("MJPG encoder is not available")
        for frame_index in range(frame_count):
            frame = np.full(
                (height, width, 3),
                (frame_index, frame_index * 2, frame_index * 3),
                dtype=np.uint8,
            )
            writer.write(frame)
        writer.release()

    def test_end_to_end_synthetic_video_and_inference_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video_path = root / "sample.avi"
            self._write_video(video_path, frame_count=48)

            output_dir = root / "output"
            manifest = process_video(video_path, output_dir)
            saved_manifest = json.loads(
                (output_dir / "manifest.json").read_text(encoding="utf-8")
            )

            self.assertEqual(manifest, saved_manifest)
            self.assertEqual(len(manifest["samples"]), 12)
            self.assertEqual(len(manifest["A"]), 12)
            self.assertEqual(len(manifest["B"]), 60)
            self.assertEqual(len(list(output_dir.rglob("*.png"))), 60)
            self.assertEqual(
                {path.relative_to(output_dir).as_posix() for path in output_dir.rglob("*.png")},
                {entry["image_path"] for entry in manifest["B"]},
            )
            self.assertEqual(
                [entry["image_path"] for entry in manifest["A"]],
                [f"frames/frame_{index:02d}.png" for index in range(12)],
            )
            self.assertEqual(
                [entry["role"] for entry in manifest["B"][:5]],
                ["full", "top_left", "top_right", "bottom_left", "bottom_right"],
            )
            self.assertEqual(
                [entry["sample_index"] for entry in manifest["B"]],
                [index for index in range(12) for _ in range(5)],
            )

            full_entries_b = [
                entry for entry in manifest["B"] if entry["role"] == "full"
            ]
            self.assertEqual(
                [entry["image_path"] for entry in manifest["A"]],
                [entry["image_path"] for entry in full_entries_b],
            )
            self.assertTrue(
                all(
                    (output_dir / entry["image_path"]).is_file()
                    for entry in manifest["B"]
                )
            )
            for entry in manifest["B"]:
                with Image.open(output_dir / entry["image_path"]) as image:
                    if entry["role"] == "full":
                        self.assertEqual(image.size, (64, 48))
                    else:
                        self.assertEqual(image.size, (32, 24))
            self.assertTrue(
                all(
                    sample["reported_timestamp_s"] is not None
                    for sample in manifest["samples"]
                )
            )
            self.assertTrue(
                all(
                    abs(
                        sample["reported_timestamp_s"]
                        - sample["target_timestamp_s"]
                    )
                    <= 1 / 12 + 1e-6
                    for sample in manifest["samples"]
                )
            )
            self.assertEqual(
                [sample["target_timestamp_s"] for sample in manifest["samples"]],
                [round((index + 0.5) / 12 * 4, 6) for index in range(12)],
            )
            self.assertTrue(
                all(
                    math.isfinite(sample["reported_timestamp_s"])
                    for sample in manifest["samples"]
                )
            )
            decoded_indices = [
                sample["decoded_frame_index"] for sample in manifest["samples"]
            ]
            self.assertEqual(decoded_indices, sorted(decoded_indices))
            self.assertEqual(
                manifest["video"]["duration_seconds_estimated"],
                manifest["video"]["frame_count"] / manifest["video"]["fps_nominal"],
            )

    def test_a_only_avoids_crops_and_preserves_default_sampled_pixels(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "sample.avi"
            self._write_video(video, frame_count=48)
            full = process_video(video, root / "both")
            a_only = process_video(video, root / "a", include_crops=False)
            self.assertEqual(a_only["A"], full["A"])
            self.assertNotIn("B", a_only)
            self.assertFalse((root / "a" / "crops").exists())
            self.assertEqual(len(list((root / "a").rglob("*.png"))), 12)
            for entry in full["A"]:
                self.assertEqual((root / "a" / entry["image_path"]).read_bytes(),
                                 (root / "both" / entry["image_path"]).read_bytes())


if __name__ == "__main__":
    unittest.main()
