import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing import (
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

    def test_end_to_end_synthetic_video_and_inference_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video_path = root / "sample.avi"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                12.0,
                (64, 48),
            )
            self.assertTrue(writer.isOpened(), "MJPG encoder is not available")
            for frame_index in range(48):
                frame = np.zeros((48, 64, 3), dtype=np.uint8)
                frame[:, :] = (
                    frame_index,
                    frame_index * 2,
                    frame_index * 3,
                )
                writer.write(frame)
            writer.release()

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
                [entry["role"] for entry in manifest["B"][:5]],
                ["full", "top_left", "top_right", "bottom_left", "bottom_right"],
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
                    <= 1 / 12
                    for sample in manifest["samples"]
                )
            )
            decoded_indices = [
                sample["decoded_frame_index"] for sample in manifest["samples"]
            ]
            self.assertEqual(decoded_indices, sorted(decoded_indices))


if __name__ == "__main__":
    unittest.main()
