from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import app


class AppHelperTests(unittest.TestCase):
    def test_default_report_path_uses_outputs_directory(self) -> None:
        report_path = app.default_report_path()

        self.assertEqual(report_path.parent, Path("outputs"))
        self.assertRegex(report_path.name, r"^report_\d{8}_\d{6}\.json$")

    def test_ensure_output_parent_creates_nested_directory(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            target_path = Path(tmp_dir) / "reports" / "latest" / "report.json"

            app.ensure_output_parent(target_path)

            self.assertTrue(target_path.parent.exists())

    def test_write_json_report_serializes_payload(self) -> None:
        payload = {"mode": "image", "summary": {"person": 2}}

        with TemporaryDirectory() as tmp_dir:
            report_path = Path(tmp_dir) / "outputs" / "report.json"

            app.write_json_report(report_path, payload)

            saved_payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_payload, payload)

    def test_build_summary_counts_detected_labels(self) -> None:
        detections = [
            SimpleNamespace(label="person"),
            SimpleNamespace(label="dog"),
            SimpleNamespace(label="person"),
        ]

        summary = app.build_summary(detections)

        self.assertEqual(summary, {"person": 2, "dog": 1})

    def test_source_type_helpers_detect_known_extensions(self) -> None:
        self.assertTrue(app.is_image_file(Path("frame.JPG")))
        self.assertTrue(app.is_video_file(Path("clip.MP4")))
        self.assertFalse(app.is_image_file(Path("notes.txt")))
        self.assertFalse(app.is_video_file(Path("archive.zip")))


if __name__ == "__main__":
    unittest.main()
