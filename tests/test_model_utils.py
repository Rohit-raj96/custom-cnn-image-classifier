from __future__ import annotations

import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import model_utils


class FakeResponse(io.BytesIO):
    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class ModelUtilsTests(unittest.TestCase):
    def test_sha256_for_file_matches_known_content(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            target_path = Path(tmp_dir) / "payload.bin"
            content = b"object-detection"
            target_path.write_bytes(content)

            digest = model_utils.sha256_for_file(target_path)

            self.assertEqual(digest, hashlib.sha256(content).hexdigest())

    def test_download_file_writes_response_bytes(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            destination = Path(tmp_dir) / "models" / "asset.bin"

            with mock.patch("urllib.request.urlopen", return_value=FakeResponse(b"model-data")):
                model_utils.download_file("https://example.com/model", destination)

            self.assertEqual(destination.read_bytes(), b"model-data")
            self.assertFalse(destination.with_suffix(".bin.part").exists())

    def test_ensure_model_files_downloads_missing_assets(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            custom_model_files = {
                "config": {
                    "path": root / "deploy.prototxt",
                    "url": "https://example.com/config",
                    "sha256": None,
                },
                "weights": {
                    "path": root / "model.caffemodel",
                    "url": "https://example.com/weights",
                    "sha256": None,
                },
            }

            def fake_download(url: str, destination: Path) -> None:
                destination.write_text(url, encoding="utf-8")

            with mock.patch.object(model_utils, "MODEL_FILES", custom_model_files):
                with mock.patch.object(model_utils, "download_file", side_effect=fake_download) as mocked_download:
                    config_path, weights_path = model_utils.ensure_model_files()

            self.assertEqual(config_path, custom_model_files["config"]["path"])
            self.assertEqual(weights_path, custom_model_files["weights"]["path"])
            self.assertEqual(mocked_download.call_count, 2)

    def test_ensure_model_files_validates_existing_hashes(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            config_path = root / "deploy.prototxt"
            weights_path = root / "model.caffemodel"
            config_path.write_text("config", encoding="utf-8")
            weights_path.write_text("weights", encoding="utf-8")
            custom_model_files = {
                "config": {
                    "path": config_path,
                    "url": "https://example.com/config",
                    "sha256": hashlib.sha256(b"config").hexdigest(),
                },
                "weights": {
                    "path": weights_path,
                    "url": "https://example.com/weights",
                    "sha256": hashlib.sha256(b"weights").hexdigest(),
                },
            }

            with mock.patch.object(model_utils, "MODEL_FILES", custom_model_files):
                with mock.patch.object(model_utils, "download_file") as mocked_download:
                    resolved_config, resolved_weights = model_utils.ensure_model_files()

            self.assertEqual(resolved_config, config_path)
            self.assertEqual(resolved_weights, weights_path)
            mocked_download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
