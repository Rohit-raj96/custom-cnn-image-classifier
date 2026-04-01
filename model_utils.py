from __future__ import annotations

import hashlib
import shutil
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_DOWNLOAD_TIMEOUT = 60
MODEL_DIR = Path("models") / "mobilenet_ssd"
MODEL_FILES = {
    "config": {
        "path": MODEL_DIR / "deploy.prototxt",
        "url": "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt",
        "sha256": "2d180f723b3109e21f8287f6b3c691390d07b60eed998327cd3259ffa0e50608",
    },
    "weights": {
        "path": MODEL_DIR / "mobilenet_iter_73000.caffemodel",
        "url": "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel",
        "sha256": "52eed8be80522c152a17fb56740de705b79881bde1a167e0e747310523685fc7",
    },
}


def sha256_for_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, timeout: int = DEFAULT_DOWNLOAD_TIMEOUT) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")

    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, temporary_path.open("wb") as output_file:
            shutil.copyfileobj(response, output_file)
        temporary_path.replace(destination)
    except urllib.error.URLError as error:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Unable to download model asset from {url}: {error}") from error


def ensure_model_files(force_download: bool = False) -> tuple[Path, Path]:
    resolved_paths: dict[str, Path] = {}

    for name, metadata in MODEL_FILES.items():
        target_path = metadata["path"]
        if force_download or not target_path.exists():
            download_file(metadata["url"], target_path)

        expected_hash = metadata["sha256"]
        if expected_hash:
            actual_hash = sha256_for_file(target_path)
            if actual_hash != expected_hash:
                raise RuntimeError(
                    f"{target_path} failed checksum verification. "
                    f"Expected {expected_hash}, got {actual_hash}."
                )

        resolved_paths[name] = target_path

    return resolved_paths["config"], resolved_paths["weights"]
