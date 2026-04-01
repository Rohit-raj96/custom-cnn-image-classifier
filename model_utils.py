from __future__ import annotations

import hashlib
import shutil
import urllib.error
import urllib.request
from pathlib import Path


MODEL_DIR = Path("models") / "mobilenet_ssd"
MODEL_FILES = {
    "config": {
        "path": MODEL_DIR / "deploy.prototxt",
        "url": "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt",
        "sha256": None,
    },
    "weights": {
        "path": MODEL_DIR / "mobilenet_iter_73000.caffemodel",
        "url": "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel",
        "sha256": None,
    },
}


def sha256_for_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")

    try:
        with urllib.request.urlopen(url) as response, temporary_path.open("wb") as output_file:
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
