"""One-time downloader and verifier for MediaPipe .task model files.

Downloads the Hand Landmarker and Face Landmarker bundles into models/ using
Python's standard library so no extra HTTP dependencies are required. Files are
streamed to a temporary .part file first and renamed only after size checks pass.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Allow running directly (`python touchless/model_downloader.py`) from root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from touchless.config import MODEL_SPECS, MODELS_DIR, ModelSpec


def is_valid_model_file(path: Path, min_bytes: int) -> bool:
    """Return True if path exists and meets the minimum expected byte size."""
    return path.is_file() and path.stat().st_size >= min_bytes


def _download_file(url: str, destination: Path, timeout_seconds: float = 30.0) -> int:
    """Download url to destination atomically via a .part file and return byte count."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "TouchlessScroller-ModelDownloader/0.1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise RuntimeError(f"Unexpected HTTP status {status} for {url}")
            with temp_path.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=64 * 1024)

        size_bytes = temp_path.stat().st_size
        if size_bytes == 0:
            raise RuntimeError(f"Downloaded empty file from {url}")

        temp_path.replace(destination)
        return size_bytes
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def download_model(
    spec: ModelSpec,
    models_dir: Path = MODELS_DIR,
    force: bool = False,
) -> Path:
    """Ensure one model file is present and non-empty on disk."""
    target_path = spec.local_path(models_dir)
    if not force and is_valid_model_file(target_path, spec.min_bytes):
        return target_path

    candidate_urls = (spec.url, spec.fallback_url)
    last_error: Exception | None = None

    for candidate_url in candidate_urls:
        try:
            print(f"[download] Fetching {spec.filename} from {candidate_url} ...")
            size_bytes = _download_file(candidate_url, target_path)
            if size_bytes < spec.min_bytes:
                target_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Downloaded {spec.filename} is too small "
                    f"({size_bytes} bytes < {spec.min_bytes} expected)"
                )
            size_mb = size_bytes / (1024 * 1024)
            print(f"[ok] Saved {target_path} ({size_mb:.2f} MB)")
            return target_path
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            last_error = exc
            print(f"[warn] Failed {candidate_url}: {exc}")

    raise RuntimeError(
        f"Unable to download {spec.filename}. Last error: {last_error}"
    ) from last_error


def ensure_models(
    models_dir: Path = MODELS_DIR,
    force: bool = False,
) -> dict[str, Path]:
    """Download and verify all required MediaPipe .task models."""
    resolved: dict[str, Path] = {}
    for spec in MODEL_SPECS:
        path = download_model(spec, models_dir=models_dir, force=force)
        resolved[spec.key] = path
    return resolved


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for fetching and verifying MediaPipe model bundles."""
    parser = argparse.ArgumentParser(
        description="Download MediaPipe Hand and Face Landmarker .task models."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download models even if valid files already exist.",
    )
    args = parser.parse_args(argv)

    paths = ensure_models(force=args.force)
    for key, path in paths.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"[ready] {key}: {path} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
