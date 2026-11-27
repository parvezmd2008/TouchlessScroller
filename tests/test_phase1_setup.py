"""Phase 1 verification: library versions, model files, and Tasks API loading."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from touchless.config import FACE_MODEL_SPEC, HAND_MODEL_SPEC, MODELS_DIR


def collect_versions() -> dict[str, str]:
    """Import required libraries and return their reported version strings."""
    import cv2
    import mediapipe as mp
    import numpy as np
    import pyautogui

    versions = {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "mediapipe": mp.__version__,
        "numpy": np.__version__,
        "pyautogui": pyautogui.__version__,
    }
    try:
        from importlib.metadata import version

        import pynput  # noqa: F401

        versions["pynput"] = version("pynput")
    except Exception:
        versions["pynput"] = "not installed (optional)"
    return versions


def test_core_libraries_import_and_versions() -> None:
    """Verify required libraries import cleanly and expose version info."""
    versions = collect_versions()
    for name, value in versions.items():
        print(f"  {name}: {value}")
        assert value, f"Expected non-empty version for {name}"


def test_models_downloaded_and_nonempty() -> None:
    """Verify both MediaPipe .task bundles exist and are non-empty."""
    for spec in (HAND_MODEL_SPEC, FACE_MODEL_SPEC):
        path = spec.local_path(MODELS_DIR)
        assert path.is_file(), (
            f"Missing model file: {path}. "
            "Run `python -m touchless.model_downloader` first."
        )
        size_bytes = path.stat().st_size
        print(f"  model[{spec.key}]: {path.name} ({size_bytes} bytes)")
        assert size_bytes >= spec.min_bytes, (
            f"Model {path} looks incomplete ({size_bytes} bytes)"
        )


def test_create_hand_and_face_landmarkers() -> None:
    """Instantiate both MediaPipe Tasks landmarkers from the downloaded .task files."""
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core import base_options

    hand_path = HAND_MODEL_SPEC.local_path(MODELS_DIR)
    face_path = FACE_MODEL_SPEC.local_path(MODELS_DIR)

    assert hand_path.is_file() and face_path.is_file(), (
        "Models must be downloaded before creating landmarkers."
    )

    hand_options = vision.HandLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(hand_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    with vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker:
        assert hand_landmarker is not None

    face_options = vision.FaceLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(face_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    with vision.FaceLandmarker.create_from_options(face_options) as face_landmarker:
        assert face_landmarker is not None


if __name__ == "__main__":
    print("Phase 1 Verification - Library Versions:")
    test_core_libraries_import_and_versions()
    print("Phase 1 Verification - Model Files:")
    test_models_downloaded_and_nonempty()
    print("Phase 1 Verification - Landmarker Initialization:")
    test_create_hand_and_face_landmarkers()
    print("[PASS] Phase 1 environment and models verified successfully.")
