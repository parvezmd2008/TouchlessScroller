"""Central configuration, relative project paths, and JSON persistence.

All paths are anchored to PROJECT_ROOT via pathlib so there are no hardcoded
machine-specific paths anywhere in the codebase. All tunable parameters live
in the dataclasses below.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Anchor all project paths to the repository root (parent of touchless/).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
SETTINGS_PATH: Path = PROJECT_ROOT / "settings.json"
CALIBRATION_PATH: Path = PROJECT_ROOT / "calibration.json"
LOGS_DIR: Path = PROJECT_ROOT / "logs"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a downloadable MediaPipe .task model bundle."""

    key: str
    filename: str
    url: str
    fallback_url: str
    min_bytes: int = 1_000_000

    def local_path(self, models_dir: Path = MODELS_DIR) -> Path:
        """Return the expected local path inside models_dir."""
        return models_dir / self.filename


HAND_MODEL_SPEC = ModelSpec(
    key="hand",
    filename="hand_landmarker.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    fallback_url=(
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
)

FACE_MODEL_SPEC = ModelSpec(
    key="face",
    filename="face_landmarker.task",
    url=(
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
    fallback_url=(
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    ),
)

MODEL_SPECS: tuple[ModelSpec, ...] = (HAND_MODEL_SPEC, FACE_MODEL_SPEC)


@dataclass
class CameraConfig:
    """Webcam capture, Windows backend, and reconnect settings."""

    device_index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 30
    inference_width: int = 320
    inference_height: int = 240
    use_low_res_inference: bool = False
    buffer_size: int = 1
    use_dshow_on_windows: bool = False
    prefer_mjpg: bool = True
    max_consecutive_failures: int = 15
    reconnect_delay_s: float = 0.5


@dataclass
class HandConfig:
    """MediaPipe HandLandmarker and pinch-joystick parameters."""

    num_hands: int = 2
    min_detection_confidence: float = 0.55
    min_presence_confidence: float = 0.55
    min_tracking_confidence: float = 0.55
    pinch_engage_ratio: float = 0.22
    pinch_release_ratio: float = 0.38
    pinch_engage_frames: int = 3
    tracking_loss_release_s: float = 0.150
    ema_alpha: float = 0.35
    dead_zone: float = 0.03
    max_displacement: float = 0.20
    vmax_notches_per_s: float = 14.0
    speed_gamma: float = 1.5
    max_hand_jump_per_s: float = 4.5
    invert_direction: bool = False
    process_every_n_frames: int = 1


@dataclass
class BlinkConfig:
    """MediaPipe FaceLandmarker and blink state-machine thresholds."""

    num_faces: int = 1
    min_detection_confidence: float = 0.55
    min_presence_confidence: float = 0.55
    min_tracking_confidence: float = 0.55
    signal_source: str = "blendshape"  # "blendshape" or "ear"
    ema_alpha: float = 0.50
    t_close: float = 0.52
    t_open: float = 0.26
    peak_min: float = 0.55
    asym_max: float = 0.35
    min_dur_s: float = 0.120
    max_dur_s: float = 0.600
    double_window_s: float = 0.550
    triple_window_s: float = 0.320
    cooldown_s: float = 0.600
    flutter_max_closures: int = 4
    flutter_window_s: float = 3.0
    flutter_suppress_s: float = 5.0
    scroll_notches: int = 3
    min_fps_for_blink: float = 15.0
    use_yaw_gate: bool = True
    max_yaw_deg: float = 35.0
    use_adaptive_baseline: bool = True
    ear_close_threshold: float = 0.20
    ear_open_threshold: float = 0.26
    process_every_n_frames: int = 1


@dataclass
class ScrollConfig:
    """OS scroll gateway safety limits and watchdog settings."""

    watchdog_timeout_s: float = 0.200
    max_notches_per_s: float = 40.0
    max_continuous_scroll_s: float = 20.0
    windows_units_per_notch: int = 120
    dry_run: bool = False


@dataclass
class AppConfig:
    """Top-level application settings persisted to settings.json."""

    active_mode: str = "HAND"  # "HAND" or "BLINK"
    start_paused: bool = True
    sensitivity: float = 1.0
    min_sensitivity: float = 0.25
    max_sensitivity: float = 3.0
    sensitivity_step: float = 0.25
    auto_pause_no_subject_s: float = 10.0
    low_brightness_threshold: float = 45.0
    paused_display_fps: float = 8.0
    debug_overlay: bool = False
    mirror_preview: bool = True
    always_on_top: bool = True
    window_title: str = "Touchless Scroller"
    camera: CameraConfig = field(default_factory=CameraConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    blink: BlinkConfig = field(default_factory=BlinkConfig)
    scroll: ScrollConfig = field(default_factory=ScrollConfig)


@dataclass
class BlinkCalibrationData:
    """Calibrated blink thresholds persisted to calibration.json."""

    t_close: float
    t_open: float
    min_dur_s: float
    max_dur_s: float
    peak_min: float
    open_median: float = 0.0
    open_p95: float = 0.0


def _merge_dataclass(instance: Any, overrides: dict[str, Any]) -> Any:
    """Update matching scalar fields on a dataclass instance from a dict."""
    for key, value in overrides.items():
        if hasattr(instance, key) and not isinstance(getattr(instance, key), dict):
            current = getattr(instance, key)
            if isinstance(current, (CameraConfig, HandConfig, BlinkConfig, ScrollConfig)):
                if isinstance(value, dict):
                    _merge_dataclass(current, value)
            else:
                setattr(instance, key, value)
    return instance


def load_settings(path: Path = SETTINGS_PATH) -> AppConfig:
    """Load AppConfig from JSON if present, falling back to safe defaults."""
    config = AppConfig()
    if not path.is_file():
        return config

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw_data, dict):
        _merge_dataclass(config, raw_data)
    return config


def save_settings(config: AppConfig, path: Path = SETTINGS_PATH) -> Path:
    """Persist AppConfig to JSON with readable formatting."""
    path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    return path


def load_calibration(
    blink_config: BlinkConfig,
    path: Path = CALIBRATION_PATH,
) -> bool:
    """Load calibration.json into blink_config if present. Return True if loaded."""
    if not path.is_file():
        return False

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return False

    for field_name in ("t_close", "t_open", "min_dur_s", "max_dur_s", "peak_min"):
        if field_name in raw:
            setattr(blink_config, field_name, float(raw[field_name]))

    # Guarantee valid hysteresis ordering even if edited manually.
    if blink_config.t_open >= blink_config.t_close:
        blink_config.t_open = max(0.05, blink_config.t_close - 0.15)
    return True


def save_calibration(
    data: BlinkCalibrationData,
    path: Path = CALIBRATION_PATH,
) -> Path:
    """Persist calibrated blink thresholds to calibration.json."""
    path.write_text(json.dumps(asdict(data), indent=2) + "\n", encoding="utf-8")
    return path
