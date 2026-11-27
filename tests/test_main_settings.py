"""Regression tests for CLI runtime overrides, settings persistence, and PyAutoGUI scroll."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main as app_main
import pyautogui
from touchless.config import AppConfig, ScrollConfig, load_settings, save_settings
from touchless.scroll_controller import ScrollController


class _DummyCamera:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.released = False

    def start(self) -> _DummyCamera:
        return self

    def release(self) -> None:
        self.released = True


class _DummyHotkeys:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def start(self) -> bool:
        return False

    def stop(self) -> None:
        pass


def test_scroll_controller_invokes_pyautogui_scroll_when_dry_run_disabled(
    monkeypatch: Any,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(pyautogui, "scroll", lambda units: calls.append(int(units)))

    ctrl = ScrollController(ScrollConfig(dry_run=False, windows_units_per_notch=120))
    ctrl.update(0.0)
    ctrl.set_velocity(10.0, now=0.0)
    emitted = ctrl.update(0.1)

    assert emitted == 1
    assert calls == [120]
    assert pyautogui.PAUSE == 0
    assert pyautogui.FAILSAFE is True


def test_cli_overrides_do_not_persist_and_user_preferences_do(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    settings_path = tmp_path / "settings.json"
    cal_path = tmp_path / "calibration.json"
    initial = AppConfig(
        active_mode="HAND",
        start_paused=True,
        sensitivity=1.0,
        debug_overlay=False,
    )
    save_settings(initial, settings_path)

    # Stub GUI/camera/model side effects while running TouchlessApp.run()'s real finally block.
    monkeypatch.setattr(app_main, "ensure_models", lambda: {})
    monkeypatch.setattr(app_main, "CameraStream", _DummyCamera)
    monkeypatch.setattr(app_main, "GlobalHotkeyBridge", _DummyHotkeys)
    monkeypatch.setattr(app_main.cv2, "namedWindow", lambda *_a, **_k: None)
    monkeypatch.setattr(app_main.cv2, "resizeWindow", lambda *_a, **_k: None)
    monkeypatch.setattr(app_main.cv2, "setWindowProperty", lambda *_a, **_k: None)
    monkeypatch.setattr(app_main.cv2, "destroyAllWindows", lambda: None)

    def fake_create_tracker(self: Any) -> None:
        return None

    monkeypatch.setattr(app_main.TouchlessApp, "_ensure_active_tracker", fake_create_tracker)

    orig_init = app_main.TouchlessApp.__init__
    captured_apps: list[app_main.TouchlessApp] = []

    def spy_init(self: app_main.TouchlessApp, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        # User tweaks legitimate preferences during session.
        self._adjust_sensitivity(0.5)
        self.config.hand.invert_direction = True
        captured_apps.append(self)

    monkeypatch.setattr(app_main.TouchlessApp, "__init__", spy_init)

    # First run uses temporary CLI overrides including --dry-run and exits immediately via profile_seconds=0.
    rc1 = app_main.main(
        [
            "--mode",
            "blink",
            "--dry-run",
            "--debug",
            "--camera",
            "2",
            "--low-res-inference",
            "--profile-seconds",
            "0",
        ],
        settings_path=settings_path,
        calibration_path=cal_path,
    )
    assert rc1 == 0
    assert captured_apps[0].config.scroll.dry_run is True
    assert captured_apps[0].mode == "BLINK"
    assert captured_apps[0].config.debug_overlay is True
    assert captured_apps[0].config.camera.device_index == 2
    assert captured_apps[0].config.camera.use_low_res_inference is True

    # Persisted settings.json must NOT contain CLI overrides, MUST preserve sensitivity & invert_direction.
    reloaded = load_settings(settings_path)
    assert reloaded.scroll.dry_run is False
    assert reloaded.active_mode == "HAND"
    assert reloaded.start_paused is True
    assert reloaded.debug_overlay is False
    assert reloaded.camera.device_index == 0
    assert reloaded.camera.use_low_res_inference is False
    assert reloaded.sensitivity == 1.5
    assert reloaded.hand.invert_direction is True

    # Second run with normal `python main.py` (no CLI flags) must NOT enter dry-run mode
    # and must pass scroll events through to pyautogui.scroll().
    scrolled: list[int] = []
    monkeypatch.setattr(pyautogui, "scroll", lambda units: scrolled.append(int(units)))

    rc2 = app_main.main(
        ["--profile-seconds", "0"],
        settings_path=settings_path,
        calibration_path=cal_path,
    )
    assert rc2 == 0
    normal_app = captured_apps[1]
    assert normal_app.scroll.config.dry_run is False
    normal_app.scroll.resume()
    normal_app.scroll.update(0.0)
    normal_app.scroll.set_velocity(-10.0, now=0.0)
    assert normal_app.scroll.update(0.1) == -1
    assert scrolled == [-120]
