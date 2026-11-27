"""Touchless Scroller application entry point.

Coordinates webcam capture, single-model switching between Hand mode and Blink
mode, HUD rendering, local + optional global hotkeys, rotating file logs, and
fail-safe shutdown.
"""

from __future__ import annotations

import argparse
import copy
import gc
import logging
import os
import queue
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from touchless.blink_controller import (
    BlinkStateMachine,
    BlinkUpdateResult,
    FaceSignalObservation,
    FaceTracker,
)
from touchless.camera import CameraStream
from touchless.config import (
    CALIBRATION_PATH,
    LOGS_DIR,
    SETTINGS_PATH,
    AppConfig,
    load_calibration,
    load_settings,
    save_settings,
)
from touchless.filters import clamp
from touchless.hand_controller import HandPinchLogic, HandTracker, HandUpdateResult
from touchless.hud import (
    COLOR_AMBER,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_GREY,
    COLOR_RED,
    HudTelemetry,
    draw_banner,
    draw_blink_feedback,
    draw_footer_and_warnings,
    draw_hand_feedback,
    format_banner_text,
)
from touchless.model_downloader import ensure_models
from touchless.scroll_controller import ScrollController


def configure_logging(logs_dir: Path = LOGS_DIR) -> logging.Logger:
    """Configure console + rotating file logging without crashing if disk is busy."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    has_file = any(isinstance(h, RotatingFileHandler) for h in root_logger.handlers)
    has_stream = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler)
        for h in root_logger.handlers
    )
    if not has_file:
        file_handler = RotatingFileHandler(
            logs_dir / "touchless.log",
            maxBytes=512 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    if not has_stream:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    return logging.getLogger("touchless.main")


class GlobalHotkeyBridge:
    """Optional pynput global hotkey listener queued safely onto the main loop."""

    def __init__(self, command_queue: queue.SimpleQueue[str]) -> None:
        self._queue = command_queue
        self._listener: Any = None

    def start(self) -> bool:
        """Register Ctrl+Alt+{H, B, P, Q} hotkeys if pynput is available."""
        try:
            from pynput import keyboard
        except Exception:
            return False

        hotkey_map = {
            "<ctrl>+<alt>+h": lambda: self._queue.put("MODE_HAND"),
            "<ctrl>+<alt>+b": lambda: self._queue.put("MODE_BLINK"),
            "<ctrl>+<alt>+p": lambda: self._queue.put("TOGGLE_PAUSE"),
            "<ctrl>+<alt>+q": lambda: self._queue.put("QUIT"),
        }
        try:
            self._listener = keyboard.GlobalHotKeys(hotkey_map)
            self._listener.start()
            return True
        except Exception:
            self._listener = None
            return False

    def stop(self) -> None:
        """Stop the global hotkey listener if running."""
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None


class TouchlessApp:
    """Main application coordinator owning active tracker lifecycle and loop."""

    def __init__(
        self,
        config: AppConfig,
        profile_seconds: float | None = None,
        persisted_config: AppConfig | None = None,
        settings_path: Path = SETTINGS_PATH,
    ) -> None:
        self.config = config
        self._persisted_config = (
            persisted_config if persisted_config is not None else copy.deepcopy(config)
        )
        self._settings_path = settings_path
        self.profile_seconds = profile_seconds
        self.logger = logging.getLogger("touchless.app")

        self.mode: str = config.active_mode.upper()
        if self.mode not in ("HAND", "BLINK"):
            self.mode = "HAND"
        self.paused: bool = config.start_paused

        self.scroll = ScrollController(config.scroll)
        if self.paused:
            self.scroll.pause()

        self.hand_logic = HandPinchLogic(config.hand)
        self.blink_fsm = BlinkStateMachine(config.blink)

        self.hand_tracker: HandTracker | None = None
        self.face_tracker: FaceTracker | None = None

        self._command_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
        self._hotkeys = GlobalHotkeyBridge(self._command_queue)

    def _unload_trackers(self) -> None:
        """Close whichever MediaPipe tracker is loaded so only one lives in RAM."""
        if self.hand_tracker is not None:
            self.hand_tracker.close()
            self.hand_tracker = None
        if self.face_tracker is not None:
            self.face_tracker.close()
            self.face_tracker = None
        gc.collect()

    def _ensure_active_tracker(self) -> None:
        """Load the active mode's model and ensure the other mode is unloaded."""
        if self.paused:
            return
        if self.mode == "HAND":
            if self.face_tracker is not None:
                self.face_tracker.close()
                self.face_tracker = None
                gc.collect()
            if self.hand_tracker is None:
                self.hand_tracker = HandTracker(self.config.hand)
                self.logger.info("Loaded HandLandmarker model.")
        else:
            if self.hand_tracker is not None:
                self.hand_tracker.close()
                self.hand_tracker = None
                gc.collect()
            if self.face_tracker is None:
                self.face_tracker = FaceTracker(self.config.blink)
                self.logger.info("Loaded FaceLandmarker model.")

    def _switch_mode(self, new_mode: str) -> None:
        """Switch between HAND and BLINK modes safely."""
        if new_mode == self.mode and not self.paused:
            return
        self.mode = new_mode
        self.paused = False
        self.scroll.stop()
        self.scroll.resume()
        self.hand_logic.reset()
        self.blink_fsm.reset(to_state="NO_FACE")
        self._ensure_active_tracker()
        self.logger.info("Switched to %s mode.", self.mode)

    def _set_paused(self, paused: bool, reason: str = "manual") -> None:
        """Pause or resume inference and zero scroll state immediately."""
        self.paused = paused
        if paused:
            self.scroll.pause()
            self.hand_logic.reset()
            self.blink_fsm.reset(to_state="NO_FACE")
            self.logger.info("Paused (%s).", reason)
        else:
            self.scroll.resume()
            self._ensure_active_tracker()
            self.logger.info("Resumed (%s).", reason)

    def _adjust_sensitivity(self, delta: float) -> None:
        self.config.sensitivity = round(
            clamp(
                self.config.sensitivity + delta,
                self.config.min_sensitivity,
                self.config.max_sensitivity,
            ),
            2,
        )
        self.logger.info("Sensitivity set to %.2fx", self.config.sensitivity)

    def _handle_key(self, key_code: int) -> bool:
        """Handle local preview-window key presses. Return False to quit."""
        if key_code in (ord("q"), ord("Q"), 27):
            return False
        if key_code in (ord("h"), ord("H")):
            self._switch_mode("HAND")
        elif key_code in (ord("b"), ord("B")):
            self._switch_mode("BLINK")
        elif key_code in (ord("p"), ord("P")):
            self._set_paused(not self.paused, reason="key")
        elif key_code in (ord("d"), ord("D")):
            self.config.debug_overlay = not self.config.debug_overlay
        elif key_code in (ord("+"), ord("=")):
            self._adjust_sensitivity(self.config.sensitivity_step)
        elif key_code in (ord("-"), ord("_")):
            self._adjust_sensitivity(-self.config.sensitivity_step)
        elif key_code in (ord("i"), ord("I")):
            self.config.hand.invert_direction = not self.config.hand.invert_direction
            self.logger.info(
                "Hand invert_direction=%s", self.config.hand.invert_direction
            )
        return True

    def _drain_global_hotkeys(self) -> bool:
        """Process queued global hotkey actions. Return False to quit."""
        while not self._command_queue.empty():
            cmd = self._command_queue.get_nowait()
            if cmd == "QUIT":
                return False
            if cmd == "MODE_HAND":
                self._switch_mode("HAND")
            elif cmd == "MODE_BLINK":
                self._switch_mode("BLINK")
            elif cmd == "TOGGLE_PAUSE":
                self._set_paused(not self.paused, reason="global_hotkey")
        return True

    def run(self) -> int:
        """Run main capture/inference/scroll/HUD loop with guaranteed cleanup."""
        ensure_models()
        hotkeys_ok = self._hotkeys.start()
        if hotkeys_ok:
            self.logger.info("Global hotkeys registered (Ctrl+Alt+H/B/P/Q).")
        else:
            self.logger.info("Global hotkeys unavailable; using local window keys.")

        window_title = self.config.window_title
        camera = CameraStream(self.config.camera)

        # Profiling accumulators (used in Phase 8 / --profile-seconds).
        cap_samples: list[float] = []
        inf_samples: list[float] = []
        log_samples: list[float] = []
        draw_samples: list[float] = []
        fps_samples: list[float] = []

        start_time = time.monotonic()
        last_frame_id = -1
        frame_counter = 0
        last_subject_seen_s = start_time
        last_hand_res: HandUpdateResult | None = None
        last_face_obs: FaceSignalObservation | None = None
        last_blink_res: BlinkUpdateResult | None = None
        loop_fps = 0.0
        fps_timer = start_time
        fps_count = 0
        rgb_buffer: np.ndarray | None = None
        proc_cpu_start = time.process_time()

        try:
            camera.start()
            cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(
                window_title, self.config.camera.width, self.config.camera.height
            )
            if self.config.always_on_top:
                cv2.setWindowProperty(window_title, cv2.WND_PROP_TOPMOST, 1)

            if not self.paused:
                self._ensure_active_tracker()

            # Reset timers after camera + model startup so warmup doesn't skew FPS/idle.
            start_time = time.monotonic()
            last_subject_seen_s = start_time
            fps_timer = start_time
            proc_cpu_start = time.process_time()

            while True:
                now = time.monotonic()
                if self.profile_seconds is not None and (now - start_time) >= self.profile_seconds:
                    break

                if not self._drain_global_hotkeys():
                    break

                if self.paused:
                    packet = camera.read_latest()
                else:
                    packet = camera.wait_for_frame(last_frame_id, timeout_s=0.02)

                if packet.frame is None or not packet.camera_ok:
                    self.scroll.stop()
                    blank = np.zeros(
                        (self.config.camera.height, self.config.camera.width, 3),
                        dtype=np.uint8,
                    )
                    draw_banner(
                        blank,
                        format_banner_text("CAMERA LOST", packet.status_message, "Wait"),
                        COLOR_RED,
                    )
                    cv2.imshow(window_title, blank)
                    if not self._handle_key(cv2.waitKey(30) & 0xFF):
                        break
                    continue

                if packet.frame_id == last_frame_id:
                    if self.paused:
                        wait_ms = int(1000.0 / max(1.0, self.config.paused_display_fps))
                        if not self._handle_key(cv2.waitKey(wait_ms) & 0xFF):
                            break
                    elif not self._handle_key(cv2.waitKey(1) & 0xFF):
                        break
                    continue

                last_frame_id = packet.frame_id
                frame_counter += 1
                fps_count += 1
                if fps_count == 1 and loop_fps == 0.0:
                    fps_timer = now
                elif (now - fps_timer) >= 0.5:
                    loop_fps = fps_count / (now - fps_timer)
                    fps_samples.append(loop_fps)
                    fps_timer = now
                    fps_count = 0

                display = (
                    cv2.flip(packet.frame, 1)
                    if self.config.mirror_preview
                    else packet.frame.copy()
                )
                h, w = display.shape[:2]

                inference_ms = 0.0
                logic_ms = 0.0

                if self.paused:
                    self.scroll.pause()
                    last_subject_seen_s = now
                    banner = format_banner_text(
                        "PAUSED",
                        f"{self.mode} Ready",
                        "Press P or Ctrl+Alt+P",
                    )
                    accent = COLOR_GREY
                else:
                    self._ensure_active_tracker()
                    stride = (
                        self.config.hand.process_every_n_frames
                        if self.mode == "HAND"
                        else self.config.blink.process_every_n_frames
                    )
                    should_infer = (frame_counter % max(1, stride)) == 0

                    if should_infer:
                        t_inf0 = time.monotonic()
                        if self.config.camera.use_low_res_inference:
                            inf_src = cv2.resize(
                                display,
                                (
                                    self.config.camera.inference_width,
                                    self.config.camera.inference_height,
                                ),
                                interpolation=cv2.INTER_AREA,
                            )
                        else:
                            inf_src = display

                        if rgb_buffer is None or rgb_buffer.shape != inf_src.shape:
                            rgb_buffer = np.empty_like(inf_src)
                        rgb = cv2.cvtColor(inf_src, cv2.COLOR_BGR2RGB, dst=rgb_buffer)
                        inf_h, inf_w = rgb.shape[:2]

                        if self.mode == "HAND" and self.hand_tracker is not None:
                            hands = self.hand_tracker.detect(rgb, packet.timestamp_s)
                            inference_ms = (time.monotonic() - t_inf0) * 1000.0

                            t_log0 = time.monotonic()
                            last_hand_res = self.hand_logic.update(
                                hands=hands,
                                now=now,
                                frame_width=inf_w,
                                frame_height=inf_h,
                                sensitivity=self.config.sensitivity,
                            )
                            if last_hand_res.just_engaged:
                                self.scroll.reset_engagement()
                            if last_hand_res.hand_present:
                                last_subject_seen_s = now
                            self.scroll.set_velocity(
                                last_hand_res.velocity_notches_per_s, now
                            )
                            self.scroll.update(now)
                            logic_ms = (time.monotonic() - t_log0) * 1000.0
                            last_face_obs = None
                            last_blink_res = None

                        elif self.mode == "BLINK" and self.face_tracker is not None:
                            last_face_obs = self.face_tracker.detect(
                                rgb, packet.timestamp_s
                            )
                            inference_ms = (time.monotonic() - t_inf0) * 1000.0

                            t_log0 = time.monotonic()
                            if loop_fps > 0.0:
                                effective_fps = loop_fps
                            elif packet.capture_fps > 0.0:
                                effective_fps = packet.capture_fps
                            else:
                                effective_fps = float(self.config.camera.target_fps)
                            last_blink_res = self.blink_fsm.update(
                                left_score=last_face_obs.left_score,
                                right_score=last_face_obs.right_score,
                                face_present=last_face_obs.face_present,
                                now=now,
                                yaw_deg=last_face_obs.yaw_deg,
                                fps=effective_fps,
                                left_ear=last_face_obs.left_ear,
                                right_ear=last_face_obs.right_ear,
                            )
                            if last_face_obs.face_present:
                                last_subject_seen_s = now
                            if (
                                last_blink_res.scroll_direction is not None
                                and last_blink_res.scroll_notches > 0
                            ):
                                self.logger.info(
                                    "[BLINK DISPATCH] Sending %s %d notch(es) to ScrollController (dry_run=%s)",
                                    last_blink_res.scroll_direction,
                                    last_blink_res.scroll_notches,
                                    self.config.scroll.dry_run,
                                )
                                self.scroll.scroll_discrete(
                                    last_blink_res.scroll_direction,
                                    last_blink_res.scroll_notches,
                                )
                            logic_ms = (time.monotonic() - t_log0) * 1000.0
                            last_hand_res = None
                    else:
                        # Refresh scroll accumulator smoothly on skipped inference frames.
                        if self.mode == "HAND" and last_hand_res is not None:
                            self.scroll.set_velocity(
                                last_hand_res.velocity_notches_per_s, now
                            )
                            self.scroll.update(now)

                    # Auto-pause after 10 seconds with no hand or face detected.
                    if (now - last_subject_seen_s) >= self.config.auto_pause_no_subject_s:
                        self._set_paused(True, reason="auto_idle_10s")

                    if self.paused:
                        banner = format_banner_text(
                            "PAUSED",
                            f"{self.mode} Ready",
                            "Auto-paused (idle 10s)",
                        )
                        accent = COLOR_GREY
                    elif self.mode == "HAND":
                        if last_hand_res is None or not last_hand_res.hand_present:
                            banner = format_banner_text(
                                "NO HAND", "Show hand to camera", ""
                            )
                            accent = COLOR_AMBER
                        else:
                            banner = format_banner_text(
                                "HAND MODE",
                                last_hand_res.hud_state,
                                last_hand_res.hud_hint,
                            )
                            accent = (
                                COLOR_GREEN if last_hand_res.engaged else COLOR_CYAN
                            )
                    else:
                        if last_face_obs is None or not last_face_obs.face_present:
                            banner = format_banner_text(
                                "NO FACE", "Look at camera", ""
                            )
                            accent = COLOR_AMBER
                        elif last_blink_res is not None:
                            banner = format_banner_text(
                                "BLINK MODE",
                                last_blink_res.hud_state,
                                last_blink_res.hud_hint,
                            )
                            accent = (
                                COLOR_RED
                                if last_blink_res.low_fps_warning
                                else COLOR_GREEN
                            )
                        else:
                            banner = format_banner_text("BLINK MODE", "Initializing", "")
                            accent = COLOR_CYAN

                t_draw0 = time.monotonic()
                draw_banner(display, banner, accent)
                if not self.paused:
                    if self.mode == "HAND" and last_hand_res is not None:
                        draw_hand_feedback(
                            display,
                            last_hand_res,
                            self.config.hand,
                            self.config.debug_overlay,
                        )
                    elif self.mode == "BLINK":
                        draw_blink_feedback(
                            display,
                            last_face_obs,
                            last_blink_res,
                            self.config.blink,
                        )

                draw_ms = (time.monotonic() - t_draw0) * 1000.0
                telemetry = HudTelemetry(
                    fps=loop_fps if loop_fps > 0 else packet.capture_fps,
                    capture_ms=packet.capture_latency_ms,
                    inference_ms=inference_ms,
                    logic_ms=logic_ms,
                    draw_ms=draw_ms,
                    brightness=packet.brightness,
                    low_brightness_threshold=self.config.low_brightness_threshold,
                    sensitivity=self.config.sensitivity,
                    min_sensitivity=self.config.min_sensitivity,
                    max_sensitivity=self.config.max_sensitivity,
                    dry_run=self.config.scroll.dry_run,
                    debug_overlay=self.config.debug_overlay,
                    show_mouse_tip=(now - start_time) < 15.0,
                )
                draw_footer_and_warnings(
                    display,
                    telemetry,
                    hand_res=last_hand_res if not self.paused else None,
                    blink_res=last_blink_res if not self.paused else None,
                )
                cv2.imshow(window_title, display)

                if inference_ms > 0:
                    cap_samples.append(packet.capture_latency_ms)
                    inf_samples.append(inference_ms)
                    log_samples.append(logic_ms)
                    draw_samples.append(draw_ms)

                wait_ms = int(1000.0 / max(1.0, self.config.paused_display_fps)) if self.paused else 1
                if not self._handle_key(cv2.waitKey(wait_ms) & 0xFF):
                    break

        except KeyboardInterrupt:
            self.logger.info("Interrupted by Ctrl+C; shutting down cleanly.")
        except Exception:
            self.logger.exception("Unhandled error in main loop")
            return 1
        finally:
            self.scroll.pause()
            self._hotkeys.stop()
            self._unload_trackers()
            camera.release()
            cv2.destroyAllWindows()
            # Persist only user preferences; never leak runtime CLI overrides.
            self._persisted_config.sensitivity = self.config.sensitivity
            self._persisted_config.hand.invert_direction = (
                self.config.hand.invert_direction
            )
            save_settings(self._persisted_config, self._settings_path)

            if self.profile_seconds is not None and fps_samples:
                wall_elapsed = max(1e-6, time.monotonic() - start_time)
                cpu_elapsed = max(0.0, time.process_time() - proc_cpu_start)
                proc_cpu_pct = (cpu_elapsed / wall_elapsed) * 100.0
                sys_cpu_pct = proc_cpu_pct / max(1, os.cpu_count() or 1)
                self.logger.info(
                    "Profile summary (%s): mean FPS=%.1f | cap=%.2fms | "
                    "inf=%.2fms | logic=%.2fms | draw=%.2fms | "
                    "proc_cpu=%.1f%% | sys_cpu=%.1f%%",
                    self.mode,
                    float(np.mean(fps_samples)),
                    float(np.mean(cap_samples)) if cap_samples else 0.0,
                    float(np.mean(inf_samples)) if inf_samples else 0.0,
                    float(np.mean(log_samples)) if log_samples else 0.0,
                    float(np.mean(draw_samples)) if draw_samples else 0.0,
                    proc_cpu_pct,
                    sys_cpu_pct,
                )
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI overrides for main.py."""
    parser = argparse.ArgumentParser(description="Touchless Scroller desktop app.")
    parser.add_argument(
        "--mode",
        choices=("hand", "blink", "paused"),
        default=None,
        help="Initial mode (overrides settings.json).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log scroll commands instead of sending OS wheel events.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Start with debug overlay enabled.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Override webcam device index (default 0).",
    )
    parser.add_argument(
        "--low-res-inference",
        action="store_true",
        help="Downscale inference input to 320x240 for lower CPU load.",
    )
    parser.add_argument(
        "--profile-seconds",
        type=float,
        default=None,
        help="Run for N seconds and print per-stage timing averages.",
    )
    return parser.parse_args(argv)


def main(
    argv: list[str] | None = None,
    settings_path: Path = SETTINGS_PATH,
    calibration_path: Path = CALIBRATION_PATH,
) -> int:
    """Load config/calibration, apply CLI flags, and launch TouchlessApp."""
    logger = configure_logging()
    args = parse_args(argv)
    config = load_settings(settings_path)
    # Snapshot persisted configuration before applying runtime-only CLI overrides.
    persisted_config = copy.deepcopy(config)

    if load_calibration(config.blink, calibration_path):
        logger.info(
            "Loaded blink calibration from %s (t_open=%.4f, t_close=%.4f, "
            "min_dur=%.4fs, max_dur=%.4fs, peak_min=%.4f)",
            calibration_path,
            config.blink.t_open,
            config.blink.t_close,
            config.blink.min_dur_s,
            config.blink.max_dur_s,
            config.blink.peak_min,
        )
    else:
        logger.info(
            "Using default blink thresholds (t_open=%.4f, t_close=%.4f, "
            "min_dur=%.4fs, max_dur=%.4fs, peak_min=%.4f)",
            config.blink.t_open,
            config.blink.t_close,
            config.blink.min_dur_s,
            config.blink.max_dur_s,
            config.blink.peak_min,
        )

    if args.mode == "hand":
        config.active_mode = "HAND"
        config.start_paused = False
    elif args.mode == "blink":
        config.active_mode = "BLINK"
        config.start_paused = False
    elif args.mode == "paused":
        config.start_paused = True

    if args.dry_run:
        config.scroll.dry_run = True
    if args.debug:
        config.debug_overlay = True
    if args.camera is not None:
        config.camera.device_index = args.camera
    if args.low_res_inference:
        config.camera.use_low_res_inference = True

    app = TouchlessApp(
        config,
        profile_seconds=args.profile_seconds,
        persisted_config=persisted_config,
        settings_path=settings_path,
    )
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
