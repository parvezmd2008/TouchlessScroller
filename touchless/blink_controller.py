"""Face/blink detection (MediaPipe FaceLandmarker) and pure blink state machine.

BlinkStateMachine consumes (left_score, right_score, face_present, now) and
returns discrete scroll commands with an injectable monotonic clock so all state
transitions, hysteresis, cooldowns, and flutter guards are unit-testable.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options

from touchless.config import (
    FACE_MODEL_SPEC,
    MODELS_DIR,
    BlinkCalibrationData,
    BlinkConfig,
)
from touchless.filters import ExponentialMovingAverage, RollingLowPercentile, clamp

logger = logging.getLogger(__name__)

# Standard 468/478-point FaceMesh eye landmark indices for EAR fallback & HUD contours.
LEFT_EYE_EAR_INDICES: tuple[int, int, int, int, int, int] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_INDICES: tuple[int, int, int, int, int, int] = (362, 385, 387, 263, 373, 380)

LEFT_EYE_CONTOUR_INDICES: tuple[int, ...] = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
)
RIGHT_EYE_CONTOUR_INDICES: tuple[int, ...] = (
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
)


@dataclass(frozen=True)
class FaceSignalObservation:
    """Extracted blink signals and face pose metadata for one frame."""

    face_present: bool
    left_score: float
    right_score: float
    yaw_deg: float
    left_contour: tuple[tuple[float, float], ...] = ()
    right_contour: tuple[tuple[float, float], ...] = ()
    left_ear: float = 0.0
    right_ear: float = 0.0


@dataclass(frozen=True)
class BlinkUpdateResult:
    """Output produced by BlinkStateMachine for a single frame."""

    state: str
    scroll_direction: str | None  # "UP", "DOWN", or None
    scroll_notches: int
    left_score: float
    right_score: float
    eyes_closed: bool
    last_event: str
    low_fps_warning: bool
    flutter_suppressed: bool
    hud_state: str
    hud_hint: str


def compute_eye_aspect_ratio(
    landmarks: Sequence[tuple[float, float]],
    indices: Sequence[int],
) -> float:
    """Compute Eye Aspect Ratio = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)."""
    if len(indices) != 6 or max(indices) >= len(landmarks):
        return 0.3

    p1, p2, p3, p4, p5, p6 = (landmarks[idx] for idx in indices)
    vert_a = math.hypot(p2[0] - p6[0], p2[1] - p6[1])
    vert_b = math.hypot(p3[0] - p5[0], p3[1] - p5[1])
    horiz = math.hypot(p1[0] - p4[0], p1[1] - p4[1])
    if horiz < 1e-6:
        return 0.3
    return (vert_a + vert_b) / (2.0 * horiz)


def ear_to_closure_score(ear: float, open_ear: float = 0.30, closed_ear: float = 0.14) -> float:
    """Convert raw EAR (lower=closed) into a [0, 1] closure score (higher=closed)."""
    if open_ear <= closed_ear:
        return 0.0
    normalized = (open_ear - ear) / (open_ear - closed_ear)
    return clamp(normalized, 0.0, 1.0)


def extract_blendshape_scores(blendshapes: Sequence[Any]) -> tuple[float, float]:
    """Read eyeBlinkLeft and eyeBlinkRight by category_name, never by fixed index."""
    left_score = 0.0
    right_score = 0.0
    for category in blendshapes:
        name = getattr(category, "category_name", "")
        if name == "eyeBlinkLeft":
            left_score = float(category.score)
        elif name == "eyeBlinkRight":
            right_score = float(category.score)
    return left_score, right_score


def extract_yaw_degrees(matrix: np.ndarray | Sequence[Sequence[float]] | None) -> float:
    """Estimate head yaw angle in degrees from a 4x4 facial transformation matrix."""
    if matrix is None:
        return 0.0
    arr = np.asarray(matrix, dtype=float)
    if arr.shape != (4, 4):
        return 0.0
    return math.degrees(math.atan2(float(arr[0, 2]), float(arr[2, 2])))


def compute_calibration_thresholds(
    open_samples: Sequence[float],
    natural_durations_s: Sequence[float],
    natural_peaks: Sequence[float],
    deliberate_durations_s: Sequence[float],
    deliberate_peaks: Sequence[float],
) -> BlinkCalibrationData:
    """Compute per-user blink thresholds from the 3-stage calibration wizard."""
    open_arr = np.asarray(open_samples, dtype=float) if open_samples else np.array([0.12])
    open_median = float(np.median(open_arr))
    open_p95 = float(np.percentile(open_arr, 95))

    delib_peak_arr = (
        np.asarray(deliberate_peaks, dtype=float) if deliberate_peaks else np.array([0.85])
    )
    delib_peak_median = float(np.median(delib_peak_arr))

    # Place T_close halfway between open baseline and deliberate peak.
    t_close = clamp(0.5 * (open_median + delib_peak_median), 0.30, 0.85)
    t_open = clamp(open_p95 + 0.05, 0.08, t_close - 0.10)

    nat_dur_arr = (
        np.asarray(natural_durations_s, dtype=float)
        if natural_durations_s
        else np.array([0.09])
    )
    delib_dur_arr = (
        np.asarray(deliberate_durations_s, dtype=float)
        if deliberate_durations_s
        else np.array([0.28])
    )
    nat_dur_median = float(np.median(nat_dur_arr))
    delib_dur_median = float(np.median(delib_dur_arr))

    # Clamp min_dur to 120-350 ms; max_dur to 2x longest deliberate blink (cap 900 ms).
    min_dur_s = clamp(0.5 * (nat_dur_median + delib_dur_median), 0.120, 0.350)
    max_dur_s = clamp(2.0 * float(np.max(delib_dur_arr)), min_dur_s + 0.180, 0.900)

    peak_min = clamp(max(t_close, 0.85 * float(np.min(delib_peak_arr))), t_close, 0.95)

    return BlinkCalibrationData(
        t_close=round(t_close, 4),
        t_open=round(t_open, 4),
        min_dur_s=round(min_dur_s, 4),
        max_dur_s=round(max_dur_s, 4),
        peak_min=round(peak_min, 4),
        open_median=round(open_median, 4),
        open_p95=round(open_p95, 4),
    )


class BlinkStateMachine:
    """Pure timestamp-driven blink FSM with hysteresis, flutter guard, and cooldown."""

    def __init__(self, config: BlinkConfig | None = None) -> None:
        self.config = config or BlinkConfig()
        self._left_ema = ExponentialMovingAverage(self.config.ema_alpha)
        self._right_ema = ExponentialMovingAverage(self.config.ema_alpha)
        self._baseline = RollingLowPercentile(maxlen=90, percentile=0.25)

        self.state: str = "NO_FACE"
        self._eyes_closed: bool = False
        self._closure_start_s: float | None = None
        self._closure_peak: float = 0.0
        self._closure_max_asym: float = 0.0
        self._long_closure_locked: bool = False

        self._pending_deadline_s: float | None = None
        self._second_blink_started: bool = False
        self._triple_deadline_s: float | None = None
        self._cooldown_until_s: float = 0.0
        self._flutter_timestamps: deque[float] = deque()
        self._flutter_suppressed_until_s: float = 0.0
        self._last_event: str = "init"
        self._last_diag_log_s: float = -1.0
        self._last_low_fps_log_s: float = -1.0

        logger.info(
            "[BLINK INIT] source=%s t_open=%.3f t_close=%.3f peak_min=%.3f "
            "min_dur=%.3fs max_dur=%.3fs min_fps=%.1f adaptive=%s yaw_gate=%s",
            self.config.signal_source,
            self.config.t_open,
            self.config.t_close,
            self.config.peak_min,
            self.config.min_dur_s,
            self.config.max_dur_s,
            self.config.min_fps_for_blink,
            self.config.use_adaptive_baseline,
            self.config.use_yaw_gate,
        )

    def _set_state(self, new_state: str, reason: str) -> None:
        """Transition FSM state and emit diagnostic INFO log."""
        if new_state != self.state:
            logger.info(
                "[BLINK FSM] %s -> %s (reason=%s)",
                self.state,
                new_state,
                reason,
            )
            self.state = new_state

    def reset(self, to_state: str = "NO_FACE") -> None:
        """Reset FSM and clear any pending single/double blink timers."""
        self._set_state(to_state, "reset")
        self._eyes_closed = False
        self._closure_start_s = None
        self._closure_peak = 0.0
        self._closure_max_asym = 0.0
        self._long_closure_locked = False
        self._pending_deadline_s = None
        self._second_blink_started = False
        self._triple_deadline_s = None
        self._left_ema.reset()
        self._right_ema.reset()

    def _effective_thresholds(self) -> tuple[float, float]:
        """Return (t_close, t_open), gently adapting t_open for downward gaze."""
        t_close = self.config.t_close
        t_open = self.config.t_open
        if self.config.use_adaptive_baseline:
            est = self._baseline.estimate()
            if est is not None:
                t_open = clamp(max(t_open, est + 0.08), 0.08, t_close - 0.08)
        return t_close, t_open

    def _enter_cooldown(self, now: float, event: str) -> None:
        """Enter cooldown and clear pending blink state."""
        self._set_state("COOLDOWN", event)
        self._cooldown_until_s = now + self.config.cooldown_s
        self._pending_deadline_s = None
        self._second_blink_started = False
        self._triple_deadline_s = None
        self._last_event = event

    def _record_closure_for_flutter(self, now: float) -> bool:
        """Track recent blink-like closures and trigger flutter guard if excessive."""
        self._flutter_timestamps.append(now)
        cutoff = now - self.config.flutter_window_s
        while self._flutter_timestamps and self._flutter_timestamps[0] < cutoff:
            self._flutter_timestamps.popleft()

        if len(self._flutter_timestamps) > self.config.flutter_max_closures:
            self._flutter_suppressed_until_s = now + self.config.flutter_suppress_s
            return True
        return False

    def update(
        self,
        left_score: float,
        right_score: float,
        face_present: bool,
        now: float,
        yaw_deg: float = 0.0,
        fps: float = 30.0,
        left_ear: float | None = None,
        right_ear: float | None = None,
    ) -> BlinkUpdateResult:
        """Advance blink FSM with one observation at monotonic time now (seconds)."""
        ear_l_str = f"{left_ear:.3f}" if left_ear is not None else "n/a"
        ear_r_str = f"{right_ear:.3f}" if right_ear is not None else "n/a"

        if not face_present:
            if self.state != "NO_FACE":
                logger.info("[BLINK REJECT] Face lost mid-state (%s); cancelling pending.", self.state)
            self.reset(to_state="NO_FACE")
            self._last_event = "face_lost"
            return BlinkUpdateResult(
                state=self.state,
                scroll_direction=None,
                scroll_notches=0,
                left_score=0.0,
                right_score=0.0,
                eyes_closed=False,
                last_event=self._last_event,
                low_fps_warning=False,
                flutter_suppressed=False,
                hud_state="NO FACE",
                hud_hint="Look at camera",
            )

        if self.config.use_yaw_gate and abs(yaw_deg) > self.config.max_yaw_deg:
            logger.info(
                "[BLINK REJECT] Head yaw=%.1f deg exceeds max_yaw_deg=%.1f; resetting to NO_FACE.",
                yaw_deg,
                self.config.max_yaw_deg,
            )
            self.reset(to_state="NO_FACE")
            self._last_event = "yaw_out_of_range"
            return BlinkUpdateResult(
                state=self.state,
                scroll_direction=None,
                scroll_notches=0,
                left_score=left_score,
                right_score=right_score,
                eyes_closed=False,
                last_event=self._last_event,
                low_fps_warning=False,
                flutter_suppressed=False,
                hud_state="Face Turned",
                hud_hint="Look toward screen",
            )

        t_close_preview, t_open_preview = self._effective_thresholds()
        low_fps_warning = fps < self.config.min_fps_for_blink
        if low_fps_warning:
            # Cancel pending actions whenever frame rate cannot measure blink timing.
            self._pending_deadline_s = None
            self._second_blink_started = False
            self._triple_deadline_s = None
            if self.state in ("PENDING_ONE", "PENDING_TWO"):
                self._set_state("IDLE", "low_fps_cancelled_pending")
            if self._last_low_fps_log_s < 0.0 or (now - self._last_low_fps_log_s) >= 1.0:
                self._last_low_fps_log_s = now
                eye_status = "CLOSED" if self._eyes_closed else "OPEN"
                logger.info(
                    "[BLINK DIAG] LOW FPS DISABLED (fps=%.1f < min=%.1f) | "
                    "EAR=(L:%s, R:%s) score=(L:%.3f, R:%.3f) "
                    "thresh=(open<%.3f, close>%.3f) eyes=%s state=%s",
                    fps,
                    self.config.min_fps_for_blink,
                    ear_l_str,
                    ear_r_str,
                    left_score,
                    right_score,
                    t_open_preview,
                    t_close_preview,
                    eye_status,
                    self.state,
                )
            return BlinkUpdateResult(
                state=self.state,
                scroll_direction=None,
                scroll_notches=0,
                left_score=left_score,
                right_score=right_score,
                eyes_closed=self._eyes_closed,
                last_event="low_fps_disabled",
                low_fps_warning=True,
                flutter_suppressed=False,
                hud_state="Low FPS",
                hud_hint=f"{fps:.1f} FPS < {self.config.min_fps_for_blink:.0f}",
            )

        if self.state == "NO_FACE":
            self._set_state("IDLE", "face_found")
            self._last_event = "face_found"

        l_smooth = self._left_ema.update(left_score)
        r_smooth = self._right_ema.update(right_score)
        t_close, t_open = self._effective_thresholds()

        if not self._eyes_closed:
            self._baseline.add(0.5 * (l_smooth + r_smooth))

        if self._last_diag_log_s < 0.0 or (now - self._last_diag_log_s) >= 1.0:
            self._last_diag_log_s = now
            eye_status = "CLOSED" if self._eyes_closed else "OPEN"
            logger.info(
                "[BLINK DIAG] EAR=(L:%s, R:%s) score=(L:%.3f, R:%.3f) "
                "thresh=(open<%.3f, close>%.3f, peak>=%.3f) eyes=%s state=%s fps=%.1f",
                ear_l_str,
                ear_r_str,
                l_smooth,
                r_smooth,
                t_open,
                t_close,
                self.config.peak_min,
                eye_status,
                self.state,
                fps,
            )

        scroll_direction: str | None = None
        scroll_notches = 0

        # Handle cooldown recovery once elapsed AND eyes are open.
        if self.state == "COOLDOWN":
            if (
                now >= self._cooldown_until_s
                and not self._eyes_closed
                and not self._long_closure_locked
                and l_smooth < t_open
                and r_smooth < t_open
            ):
                self._set_state("IDLE", "cooldown_done")
                self._last_event = "cooldown_done"

        # Check pending deadlines before processing transitions.
        if self.state == "PENDING_ONE" and self._pending_deadline_s is not None:
            # Only fire DOWN on deadline if a 2nd blink has NOT already started.
            if now >= self._pending_deadline_s and not self._second_blink_started:
                if now >= self._flutter_suppressed_until_s:
                    scroll_direction = "DOWN"
                    scroll_notches = self.config.scroll_notches
                    logger.info(
                        "[BLINK CLASSIFIED] Single deliberate blink -> firing DOWN (%d notches)",
                        scroll_notches,
                    )
                else:
                    logger.info("[BLINK REJECT] Single blink suppressed by flutter guard.")
                self._enter_cooldown(now, "fire_down")

        if self.state == "PENDING_TWO" and self._triple_deadline_s is not None:
            # Fire UP if no 3rd blink started inside the triple-cancel window.
            if now >= self._triple_deadline_s and not self._eyes_closed:
                if now >= self._flutter_suppressed_until_s:
                    scroll_direction = "UP"
                    scroll_notches = self.config.scroll_notches
                    logger.info(
                        "[BLINK CLASSIFIED] Double deliberate blink -> firing UP (%d notches)",
                        scroll_notches,
                    )
                else:
                    logger.info("[BLINK REJECT] Double blink suppressed by flutter guard.")
                self._enter_cooldown(now, "fire_up")

        # Eye closure state with hysteresis: both must cross T_close to close,
        # and both must fall below T_open to reopen.
        if not self._eyes_closed:
            if l_smooth > t_close and r_smooth > t_close:
                self._eyes_closed = True
                self._closure_start_s = now
                self._closure_peak = max(l_smooth, r_smooth)
                self._closure_max_asym = abs(l_smooth - r_smooth)
                logger.info(
                    "[BLINK EYES] OPEN -> CLOSED (L=%.3f, R=%.3f > t_close=%.3f, state=%s)",
                    l_smooth,
                    r_smooth,
                    t_close,
                    self.state,
                )

                if self.state == "PENDING_ONE" and (
                    self._pending_deadline_s is not None and now <= self._pending_deadline_s
                ):
                    self._second_blink_started = True
                elif self.state == "PENDING_TWO" and (
                    self._triple_deadline_s is not None and now <= self._triple_deadline_s
                ):
                    # 3rd blink cancels double-blink UP with zero scroll.
                    logger.info("[BLINK REJECT] 3rd blink started inside triple window; cancelling UP.")
                    self._enter_cooldown(now, "triple_blink_cancelled")
            elif l_smooth < t_open and r_smooth < t_open:
                self._long_closure_locked = False
        else:
            self._closure_peak = max(self._closure_peak, l_smooth, r_smooth)
            self._closure_max_asym = max(self._closure_max_asym, abs(l_smooth - r_smooth))

            closed_dur = (
                now - self._closure_start_s if self._closure_start_s is not None else 0.0
            )
            if closed_dur > self.config.max_dur_s and not self._long_closure_locked:
                self._long_closure_locked = True
                logger.info(
                    "[BLINK REJECT] Long closure lockout (dur=%.3fs > max_dur=%.3fs).",
                    closed_dur,
                    self.config.max_dur_s,
                )
                self._enter_cooldown(now, "long_closure_lockout")

            if l_smooth < t_open and r_smooth < t_open:
                self._eyes_closed = False
                closure_end = now
                start_time = self._closure_start_s if self._closure_start_s is not None else now
                duration = closure_end - start_time
                peak = self._closure_peak
                asym = self._closure_max_asym
                logger.info(
                    "[BLINK EYES] CLOSED -> OPEN (L=%.3f, R=%.3f < t_open=%.3f, "
                    "dur=%.3fs, peak=%.3f, asym=%.3f)",
                    l_smooth,
                    r_smooth,
                    t_open,
                    duration,
                    peak,
                    asym,
                )

                self._closure_start_s = None
                self._closure_peak = 0.0
                self._closure_max_asym = 0.0

                if self._long_closure_locked:
                    self._long_closure_locked = False
                    logger.info("[BLINK REJECT] Reopened from long closure lockout; cooling down.")
                    self._enter_cooldown(now, "long_closure_reopened")
                else:
                    flutter_triggered = self._record_closure_for_flutter(now)
                    if flutter_triggered:
                        logger.info(
                            "[BLINK REJECT] Flutter guard triggered (>%d closures in %.1fs).",
                            self.config.flutter_max_closures,
                            self.config.flutter_window_s,
                        )
                        self._enter_cooldown(now, "flutter_suppressed")
                    elif now < self._flutter_suppressed_until_s:
                        logger.info("[BLINK REJECT] Flutter guard suppression still active.")
                        self._enter_cooldown(now, "flutter_active")
                    elif asym >= self.config.asym_max:
                        logger.info(
                            "[BLINK REJECT] Wink/asymmetric closure (asym=%.3f >= asym_max=%.3f).",
                            asym,
                            self.config.asym_max,
                        )
                        if self.state in ("PENDING_ONE", "PENDING_TWO"):
                            self._enter_cooldown(now, "wink_cancelled_pending")
                        else:
                            self._last_event = "wink_ignored"
                    elif duration < self.config.min_dur_s:
                        logger.info(
                            "[BLINK REJECT] Too short / natural blink (dur=%.3fs < min_dur=%.3fs).",
                            duration,
                            self.config.min_dur_s,
                        )
                        if self.state in ("PENDING_ONE", "PENDING_TWO"):
                            self._enter_cooldown(now, "natural_cancelled_pending")
                        else:
                            self._last_event = "natural_ignored"
                    elif duration > self.config.max_dur_s:
                        logger.info(
                            "[BLINK REJECT] Too long (dur=%.3fs > max_dur=%.3fs).",
                            duration,
                            self.config.max_dur_s,
                        )
                        self._enter_cooldown(now, "long_closure_ignored")
                    elif peak < self.config.peak_min:
                        logger.info(
                            "[BLINK REJECT] Below peak threshold (peak=%.3f < peak_min=%.3f).",
                            peak,
                            self.config.peak_min,
                        )
                        if self.state in ("PENDING_ONE", "PENDING_TWO"):
                            self._enter_cooldown(now, "weak_blink_cancelled")
                        else:
                            self._last_event = "weak_blink_ignored"
                    elif self.state == "COOLDOWN":
                        logger.info(
                            "[BLINK REJECT] Ignored during COOLDOWN (%.3fs remaining).",
                            max(0.0, self._cooldown_until_s - now),
                        )
                    else:
                        # Valid deliberate blink!
                        if self.state == "IDLE":
                            self._set_state("PENDING_ONE", "valid_blink_1")
                            self._pending_deadline_s = closure_end + self.config.double_window_s
                            self._second_blink_started = False
                            self._last_event = "valid_blink_1"
                            logger.info(
                                "[BLINK CLASSIFIED] Valid blink #1 (dur=%.3fs, peak=%.3f); "
                                "waiting %.2fs for possible double-blink.",
                                duration,
                                peak,
                                self.config.double_window_s,
                            )
                        elif self.state == "PENDING_ONE" and self._second_blink_started:
                            self._set_state("PENDING_TWO", "valid_blink_2")
                            self._pending_deadline_s = None
                            self._second_blink_started = False
                            self._triple_deadline_s = closure_end + self.config.triple_window_s
                            self._last_event = "valid_blink_2"
                            logger.info(
                                "[BLINK CLASSIFIED] Valid blink #2 (dur=%.3fs, peak=%.3f); "
                                "confirming UP in %.2fs.",
                                duration,
                                peak,
                                self.config.triple_window_s,
                            )
                        elif self.state == "PENDING_TWO":
                            logger.info("[BLINK REJECT] 3rd blink completed in PENDING_TWO; cancelling.")
                            self._enter_cooldown(now, "triple_blink_cancelled")

        flutter_suppressed = now < self._flutter_suppressed_until_s
        if flutter_suppressed:
            hud_state = "Flutter Guard"
            hud_hint = "Suppressed briefly"
        elif self.state == "IDLE":
            hud_state = "Ready"
            hud_hint = "1x: Down | 2x: Up"
        elif self.state == "PENDING_ONE":
            hud_state = "Pending 1x"
            hud_hint = "Blink again for Up"
        elif self.state == "PENDING_TWO":
            hud_state = "Confirming 2x"
            hud_hint = "Scroll UP"
        elif self.state == "COOLDOWN":
            hud_state = "Cooldown"
            hud_hint = "Open eyes"
        else:
            hud_state = self.state
            hud_hint = ""

        return BlinkUpdateResult(
            state=self.state,
            scroll_direction=scroll_direction,
            scroll_notches=scroll_notches,
            left_score=l_smooth,
            right_score=r_smooth,
            eyes_closed=self._eyes_closed,
            last_event=self._last_event,
            low_fps_warning=False,
            flutter_suppressed=flutter_suppressed,
            hud_state=hud_state,
            hud_hint=hud_hint,
        )


class FaceTracker:
    """MediaPipe Tasks FaceLandmarker wrapper running in synchronous VIDEO mode."""

    def __init__(
        self,
        config: BlinkConfig | None = None,
        models_dir: Path = MODELS_DIR,
    ) -> None:
        self.config = config or BlinkConfig()
        model_path = FACE_MODEL_SPEC.local_path(models_dir)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Face model missing at {model_path}. "
                "Run `python -m touchless.model_downloader` first."
            )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.config.num_faces,
            min_face_detection_confidence=self.config.min_detection_confidence,
            min_face_presence_confidence=self.config.min_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=self.config.use_yaw_gate,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        self._closed = False

    def detect(self, rgb_frame: np.ndarray, timestamp_s: float) -> FaceSignalObservation:
        """Run FaceLandmarker on an RGB uint8 image and extract blink signals."""
        if self._closed:
            return FaceSignalObservation(False, 0.0, 0.0, 0.0)

        ts_ms = int(timestamp_s * 1000.0)
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not result.face_landmarks:
            return FaceSignalObservation(False, 0.0, 0.0, 0.0)

        raw_lms = result.face_landmarks[0]
        num_lms = len(raw_lms)

        left_ear_pts = [
            (float(raw_lms[i].x), float(raw_lms[i].y))
            for i in LEFT_EYE_EAR_INDICES
            if i < num_lms
        ]
        right_ear_pts = [
            (float(raw_lms[i].x), float(raw_lms[i].y))
            for i in RIGHT_EYE_EAR_INDICES
            if i < num_lms
        ]
        left_ear = (
            compute_eye_aspect_ratio(left_ear_pts, (0, 1, 2, 3, 4, 5))
            if len(left_ear_pts) == 6
            else 0.3
        )
        right_ear = (
            compute_eye_aspect_ratio(right_ear_pts, (0, 1, 2, 3, 4, 5))
            if len(right_ear_pts) == 6
            else 0.3
        )

        if self.config.signal_source == "ear" or not result.face_blendshapes:
            left_score = ear_to_closure_score(left_ear)
            right_score = ear_to_closure_score(right_ear)
        else:
            left_score, right_score = extract_blendshape_scores(result.face_blendshapes[0])

        yaw_deg = 0.0
        if result.facial_transformation_matrixes:
            yaw_deg = extract_yaw_degrees(result.facial_transformation_matrixes[0])

        left_contour = tuple(
            (float(raw_lms[i].x), float(raw_lms[i].y))
            for i in LEFT_EYE_CONTOUR_INDICES
            if i < num_lms
        )
        right_contour = tuple(
            (float(raw_lms[i].x), float(raw_lms[i].y))
            for i in RIGHT_EYE_CONTOUR_INDICES
            if i < num_lms
        )

        return FaceSignalObservation(
            face_present=True,
            left_score=left_score,
            right_score=right_score,
            yaw_deg=yaw_deg,
            left_contour=left_contour,
            right_contour=right_contour,
            left_ear=left_ear,
            right_ear=right_ear,
        )

    def close(self) -> None:
        """Unload MediaPipe FaceLandmarker resources cleanly."""
        if not self._closed:
            self._closed = True
            self._landmarker.close()

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
