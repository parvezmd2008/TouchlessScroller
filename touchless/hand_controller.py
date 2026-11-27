"""Hand tracking (MediaPipe HandLandmarker) and pure pinch-joystick logic.

The pure HandPinchLogic class takes normalized landmark tuples plus an explicit
monotonic timestamp so unit tests can drive it with synthetic sequences and no
webcam or OS automation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options

from touchless.config import HAND_MODEL_SPEC, MODELS_DIR, HandConfig
from touchless.filters import (
    ExponentialMovingAverage,
    HysteresisSwitch,
    compute_joystick_speed,
)

# Standard MediaPipe 21-keypoint hand indices used for pinch and scale estimation.
WRIST_IDX = 0
THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8
MIDDLE_MCP_IDX = 9

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class HandObservation:
    """Normalized 21 landmarks [(x, y), ...] and handedness confidence."""

    landmarks: tuple[tuple[float, float], ...]
    handedness_score: float = 1.0


@dataclass(frozen=True)
class HandUpdateResult:
    """Output produced by HandPinchLogic for one frame."""

    hand_present: bool
    engaged: bool
    pinch_ratio: float | None
    anchor_y: float | None
    current_y: float | None
    displacement: float
    velocity_notches_per_s: float
    just_engaged: bool
    just_released: bool
    glitch_rejected: bool
    locked_hand_index: int | None
    landmarks: tuple[tuple[float, float], ...] | None
    hud_state: str
    hud_hint: str


def _pixel_distance(
    p1: tuple[float, float],
    p2: tuple[float, float],
    width: int,
    height: int,
) -> float:
    """Compute distance between normalized points in aspect-corrected pixel space."""
    dx = (p1[0] - p2[0]) * float(width)
    dy = (p1[1] - p2[1]) * float(height)
    return math.hypot(dx, dy)


def compute_pinch_ratio(
    landmarks: Sequence[tuple[float, float]],
    width: int,
    height: int,
) -> float | None:
    """Return dist(L4, L8) / dist(L0, L9) in aspect-corrected pixel space."""
    if len(landmarks) < 10:
        return None
    hand_scale = _pixel_distance(
        landmarks[WRIST_IDX], landmarks[MIDDLE_MCP_IDX], width, height
    )
    if hand_scale < 1e-6:
        return None
    pinch_dist = _pixel_distance(
        landmarks[THUMB_TIP_IDX], landmarks[INDEX_TIP_IDX], width, height
    )
    return pinch_dist / hand_scale


class HandPinchLogic:
    """Pure stateful hand-lock + pinch-joystick controller with injectable time."""

    def __init__(self, config: HandConfig | None = None) -> None:
        self.config = config or HandConfig()
        self._ema_y = ExponentialMovingAverage(self.config.ema_alpha)
        self._pinch_switch = HysteresisSwitch(
            engage_threshold=self.config.pinch_engage_ratio,
            release_threshold=self.config.pinch_release_ratio,
            engage_frames=self.config.pinch_engage_frames,
            below_engages=True,
        )
        self._anchor_y: float | None = None
        self._previous_wrist: tuple[float, float] | None = None
        self._last_seen_time: float | None = None
        self._last_raw_mid_y: float | None = None
        self._last_sample_time: float | None = None

    @property
    def engaged(self) -> bool:
        """Return True while the pinch joystick is engaged."""
        return self._pinch_switch.engaged

    def reset(self) -> None:
        """Clear pinch, anchor, EMA, and hand-lock history."""
        self._pinch_switch.reset()
        self._ema_y.reset()
        self._anchor_y = None
        self._previous_wrist = None
        self._last_seen_time = None
        self._last_raw_mid_y = None
        self._last_sample_time = None

    def _select_hand(
        self,
        hands: Sequence[HandObservation],
    ) -> tuple[int, HandObservation] | None:
        """Select a single hand without flip-flopping when two hands are visible.

        If we previously locked onto a hand and a candidate remains close to its
        previous wrist position, stay locked onto the nearest candidate (breaking
        ties by handedness score). Otherwise pick the highest handedness score.
        """
        if not hands:
            return None

        if self._previous_wrist is not None:
            px, py = self._previous_wrist
            lock_radius = 0.25
            candidates_near_lock: list[tuple[float, float, int, HandObservation]] = []
            for idx, hand in enumerate(hands):
                if len(hand.landmarks) <= MIDDLE_MCP_IDX:
                    continue
                wx, wy = hand.landmarks[WRIST_IDX]
                dist = math.hypot(wx - px, wy - py)
                if dist <= lock_radius:
                    candidates_near_lock.append((dist, -hand.handedness_score, idx, hand))
            if candidates_near_lock:
                candidates_near_lock.sort(key=lambda item: (item[0], item[1]))
                _, _, idx, hand = candidates_near_lock[0]
                return idx, hand

        best_idx = -1
        best_hand: HandObservation | None = None
        best_key = (-1.0, float("-inf"))
        for idx, hand in enumerate(hands):
            if len(hand.landmarks) <= MIDDLE_MCP_IDX:
                continue
            dist_score = 0.0
            if self._previous_wrist is not None:
                wx, wy = hand.landmarks[WRIST_IDX]
                dist_score = -math.hypot(
                    wx - self._previous_wrist[0], wy - self._previous_wrist[1]
                )
            key = (hand.handedness_score, dist_score)
            if key > best_key:
                best_key = key
                best_idx = idx
                best_hand = hand

        if best_hand is None:
            return None
        return best_idx, best_hand

    def update(
        self,
        hands: Sequence[HandObservation],
        now: float,
        frame_width: int = 640,
        frame_height: int = 480,
        sensitivity: float = 1.0,
    ) -> HandUpdateResult:
        """Process detected hands at timestamp now (seconds) and return velocity."""
        selected = self._select_hand(hands)
        if selected is None:
            was_engaged = self._pinch_switch.engaged
            lost_long_enough = (
                self._last_seen_time is None
                or (now - self._last_seen_time) > self.config.tracking_loss_release_s
            )
            if lost_long_enough:
                # Mandatory re-pinch after tracking loss exceeds 150 ms.
                self.reset()
                return HandUpdateResult(
                    hand_present=False,
                    engaged=False,
                    pinch_ratio=None,
                    anchor_y=None,
                    current_y=None,
                    displacement=0.0,
                    velocity_notches_per_s=0.0,
                    just_engaged=False,
                    just_released=was_engaged,
                    glitch_rejected=False,
                    locked_hand_index=None,
                    landmarks=None,
                    hud_state="NO HAND",
                    hud_hint="Show hand to camera",
                )

            # Brief dropout <= 150 ms: fail-safe velocity=0 without losing anchor yet.
            return HandUpdateResult(
                hand_present=False,
                engaged=self._pinch_switch.engaged,
                pinch_ratio=None,
                anchor_y=self._anchor_y,
                current_y=self._ema_y.value,
                displacement=0.0,
                velocity_notches_per_s=0.0,
                just_engaged=False,
                just_released=False,
                glitch_rejected=False,
                locked_hand_index=None,
                landmarks=None,
                hud_state="Tracking brief loss",
                hud_hint="Hold steady",
            )

        locked_idx, hand = selected
        landmarks = tuple(hand.landmarks)
        self._last_seen_time = now
        self._previous_wrist = landmarks[WRIST_IDX]

        pinch_ratio = compute_pinch_ratio(landmarks, frame_width, frame_height)
        if pinch_ratio is None:
            was_engaged = self._pinch_switch.engaged
            self.reset()
            return HandUpdateResult(
                hand_present=True,
                engaged=False,
                pinch_ratio=None,
                anchor_y=None,
                current_y=None,
                displacement=0.0,
                velocity_notches_per_s=0.0,
                just_engaged=False,
                just_released=was_engaged,
                glitch_rejected=True,
                locked_hand_index=locked_idx,
                landmarks=landmarks,
                hud_state="Idle",
                hud_hint="Unreliable scale",
            )

        raw_mid_y = 0.5 * (
            landmarks[THUMB_TIP_IDX][1] + landmarks[INDEX_TIP_IDX][1]
        )

        # Reject physically implausible single-frame jumps as tracking glitches.
        if self._last_raw_mid_y is not None and self._last_sample_time is not None:
            dt = now - self._last_sample_time
            if dt > 1e-4:
                jump_speed = abs(raw_mid_y - self._last_raw_mid_y) / dt
                if jump_speed > self.config.max_hand_jump_per_s:
                    self._last_raw_mid_y = raw_mid_y
                    self._last_sample_time = now
                    return HandUpdateResult(
                        hand_present=True,
                        engaged=self._pinch_switch.engaged,
                        pinch_ratio=pinch_ratio,
                        anchor_y=self._anchor_y,
                        current_y=self._ema_y.value,
                        displacement=0.0,
                        velocity_notches_per_s=0.0,
                        just_engaged=False,
                        just_released=False,
                        glitch_rejected=True,
                        locked_hand_index=locked_idx,
                        landmarks=landmarks,
                        hud_state="Glitch Guard",
                        hud_hint="Stabilizing",
                    )

        self._last_raw_mid_y = raw_mid_y
        self._last_sample_time = now

        smoothed_y = self._ema_y.update(raw_mid_y)
        engaged, just_engaged, just_released = self._pinch_switch.update(pinch_ratio)

        if just_engaged:
            self._anchor_y = smoothed_y
        elif just_released or not engaged:
            self._anchor_y = None

        if not engaged or self._anchor_y is None:
            return HandUpdateResult(
                hand_present=True,
                engaged=False,
                pinch_ratio=pinch_ratio,
                anchor_y=None,
                current_y=smoothed_y,
                displacement=0.0,
                velocity_notches_per_s=0.0,
                just_engaged=False,
                just_released=just_released,
                glitch_rejected=False,
                locked_hand_index=locked_idx,
                landmarks=landmarks,
                hud_state="Idle",
                hud_hint="Pinch to Scroll",
            )

        displacement = self._anchor_y - smoothed_y
        if self.config.invert_direction:
            displacement = -displacement

        velocity = compute_joystick_speed(
            displacement=displacement,
            dead_zone=self.config.dead_zone,
            max_displacement=self.config.max_displacement,
            vmax=self.config.vmax_notches_per_s,
            gamma=self.config.speed_gamma,
            sensitivity=sensitivity,
        )

        if velocity > 0.0:
            hud_state = "Scrolling UP"
            hud_hint = f"{abs(velocity):.1f} n/s"
        elif velocity < 0.0:
            hud_state = "Scrolling DOWN"
            hud_hint = f"{abs(velocity):.1f} n/s"
        else:
            hud_state = "Grabbed"
            hud_hint = "Move up/down"

        return HandUpdateResult(
            hand_present=True,
            engaged=True,
            pinch_ratio=pinch_ratio,
            anchor_y=self._anchor_y,
            current_y=smoothed_y,
            displacement=displacement,
            velocity_notches_per_s=velocity,
            just_engaged=just_engaged,
            just_released=False,
            glitch_rejected=False,
            locked_hand_index=locked_idx,
            landmarks=landmarks,
            hud_state=hud_state,
            hud_hint=hud_hint,
        )


class HandTracker:
    """MediaPipe Tasks HandLandmarker wrapper running in synchronous VIDEO mode."""

    def __init__(
        self,
        config: HandConfig | None = None,
        models_dir: Path = MODELS_DIR,
    ) -> None:
        self.config = config or HandConfig()
        model_path = HAND_MODEL_SPEC.local_path(models_dir)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Hand model missing at {model_path}. "
                "Run `python -m touchless.model_downloader` first."
            )

        options = vision.HandLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.config.num_hands,
            min_hand_detection_confidence=self.config.min_detection_confidence,
            min_hand_presence_confidence=self.config.min_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        self._closed = False

    def detect(self, rgb_frame: np.ndarray, timestamp_s: float) -> list[HandObservation]:
        """Run HandLandmarker on an RGB uint8 image with strictly increasing ms."""
        if self._closed:
            return []

        ts_ms = int(timestamp_s * 1000.0)
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        observations: list[HandObservation] = []
        if not result.hand_landmarks:
            return observations

        for idx, hand_lms in enumerate(result.hand_landmarks):
            score = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                score = float(result.handedness[idx][0].score)
            points = tuple((float(lm.x), float(lm.y)) for lm in hand_lms)
            observations.append(HandObservation(landmarks=points, handedness_score=score))

        return observations

    def close(self) -> None:
        """Unload MediaPipe HandLandmarker resources cleanly."""
        if not self._closed:
            self._closed = True
            self._landmarker.close()

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
