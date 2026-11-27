"""OpenCV HUD and visual feedback renderer.

This module owns all cv2 drawing calls. It keeps rendering fast (no large
alpha-blended regions) and draws the top-left [MODE] state (hint) banner plus
hand joystick bars, eye contours, sensitivity bar, FPS, and warnings.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from touchless.blink_controller import BlinkUpdateResult, FaceSignalObservation
from touchless.config import BlinkConfig, HandConfig
from touchless.hand_controller import (
    HAND_CONNECTIONS,
    INDEX_TIP_IDX,
    THUMB_TIP_IDX,
    HandUpdateResult,
)

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_BG = (15, 15, 15)
COLOR_WHITE = (245, 245, 245)
COLOR_GREEN = (70, 220, 90)
COLOR_AMBER = (0, 185, 255)
COLOR_RED = (60, 75, 245)
COLOR_GREY = (155, 155, 155)
COLOR_CYAN = (235, 200, 60)


@dataclass(frozen=True)
class HudTelemetry:
    """Lightweight frame telemetry rendered in the HUD and optional debug strip."""

    fps: float
    capture_ms: float
    inference_ms: float
    logic_ms: float
    draw_ms: float
    brightness: float
    low_brightness_threshold: float
    sensitivity: float
    min_sensitivity: float
    max_sensitivity: float
    dry_run: bool
    debug_overlay: bool
    show_mouse_tip: bool = True


def format_banner_text(mode_label: str, state: str, hint: str) -> str:
    """Build the standardized [MODE] state (hint) top-left banner string."""
    if hint:
        return f"[{mode_label}] {state} ({hint})"
    return f"[{mode_label}] {state}"


def draw_banner(
    frame: np.ndarray,
    text: str,
    accent_color: tuple[int, int, int] = COLOR_WHITE,
) -> None:
    """Draw a high-contrast black banner at the top-left of the preview."""
    height, width = frame.shape[:2]
    banner_w = min(width, max(380, int(len(text) * 10.5) + 28))
    cv2.rectangle(frame, (0, 0), (banner_w, 34), COLOR_BG, -1)
    cv2.rectangle(frame, (0, 0), (4, 34), accent_color, -1)
    cv2.putText(frame, text, (12, 23), FONT, 0.54, COLOR_WHITE, 1, cv2.LINE_AA)


def draw_hand_feedback(
    frame: np.ndarray,
    hand_res: HandUpdateResult,
    hand_cfg: HandConfig,
    debug_overlay: bool,
) -> None:
    """Draw thumb-index pinch line, optional skeleton, and vertical joystick bar."""
    h, w = frame.shape[:2]

    if hand_res.landmarks:
        lms = hand_res.landmarks
        if debug_overlay:
            for a, b in HAND_CONNECTIONS:
                pa = (int(lms[a][0] * w), int(lms[a][1] * h))
                pb = (int(lms[b][0] * w), int(lms[b][1] * h))
                cv2.line(frame, pa, pb, (90, 90, 90), 1, cv2.LINE_AA)
            for lm in lms:
                cv2.circle(frame, (int(lm[0] * w), int(lm[1] * h)), 2, COLOR_CYAN, -1)

        p4 = (int(lms[THUMB_TIP_IDX][0] * w), int(lms[THUMB_TIP_IDX][1] * h))
        p8 = (int(lms[INDEX_TIP_IDX][0] * w), int(lms[INDEX_TIP_IDX][1] * h))
        line_color = COLOR_GREEN if hand_res.engaged else COLOR_GREY
        cv2.line(frame, p4, p8, line_color, 3 if hand_res.engaged else 2, cv2.LINE_AA)
        cv2.circle(frame, p4, 6, line_color, -1)
        cv2.circle(frame, p8, 6, line_color, -1)

        if hand_res.anchor_y is not None:
            anchor_px = int(hand_res.anchor_y * h)
            mid_x = int(0.5 * (p4[0] + p8[0]))
            cv2.line(
                frame,
                (max(0, mid_x - 24), anchor_px),
                (min(w - 1, mid_x + 24), anchor_px),
                COLOR_AMBER,
                2,
                cv2.LINE_AA,
            )

    # Compact vertical joystick bar on the right edge.
    bar_x = w - 26
    bar_top = 60
    bar_bottom = h - 60
    bar_mid = (bar_top + bar_bottom) // 2
    half_span = (bar_bottom - bar_top) // 2
    cv2.rectangle(frame, (bar_x - 6, bar_top), (bar_x + 6, bar_bottom), COLOR_BG, -1)
    cv2.rectangle(frame, (bar_x - 6, bar_top), (bar_x + 6, bar_bottom), COLOR_GREY, 1)
    cv2.line(frame, (bar_x - 10, bar_mid), (bar_x + 10, bar_mid), COLOR_AMBER, 1)

    if hand_res.engaged and hand_cfg.max_displacement > 0:
        norm_disp = max(
            -1.0, min(1.0, hand_res.displacement / hand_cfg.max_displacement)
        )
        knob_y = int(bar_mid - norm_disp * half_span)
        knob_color = COLOR_GREEN if abs(hand_res.velocity_notches_per_s) > 0 else COLOR_AMBER
        cv2.circle(frame, (bar_x, knob_y), 6, knob_color, -1)


def draw_blink_feedback(
    frame: np.ndarray,
    face_obs: FaceSignalObservation | None,
    blink_res: BlinkUpdateResult | None,
    blink_cfg: BlinkConfig,
) -> None:
    """Draw eye contour dots and a compact L/R closure bar meter."""
    h, w = frame.shape[:2]

    if face_obs is not None and face_obs.face_present:
        eye_color = (
            COLOR_AMBER
            if (blink_res is not None and blink_res.eyes_closed)
            else COLOR_GREEN
        )
        for pt in face_obs.left_contour + face_obs.right_contour:
            cv2.circle(frame, (int(pt[0] * w), int(pt[1] * h)), 2, eye_color, -1)

    # Compact L/R eye closure meters on the right side.
    meter_x = w - 58
    meter_top = 70
    meter_h = 110
    l_val = blink_res.left_score if blink_res is not None else 0.0
    r_val = blink_res.right_score if blink_res is not None else 0.0

    for offset_x, label, score in ((0, "L", l_val), (24, "R", r_val)):
        x0 = meter_x + offset_x
        y_bottom = meter_top + meter_h
        cv2.rectangle(frame, (x0, meter_top), (x0 + 16, y_bottom), COLOR_BG, -1)
        cv2.rectangle(frame, (x0, meter_top), (x0 + 16, y_bottom), COLOR_GREY, 1)

        fill_h = int(max(0.0, min(1.0, score)) * meter_h)
        fill_color = COLOR_AMBER if score >= blink_cfg.t_close else COLOR_CYAN
        if fill_h > 0:
            cv2.rectangle(
                frame, (x0 + 1, y_bottom - fill_h), (x0 + 15, y_bottom - 1), fill_color, -1
            )

        t_close_y = y_bottom - int(max(0.0, min(1.0, blink_cfg.t_close)) * meter_h)
        cv2.line(frame, (x0 - 2, t_close_y), (x0 + 18, t_close_y), COLOR_RED, 1)
        cv2.putText(frame, label, (x0 + 3, y_bottom + 16), FONT, 0.42, COLOR_WHITE, 1)


def draw_footer_and_warnings(
    frame: np.ndarray,
    telemetry: HudTelemetry,
    hand_res: HandUpdateResult | None = None,
    blink_res: BlinkUpdateResult | None = None,
) -> None:
    """Draw sensitivity bar, FPS, low-light/low-FPS warnings, and optional debug stats."""
    h, w = frame.shape[:2]

    # Bottom status bar.
    cv2.rectangle(frame, (0, h - 28), (w, h), COLOR_BG, -1)

    sens_norm = (telemetry.sensitivity - telemetry.min_sensitivity) / max(
        0.01, telemetry.max_sensitivity - telemetry.min_sensitivity
    )
    sens_norm = max(0.0, min(1.0, sens_norm))
    cv2.putText(
        frame,
        f"Sens {telemetry.sensitivity:.2f}x",
        (10, h - 9),
        FONT,
        0.44,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )
    bar_x0 = 105
    bar_w = 90
    cv2.rectangle(frame, (bar_x0, h - 18), (bar_x0 + bar_w, h - 10), COLOR_GREY, 1)
    cv2.rectangle(
        frame,
        (bar_x0 + 1, h - 17),
        (bar_x0 + 1 + int((bar_w - 2) * sens_norm), h - 11),
        COLOR_GREEN,
        -1,
    )

    dry_tag = " [DRY-RUN]" if telemetry.dry_run else ""
    fps_text = f"FPS {telemetry.fps:4.1f}{dry_tag}"
    cv2.putText(
        frame,
        fps_text,
        (w - 175 if telemetry.dry_run else w - 95, h - 9),
        FONT,
        0.45,
        COLOR_AMBER if telemetry.dry_run else COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )

    if telemetry.show_mouse_tip:
        cv2.putText(
            frame,
            "Hover mouse over PDF/page to scroll",
            (205, h - 9),
            FONT,
            0.40,
            COLOR_GREY,
            1,
            cv2.LINE_AA,
        )

    # Warnings stack just under the top banner.
    warn_y = 54
    if telemetry.brightness < telemetry.low_brightness_threshold:
        cv2.putText(
            frame,
            f"LOW LIGHT ({telemetry.brightness:.0f}) - tracking may degrade",
            (10, warn_y),
            FONT,
            0.48,
            COLOR_RED,
            1,
            cv2.LINE_AA,
        )
        warn_y += 20

    if blink_res is not None and blink_res.low_fps_warning:
        cv2.putText(
            frame,
            "LOW FPS (<15) - blink scrolling disabled",
            (10, warn_y),
            FONT,
            0.48,
            COLOR_RED,
            1,
            cv2.LINE_AA,
        )
        warn_y += 20

    if telemetry.debug_overlay:
        perf_text = (
            f"cap:{telemetry.capture_ms:.1f}ms "
            f"inf:{telemetry.inference_ms:.1f}ms "
            f"log:{telemetry.logic_ms:.1f}ms "
            f"draw:{telemetry.draw_ms:.1f}ms"
        )
        cv2.putText(
            frame, perf_text, (10, h - 36), FONT, 0.43, COLOR_CYAN, 1, cv2.LINE_AA
        )
        if hand_res is not None:
            ratio_str = (
                f"{hand_res.pinch_ratio:.3f}" if hand_res.pinch_ratio is not None else "--"
            )
            dbg = (
                f"ratio:{ratio_str} disp:{hand_res.displacement:+.3f} "
                f"vel:{hand_res.velocity_notches_per_s:+.1f} n/s"
            )
            cv2.putText(frame, dbg, (10, h - 54), FONT, 0.43, COLOR_CYAN, 1, cv2.LINE_AA)
        elif blink_res is not None:
            dbg = (
                f"L:{blink_res.left_score:.2f} R:{blink_res.right_score:.2f} "
                f"state:{blink_res.state} ev:{blink_res.last_event}"
            )
            cv2.putText(frame, dbg, (10, h - 54), FONT, 0.43, COLOR_CYAN, 1, cv2.LINE_AA)
