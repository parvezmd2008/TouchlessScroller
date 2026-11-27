"""Guided 3-stage blink calibration wizard for Touchless Scroller.

Runs three timed stages using the live webcam and FaceLandmarker:
  1. 5 s open-eye baseline while looking naturally at the screen.
  2. 10 s natural blinking while reading.
  3. 5 firm deliberate blinks.
Computes personalized thresholds and saves calibration.json for main.py.
"""

from __future__ import annotations

import time
from typing import Sequence

import cv2
import numpy as np

from touchless.blink_controller import (
    FaceTracker,
    compute_calibration_thresholds,
)
from touchless.camera import CameraStream
from touchless.config import (
    CALIBRATION_PATH,
    AppConfig,
    load_settings,
    save_calibration,
)
from touchless.model_downloader import ensure_models

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_stage_hud(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    remaining_s: float | None,
    l_score: float,
    r_score: float,
    face_present: bool,
) -> None:
    """Render clean calibration prompt overlay."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 72), (15, 15, 15), -1)
    cv2.putText(frame, title, (14, 26), FONT, 0.62, (80, 230, 120), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (14, 54), FONT, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
    if remaining_s is not None:
        cv2.putText(
            frame,
            f"{max(0.0, remaining_s):4.1f}s",
            (w - 82, 34),
            FONT,
            0.7,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )

    face_text = (
        f"L:{l_score:.2f}  R:{r_score:.2f}" if face_present else "NO FACE DETECTED"
    )
    color = (240, 240, 240) if face_present else (60, 75, 245)
    cv2.rectangle(frame, (0, h - 30), (w, h), (15, 15, 15), -1)
    cv2.putText(
        frame,
        f"{face_text}   |   Press Q to cancel",
        (14, h - 10),
        FONT,
        0.46,
        color,
        1,
        cv2.LINE_AA,
    )


def _extract_closures(
    timestamps: Sequence[float],
    scores: Sequence[float],
    threshold: float,
    min_ms: float = 0.05,
) -> tuple[list[float], list[float]]:
    """Measure closure durations and peak scores above threshold."""
    durations: list[float] = []
    peaks: list[float] = []
    in_closure = False
    start_t = 0.0
    peak = 0.0

    for t, s in zip(timestamps, scores):
        if not in_closure:
            if s > threshold:
                in_closure = True
                start_t = t
                peak = s
        else:
            peak = max(peak, s)
            if s <= threshold * 0.7:
                dur = t - start_t
                if dur >= min_ms:
                    durations.append(dur)
                    peaks.append(peak)
                in_closure = False
                peak = 0.0
    return durations, peaks


def run_calibration(config: AppConfig | None = None) -> int:
    """Execute the interactive 3-stage blink calibration wizard."""
    cfg = config or load_settings()
    ensure_models()

    window_title = "Touchless Scroller - Blink Calibration"
    open_samples: list[float] = []
    nat_times: list[float] = []
    nat_scores: list[float] = []
    delib_times: list[float] = []
    delib_scores: list[float] = []

    with CameraStream(cfg.camera) as camera, FaceTracker(cfg.blink) as tracker:
        try:
            cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(window_title, cv2.WND_PROP_TOPMOST, 1)

            def collect_stage(
                title: str,
                subtitle: str,
                duration_s: float,
                target_deliberate_blinks: int = 0,
            ) -> tuple[list[float], list[float], bool]:
                stage_times: list[float] = []
                stage_scores: list[float] = []
                stage_start = time.monotonic()
                last_id = -1
                in_blink = False
                blink_count = 0

                while True:
                    now = time.monotonic()
                    elapsed = now - stage_start
                    if target_deliberate_blinks == 0 and elapsed >= duration_s:
                        return stage_times, stage_scores, True
                    if target_deliberate_blinks > 0 and blink_count >= target_deliberate_blinks:
                        return stage_times, stage_scores, True

                    packet = camera.read_latest()
                    if packet.frame is not None and packet.frame_id != last_id:
                        last_id = packet.frame_id
                        mirrored = cv2.flip(packet.frame, 1)
                        rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
                        obs = tracker.detect(rgb, packet.timestamp_s)

                        if obs.face_present:
                            avg_score = 0.5 * (obs.left_score + obs.right_score)
                            stage_times.append(packet.timestamp_s)
                            stage_scores.append(avg_score)
                            if target_deliberate_blinks > 0:
                                if not in_blink and avg_score > 0.48:
                                    in_blink = True
                                elif in_blink and avg_score < 0.25:
                                    in_blink = False
                                    blink_count += 1

                        sub = (
                            f"{subtitle} ({blink_count}/{target_deliberate_blinks})"
                            if target_deliberate_blinks > 0
                            else subtitle
                        )
                        remaining = (
                            None
                            if target_deliberate_blinks > 0
                            else max(0.0, duration_s - elapsed)
                        )
                        _draw_stage_hud(
                            mirrored,
                            title,
                            sub,
                            remaining,
                            obs.left_score,
                            obs.right_score,
                            obs.face_present,
                        )
                        cv2.imshow(window_title, mirrored)

                    key = cv2.waitKey(10) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        return stage_times, stage_scores, False

            print("[Stage 1/3] Look naturally at the screen for 5 seconds...")
            _, s1_scores, ok = collect_stage(
                "Stage 1/3: Open-Eye Baseline",
                "Look naturally at the screen without squinting",
                duration_s=5.0,
            )
            if not ok:
                print("Calibration cancelled.")
                return 1
            open_samples = s1_scores

            print("[Stage 2/3] Blink naturally for 10 seconds...")
            nat_times, nat_scores, ok = collect_stage(
                "Stage 2/3: Natural Blinks",
                "Blink normally as if reading a document",
                duration_s=10.0,
            )
            if not ok:
                print("Calibration cancelled.")
                return 1

            print("[Stage 3/3] Perform 5 firm deliberate blinks...")
            delib_times, delib_scores, ok = collect_stage(
                "Stage 3/3: Deliberate Blinks",
                "Perform 5 firm deliberate blinks",
                duration_s=30.0,
                target_deliberate_blinks=5,
            )
            if not ok:
                print("Calibration cancelled.")
                return 1

        finally:
            cv2.destroyAllWindows()

    open_p95 = float(np.percentile(open_samples, 95)) if open_samples else 0.15
    detect_thresh = max(0.32, open_p95 + 0.12)
    nat_durs, nat_peaks = _extract_closures(nat_times, nat_scores, detect_thresh)
    delib_durs, delib_peaks = _extract_closures(delib_times, delib_scores, detect_thresh)

    calibrated = compute_calibration_thresholds(
        open_samples=open_samples,
        natural_durations_s=nat_durs,
        natural_peaks=nat_peaks,
        deliberate_durations_s=delib_durs,
        deliberate_peaks=delib_peaks,
    )
    saved_path = save_calibration(calibrated, CALIBRATION_PATH)
    print(f"[DONE] Saved calibration to {saved_path}:")
    print(
        f"  t_open={calibrated.t_open:.3f}, t_close={calibrated.t_close:.3f}, "
        f"min_dur={calibrated.min_dur_s:.3f}s, max_dur={calibrated.max_dur_s:.3f}s, "
        f"peak_min={calibrated.peak_min:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_calibration())
