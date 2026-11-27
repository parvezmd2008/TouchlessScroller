"""Pure-logic unit tests for the blink FSM, calibration math, and EAR fallback."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from touchless.blink_controller import (
    BlinkStateMachine,
    compute_calibration_thresholds,
    compute_eye_aspect_ratio,
)
from touchless.config import BlinkConfig


def _make_config() -> BlinkConfig:
    return BlinkConfig(
        ema_alpha=1.0,  # Exact deterministic signal edges in unit tests.
        t_close=0.50,
        t_open=0.25,
        peak_min=0.55,
        asym_max=0.35,
        min_dur_s=0.12,
        max_dur_s=0.60,
        double_window_s=0.55,
        triple_window_s=0.30,
        cooldown_s=0.60,
        flutter_max_closures=4,
        flutter_window_s=3.0,
        flutter_suppress_s=5.0,
        scroll_notches=3,
        use_adaptive_baseline=False,
        use_yaw_gate=False,
    )


def _feed_interval(
    fsm: BlinkStateMachine,
    start_t: float,
    end_t: float,
    step_s: float,
    left: float,
    right: float,
    face_present: bool = True,
    fps: float = 30.0,
) -> list[str]:
    events: list[str] = []
    t = start_t
    while t <= end_t + 1e-9:
        res = fsm.update(left, right, face_present=face_present, now=t, fps=fps)
        if res.scroll_direction is not None:
            events.append(f"{res.scroll_direction}:{res.scroll_notches}")
        t += step_s
    return events


def test_single_deliberate_blink_fires_down_after_window() -> None:
    fsm = BlinkStateMachine(_make_config())
    assert _feed_interval(fsm, 0.00, 0.08, 0.02, 0.05, 0.05) == []
    # Deliberate blink lasting ~0.22 s.
    assert _feed_interval(fsm, 0.10, 0.30, 0.02, 0.85, 0.85) == []
    assert _feed_interval(fsm, 0.32, 0.84, 0.02, 0.05, 0.05) == []
    # Window passes at 0.32 + 0.55 = 0.87.
    events = _feed_interval(fsm, 0.86, 0.92, 0.02, 0.05, 0.05)
    assert events == ["DOWN:3"]


def test_double_deliberate_blink_fires_up_and_no_down() -> None:
    fsm = BlinkStateMachine(_make_config())
    events: list[str] = []
    events += _feed_interval(fsm, 0.00, 0.08, 0.02, 0.05, 0.05)
    events += _feed_interval(fsm, 0.10, 0.30, 0.02, 0.85, 0.85)  # Blink 1
    events += _feed_interval(fsm, 0.32, 0.48, 0.02, 0.05, 0.05)
    events += _feed_interval(fsm, 0.50, 0.70, 0.02, 0.85, 0.85)  # Blink 2
    events += _feed_interval(fsm, 0.72, 1.15, 0.02, 0.05, 0.05)
    assert events == ["UP:3"]


def test_triple_blink_gives_nothing() -> None:
    fsm = BlinkStateMachine(_make_config())
    events: list[str] = []
    events += _feed_interval(fsm, 0.00, 0.06, 0.02, 0.05, 0.05)
    events += _feed_interval(fsm, 0.08, 0.24, 0.02, 0.85, 0.85)  # Blink 1
    events += _feed_interval(fsm, 0.26, 0.36, 0.02, 0.05, 0.05)
    events += _feed_interval(fsm, 0.38, 0.54, 0.02, 0.85, 0.85)  # Blink 2
    events += _feed_interval(fsm, 0.56, 0.66, 0.02, 0.05, 0.05)
    events += _feed_interval(fsm, 0.68, 0.84, 0.02, 0.85, 0.85)  # Blink 3 cancels
    events += _feed_interval(fsm, 0.86, 1.80, 0.02, 0.05, 0.05)
    assert events == []


def test_natural_long_and_wink_give_nothing() -> None:
    # Natural short blink (< 0.12 s)
    fsm_nat = BlinkStateMachine(_make_config())
    events_nat = _feed_interval(fsm_nat, 0.00, 0.04, 0.02, 0.05, 0.05)
    events_nat += _feed_interval(fsm_nat, 0.06, 0.12, 0.02, 0.85, 0.85)  # 0.08 s
    events_nat += _feed_interval(fsm_nat, 0.14, 1.00, 0.02, 0.05, 0.05)
    assert events_nat == []

    # Long closure (> 0.60 s)
    fsm_long = BlinkStateMachine(_make_config())
    events_long = _feed_interval(fsm_long, 0.00, 0.04, 0.02, 0.05, 0.05)
    events_long += _feed_interval(fsm_long, 0.06, 0.80, 0.02, 0.85, 0.85)
    events_long += _feed_interval(fsm_long, 0.82, 1.80, 0.02, 0.05, 0.05)
    assert events_long == []

    # Wink (left closed, right open -> |L - R| >= 0.35)
    fsm_wink = BlinkStateMachine(_make_config())
    events_wink = _feed_interval(fsm_wink, 0.00, 0.04, 0.02, 0.05, 0.05)
    events_wink += _feed_interval(fsm_wink, 0.06, 0.28, 0.02, 0.90, 0.10)
    events_wink += _feed_interval(fsm_wink, 0.30, 1.20, 0.02, 0.05, 0.05)
    assert events_wink == []


def test_face_loss_mid_pending_cancels_scroll() -> None:
    fsm = BlinkStateMachine(_make_config())
    events = _feed_interval(fsm, 0.00, 0.04, 0.02, 0.05, 0.05)
    events += _feed_interval(fsm, 0.06, 0.26, 0.02, 0.85, 0.85)
    events += _feed_interval(fsm, 0.28, 0.36, 0.02, 0.05, 0.05)
    assert fsm.state == "PENDING_ONE"

    # Face disappears before deadline.
    events += _feed_interval(fsm, 0.38, 1.20, 0.02, 0.0, 0.0, face_present=False)
    assert fsm.state == "NO_FACE"
    assert events == []


def test_cooldown_and_flutter_guard_and_low_fps() -> None:
    # Cooldown blocks immediate repeats right after firing DOWN.
    fsm = BlinkStateMachine(_make_config())
    events: list[str] = []
    events += _feed_interval(fsm, 0.00, 0.04, 0.02, 0.05, 0.05)
    events += _feed_interval(fsm, 0.06, 0.26, 0.02, 0.85, 0.85)
    events += _feed_interval(fsm, 0.28, 0.86, 0.02, 0.05, 0.05)
    assert events == ["DOWN:3"]
    assert fsm.state == "COOLDOWN"

    # Blink immediately inside 0.60 s cooldown is ignored.
    events_cd = _feed_interval(fsm, 0.88, 1.08, 0.02, 0.85, 0.85)
    events_cd += _feed_interval(fsm, 1.10, 2.00, 0.02, 0.05, 0.05)
    assert events_cd == []

    # Flutter guard: > 4 closures in 3 seconds suppresses output for 5 seconds.
    fsm_flt = BlinkStateMachine(_make_config())
    t = 0.0
    flt_events: list[str] = []
    flt_events += _feed_interval(fsm_flt, t, t + 0.04, 0.02, 0.05, 0.05)
    t = 0.06
    for _ in range(5):
        flt_events += _feed_interval(fsm_flt, t, t + 0.14, 0.02, 0.85, 0.85)
        flt_events += _feed_interval(fsm_flt, t + 0.16, t + 0.24, 0.02, 0.05, 0.05)
        t += 0.26
    res_sup = fsm_flt.update(0.05, 0.05, face_present=True, now=t + 0.1)
    assert res_sup.flutter_suppressed

    # Low FPS (<15) disables blink scrolling.
    fsm_fps = BlinkStateMachine(_make_config())
    low_fps_events = _feed_interval(fsm_fps, 0.0, 0.04, 0.02, 0.05, 0.05, fps=12.0)
    low_fps_events += _feed_interval(fsm_fps, 0.06, 0.28, 0.02, 0.85, 0.85, fps=12.0)
    low_fps_events += _feed_interval(fsm_fps, 0.30, 1.10, 0.02, 0.05, 0.05, fps=12.0)
    assert low_fps_events == []


def test_calibration_math_and_ear_helper() -> None:
    cal = compute_calibration_thresholds(
        open_samples=[0.08, 0.10, 0.12, 0.11, 0.14],
        natural_durations_s=[0.08, 0.09, 0.10],
        natural_peaks=[0.65, 0.70],
        deliberate_durations_s=[0.24, 0.28, 0.32, 0.30, 0.26],
        deliberate_peaks=[0.88, 0.92, 0.90, 0.89, 0.91],
    )
    assert 0.08 <= cal.t_open < cal.t_close <= 0.85
    assert 0.120 <= cal.min_dur_s <= 0.350
    assert cal.min_dur_s < cal.max_dur_s <= 0.900

    # Synthetic open eye landmarks vs closed eye landmarks.
    open_pts = [(0.0, 0.5), (0.3, 0.65), (0.7, 0.65), (1.0, 0.5), (0.7, 0.35), (0.3, 0.35)]
    closed_pts = [(0.0, 0.5), (0.3, 0.52), (0.7, 0.52), (1.0, 0.5), (0.7, 0.48), (0.3, 0.48)]
    ear_open = compute_eye_aspect_ratio(open_pts, (0, 1, 2, 3, 4, 5))
    ear_closed = compute_eye_aspect_ratio(closed_pts, (0, 1, 2, 3, 4, 5))
    assert ear_open > ear_closed


if __name__ == "__main__":
    test_single_deliberate_blink_fires_down_after_window()
    test_double_deliberate_blink_fires_up_and_no_down()
    test_triple_blink_gives_nothing()
    test_natural_long_and_wink_give_nothing()
    test_face_loss_mid_pending_cancels_scroll()
    test_cooldown_and_flutter_guard_and_low_fps()
    test_calibration_math_and_ear_helper()
    print("[PASS] All 7 blink FSM & calibration unit tests passed.")
