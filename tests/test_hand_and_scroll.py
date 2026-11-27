"""Pure-logic unit tests for hand pinch joystick and ScrollController safety."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from touchless.config import HandConfig, ScrollConfig
from touchless.hand_controller import HandObservation, HandPinchLogic
from touchless.scroll_controller import ScrollController


def _make_hand(
    pinch_ratio: float,
    mid_y: float = 0.50,
    wrist_x: float = 0.50,
    wrist_y: float = 0.70,
    handedness_score: float = 0.95,
) -> HandObservation:
    """Create a synthetic 21-point normalized hand with exact pinch_ratio on 1:1 grid."""
    pts: list[tuple[float, float]] = [(wrist_x, wrist_y) for _ in range(21)]
    scale = 0.20
    pts[0] = (wrist_x, wrist_y)
    pts[9] = (wrist_x, wrist_y - scale)  # dist(L0, L9) = 0.20 in 1:1 aspect
    half_gap = 0.5 * pinch_ratio * scale
    pts[4] = (wrist_x - 0.01, mid_y - half_gap)
    pts[8] = (wrist_x + 0.01, mid_y + half_gap)
    # Adjust vertically only when testing pure 1D pinch distance:
    pts[4] = (wrist_x, mid_y - half_gap)
    pts[8] = (wrist_x, mid_y + half_gap)
    return HandObservation(landmarks=tuple(pts), handedness_score=handedness_score)


def test_hysteresis_does_not_flicker_near_threshold() -> None:
    logic = HandPinchLogic(HandConfig(ema_alpha=1.0))
    t = 0.0

    # Engage requires ratio < 0.22 for 3 consecutive frames.
    for _ in range(2):
        res = logic.update([_make_hand(0.18)], now=t, frame_width=500, frame_height=500)
        assert not res.engaged
        t += 0.03

    res = logic.update([_make_hand(0.18)], now=t, frame_width=500, frame_height=500)
    assert res.engaged

    # Oscillate between 0.24 and 0.36 (inside hysteresis gap [0.22, 0.38]): stays engaged.
    for ratio in (0.25, 0.35, 0.23, 0.37, 0.30):
        t += 0.03
        res = logic.update([_make_hand(ratio)], now=t, frame_width=500, frame_height=500)
        assert res.engaged

    # Cross > 0.38: releases immediately.
    t += 0.03
    res = logic.update([_make_hand(0.42)], now=t, frame_width=500, frame_height=500)
    assert not res.engaged
    assert res.velocity_notches_per_s == 0.0


def test_dead_zone_holds_zero_and_speed_grows_monotonically() -> None:
    logic = HandPinchLogic(HandConfig(ema_alpha=1.0, dead_zone=0.03, max_displacement=0.20))
    t = 0.0
    for _ in range(3):
        logic.update([_make_hand(0.15, mid_y=0.50)], now=t, frame_width=500, frame_height=500)
        t += 0.04

    # Move within dead zone (0.50 -> 0.48, d=+0.02 < 0.03): zero output.
    res_dz = logic.update([_make_hand(0.15, mid_y=0.48)], now=t, frame_width=500, frame_height=500)
    assert res_dz.velocity_notches_per_s == 0.0

    # Move progressively upward above anchor -> positive speed grows monotonically.
    speeds: list[float] = []
    for y in (0.45, 0.41, 0.36, 0.30):
        t += 0.05
        res = logic.update([_make_hand(0.15, mid_y=y)], now=t, frame_width=500, frame_height=500)
        assert res.velocity_notches_per_s > 0.0
        speeds.append(res.velocity_notches_per_s)
    assert speeds == sorted(speeds) and len(set(speeds)) == len(speeds)


def test_release_and_tracking_loss_zero_output_and_require_repinch() -> None:
    logic = HandPinchLogic(HandConfig(ema_alpha=1.0, tracking_loss_release_s=0.15))
    t = 0.0
    for _ in range(3):
        logic.update([_make_hand(0.15, mid_y=0.50)], now=t, frame_width=500, frame_height=500)
        t += 0.04

    # Scroll actively.
    res = logic.update([_make_hand(0.15, mid_y=0.38)], now=t, frame_width=500, frame_height=500)
    assert res.velocity_notches_per_s > 0.0

    # Brief loss (< 150ms): zero output immediately.
    t += 0.05
    res_brief = logic.update([], now=t, frame_width=500, frame_height=500)
    assert res_brief.velocity_notches_per_s == 0.0

    # Loss > 150ms: resets lock and requires fresh 3-frame pinch.
    t += 0.20
    res_lost = logic.update([], now=t, frame_width=500, frame_height=500)
    assert not res_lost.engaged
    assert res_lost.velocity_notches_per_s == 0.0

    # First pinched frame back after loss does NOT engage yet (needs 3 frames).
    t += 0.03
    res_back = logic.update([_make_hand(0.15, mid_y=0.38)], now=t, frame_width=500, frame_height=500)
    assert not res_back.engaged
    assert res_back.velocity_notches_per_s == 0.0


def test_two_hand_lock_does_not_flip_flop() -> None:
    logic = HandPinchLogic(HandConfig())
    hand_left = _make_hand(0.5, wrist_x=0.25, wrist_y=0.70, handedness_score=0.96)
    hand_right = _make_hand(0.5, wrist_x=0.75, wrist_y=0.70, handedness_score=0.90)

    res1 = logic.update([hand_left, hand_right], now=0.0, frame_width=640, frame_height=480)
    assert res1.locked_hand_index == 0

    # Even if right hand temporarily reports higher score, stay locked onto left hand.
    hand_left_moved = _make_hand(0.5, wrist_x=0.27, wrist_y=0.69, handedness_score=0.88)
    hand_right_higher = _make_hand(0.5, wrist_x=0.75, wrist_y=0.70, handedness_score=0.99)
    res2 = logic.update(
        [hand_left_moved, hand_right_higher], now=0.04, frame_width=640, frame_height=480
    )
    assert res2.locked_hand_index == 0


def test_scroll_controller_fractional_remainder_and_watchdog() -> None:
    emitted: list[int] = []
    cfg = ScrollConfig(watchdog_timeout_s=0.20, windows_units_per_notch=120, dry_run=False)
    ctrl = ScrollController(config=cfg, scroll_fn=emitted.append)

    ctrl.update(0.0)
    # 2.0 notches/s at 0.125 s per step -> exact 0.25 notches/step: 0, 0, 0, 1.
    for step_idx in range(1, 5):
        t_prev = (step_idx - 1) * 0.125
        t_now = step_idx * 0.125
        ctrl.set_velocity(2.0, now=t_prev)
        out = ctrl.update(t_now)
        expected = 1 if step_idx == 4 else 0
        assert out == expected, f"step {step_idx}: expected {expected}, got {out}"

    # Continue two more steps (0.5 notches total -> still 0, carry 0.5).
    ctrl.set_velocity(2.0, now=0.500)
    assert ctrl.update(0.625) == 0
    ctrl.set_velocity(2.0, now=0.625)
    assert ctrl.update(0.750) == 0
    # Next two steps carry that 0.5 -> hits 1.0 at step 8.
    ctrl.set_velocity(2.0, now=0.750)
    assert ctrl.update(0.875) == 0
    ctrl.set_velocity(2.0, now=0.875)
    assert ctrl.update(1.000) == 1
    assert emitted == [120, 120]

    # Watchdog expires when >200 ms elapses without set_velocity refresh.
    ctrl.set_velocity(10.0, now=1.000)
    assert ctrl.update(1.250) == 0  # 0.25 s > 0.20 s -> zeroed!


def test_scroll_controller_continuous_limit_and_pause() -> None:
    emitted: list[int] = []
    cfg = ScrollConfig(
        watchdog_timeout_s=0.5,
        max_continuous_scroll_s=1.0,
        windows_units_per_notch=120,
    )
    ctrl = ScrollController(config=cfg, scroll_fn=emitted.append)
    ctrl.update(0.0)
    ctrl.set_velocity(5.0, now=0.0)
    assert ctrl.update(0.4) == 2

    ctrl.set_velocity(5.0, now=0.4)
    assert ctrl.update(0.8) == 2

    # At t=1.1 continuous scroll >= 1.0 s -> lockout triggers.
    ctrl.set_velocity(5.0, now=0.8)
    assert ctrl.update(1.1) == 0
    assert ctrl.reengage_required

    ctrl.pause()
    assert ctrl.is_paused
    assert ctrl.scroll_discrete("up", 3) == 0


if __name__ == "__main__":
    test_hysteresis_does_not_flicker_near_threshold()
    test_dead_zone_holds_zero_and_speed_grows_monotonically()
    test_release_and_tracking_loss_zero_output_and_require_repinch()
    test_two_hand_lock_does_not_flip_flop()
    test_scroll_controller_fractional_remainder_and_watchdog()
    test_scroll_controller_continuous_limit_and_pause()
    print("[PASS] All 6 hand & scroll unit tests passed.")
