"""Single OS scroll gateway owning PyAutoGUI, watchdog, and safety caps.

This is the ONLY module in Touchless Scroller allowed to import pyautogui.
All scroll outputs pass through ScrollController so velocity watchdogs,
continuous-scroll limits, pause states, and --dry-run testing are enforced in
one place.
"""

from __future__ import annotations

import logging
from typing import Callable

from touchless.config import ScrollConfig
from touchless.filters import clamp

logger = logging.getLogger(__name__)


def _default_pyautogui_scroll(units: int) -> None:
    """Lazy wrapper around pyautogui.scroll with PAUSE=0 and FAILSAFE=True."""
    import pyautogui

    pyautogui.PAUSE = 0
    pyautogui.FAILSAFE = True
    pyautogui.scroll(units)


class ScrollController:
    """Rate-limited, watchdog-protected scroll actuator."""

    def __init__(
        self,
        config: ScrollConfig | None = None,
        scroll_fn: Callable[[int], None] | None = None,
    ) -> None:
        self.config = config or ScrollConfig()
        self._scroll_fn = scroll_fn or _default_pyautogui_scroll

        self._velocity_notches_per_s: float = 0.0
        self._last_velocity_time: float | None = None
        self._last_update_time: float | None = None
        self._continuous_scroll_start: float | None = None
        self._reengage_required: bool = False
        self._notches_accumulator: float = 0.0
        self._paused: bool = False

        self.total_notches_emitted: int = 0

    @property
    def is_paused(self) -> bool:
        """Return True if scroll output is paused."""
        return self._paused

    @property
    def reengage_required(self) -> bool:
        """Return True if max continuous scroll time tripped until re-engagement."""
        return self._reengage_required

    def pause(self) -> None:
        """Immediately pause and zero all scroll state."""
        self._paused = True
        self._zero_motion_state()

    def resume(self) -> None:
        """Resume scrolling after pause (still requires fresh commands)."""
        self._paused = False
        self._zero_motion_state()

    def stop(self) -> None:
        """Immediately zero velocity and accumulated fractional notches."""
        self._zero_motion_state()

    def reset_engagement(self) -> None:
        """Clear continuous-scroll lockout when the user begins a fresh gesture."""
        self._reengage_required = False
        self._continuous_scroll_start = None

    def _zero_motion_state(self) -> None:
        self._velocity_notches_per_s = 0.0
        self._last_velocity_time = None
        self._continuous_scroll_start = None
        self._notches_accumulator = 0.0

    def set_velocity(self, notches_per_s: float, now: float) -> None:
        """Set target scroll velocity (positive=up, negative=down) and refresh watchdog."""
        if self._paused:
            self._zero_motion_state()
            return

        clamped_speed = clamp(
            float(notches_per_s),
            -self.config.max_notches_per_s,
            self.config.max_notches_per_s,
        )
        self._velocity_notches_per_s = clamped_speed
        self._last_velocity_time = now

        if clamped_speed == 0.0:
            self._continuous_scroll_start = None
            self._notches_accumulator = 0.0
        elif self._continuous_scroll_start is None and not self._reengage_required:
            self._continuous_scroll_start = now

    def update(self, now: float) -> int:
        """Advance accumulator for frame at timestamp now and emit whole notches.

        Returns the signed integer number of wheel notches emitted this step.
        """
        if self._last_update_time is None:
            self._last_update_time = now
            return 0

        dt = max(0.0, now - self._last_update_time)
        self._last_update_time = now

        if self._paused or self._reengage_required:
            self._velocity_notches_per_s = 0.0
            self._notches_accumulator = 0.0
            return 0

        # Watchdog: stale velocity commands expire immediately after timeout.
        if (
            self._last_velocity_time is None
            or (now - self._last_velocity_time) > self.config.watchdog_timeout_s
        ):
            self._velocity_notches_per_s = 0.0
            self._continuous_scroll_start = None
            self._notches_accumulator = 0.0
            return 0

        if self._velocity_notches_per_s == 0.0:
            self._continuous_scroll_start = None
            self._notches_accumulator = 0.0
            return 0

        # Hard cap on continuous scrolling to prevent runaway fatigue/glitches.
        if self._continuous_scroll_start is not None:
            elapsed_continuous = now - self._continuous_scroll_start
            if elapsed_continuous >= self.config.max_continuous_scroll_s:
                logger.warning(
                    "Continuous scroll limit (%.1fs) reached; requiring re-engage.",
                    self.config.max_continuous_scroll_s,
                )
                self._zero_motion_state()
                self._reengage_required = True
                return 0

        # Clamp dt so a temporary stall cannot cause a giant scroll jump.
        safe_dt = min(dt, self.config.watchdog_timeout_s)
        self._notches_accumulator += self._velocity_notches_per_s * safe_dt

        # Extract signed integer notches while keeping fractional remainder.
        whole_notches = int(self._notches_accumulator)
        if whole_notches != 0:
            self._notches_accumulator -= whole_notches
            self._emit_notches(whole_notches)
        return whole_notches

    def scroll_discrete(self, direction: str, notches: int) -> int:
        """Emit a fixed discrete scroll step ('up' or 'down'). Returns signed notches."""
        if self._paused or notches <= 0:
            logger.info(
                "[SCROLL] scroll_discrete ignored (paused=%s, notches=%d, direction=%s)",
                self._paused,
                notches,
                direction,
            )
            return 0

        normalized = direction.strip().upper()
        if normalized == "UP":
            signed = min(int(notches), int(self.config.max_notches_per_s))
        elif normalized == "DOWN":
            signed = -min(int(notches), int(self.config.max_notches_per_s))
        else:
            raise ValueError(f"Unsupported scroll direction: {direction!r}")

        logger.info(
            "[SCROLL] scroll_discrete accepted: direction=%s signed_notches=%d dry_run=%s",
            normalized,
            signed,
            self.config.dry_run,
        )
        self._emit_notches(signed)
        return signed

    def _emit_notches(self, signed_notches: int) -> None:
        """Send wheel units through PyAutoGUI or log when in dry-run mode."""
        if signed_notches == 0:
            return

        units = signed_notches * self.config.windows_units_per_notch
        self.total_notches_emitted += abs(signed_notches)

        if self.config.dry_run:
            direction = "UP" if signed_notches > 0 else "DOWN"
            logger.info(
                "[DRY-RUN] scroll %s %d notch(es) (%d OS units) - PyAutoGUI suppressed by dry_run=True",
                direction,
                abs(signed_notches),
                units,
            )
            return

        logger.info(
            "[SCROLL] Calling PyAutoGUI scroll(%d) (%d notch(es))",
            units,
            signed_notches,
        )
        self._scroll_fn(units)
