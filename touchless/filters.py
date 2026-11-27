"""Pure signal-processing helpers: EMA, hysteresis, dead zones, and joystick curve.

This module intentionally has zero OpenCV, MediaPipe, or PyAutoGUI imports so
all gesture math can be unit-tested deterministically.
"""

from __future__ import annotations

from collections import deque


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value into the closed interval [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value


class ExponentialMovingAverage:
    """First-order low-pass EMA filter: y_s = alpha * y + (1 - alpha) * y_s_prev."""

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self._value: float | None = None

    @property
    def value(self) -> float | None:
        """Return the current smoothed value, or None if uninitialized."""
        return self._value

    def reset(self) -> None:
        """Clear filter history so the next sample starts fresh."""
        self._value = None

    def update(self, sample: float) -> float:
        """Update filter with a new measurement and return the smoothed value."""
        if self._value is None:
            self._value = float(sample)
        else:
            self._value = self.alpha * float(sample) + (1.0 - self.alpha) * self._value
        return self._value


class HysteresisSwitch:
    """Two-threshold hysteresis switch with optional consecutive-frame debounce.

    Engages when value drops below low_threshold (when below_engages=True) for
    engage_frames consecutive updates, and releases when value rises above
    high_threshold. The gap between thresholds prevents flicker near boundaries.
    """

    def __init__(
        self,
        engage_threshold: float,
        release_threshold: float,
        engage_frames: int = 1,
        below_engages: bool = True,
    ) -> None:
        if below_engages and engage_threshold >= release_threshold:
            raise ValueError(
                "For below_engages=True, engage_threshold must be < release_threshold"
            )
        if not below_engages and engage_threshold <= release_threshold:
            raise ValueError(
                "For below_engages=False, engage_threshold must be > release_threshold"
            )
        if engage_frames < 1:
            raise ValueError("engage_frames must be >= 1")

        self.engage_threshold = engage_threshold
        self.release_threshold = release_threshold
        self.engage_frames = engage_frames
        self.below_engages = below_engages
        self._engaged = False
        self._streak = 0

    @property
    def engaged(self) -> bool:
        """Return whether the switch is currently engaged."""
        return self._engaged

    def reset(self) -> None:
        """Force the switch to disengaged and clear debounce streak."""
        self._engaged = False
        self._streak = 0

    def update(self, value: float) -> tuple[bool, bool, bool]:
        """Update switch with value and return (engaged, just_engaged, just_released)."""
        if self._engaged:
            should_release = (
                value > self.release_threshold
                if self.below_engages
                else value < self.release_threshold
            )
            if should_release:
                self._engaged = False
                self._streak = 0
                return False, False, True
            return True, False, False

        meets_engage = (
            value < self.engage_threshold
            if self.below_engages
            else value > self.engage_threshold
        )
        if meets_engage:
            self._streak += 1
            if self._streak >= self.engage_frames:
                self._engaged = True
                self._streak = 0
                return True, True, False
        else:
            self._streak = 0

        return False, False, False


def apply_dead_zone(displacement: float, dead_zone: float) -> float:
    """Return 0.0 when |displacement| < dead_zone, otherwise unchanged displacement."""
    if abs(displacement) < dead_zone:
        return 0.0
    return displacement


def compute_joystick_speed(
    displacement: float,
    dead_zone: float,
    max_displacement: float,
    vmax: float,
    gamma: float = 1.5,
    sensitivity: float = 1.0,
) -> float:
    """Map joystick displacement to scroll speed in wheel notches per second.

    Uses a non-linear curve t**gamma so small movements near the dead zone stay
    smooth and controllable while larger movements travel quickly.
    """
    magnitude = abs(displacement)
    if magnitude < dead_zone or max_displacement <= dead_zone:
        return 0.0

    normalized = clamp(
        (magnitude - dead_zone) / (max_displacement - dead_zone),
        0.0,
        1.0,
    )
    sign = 1.0 if displacement > 0.0 else -1.0
    return sign * vmax * (normalized ** gamma) * sensitivity


class RollingLowPercentile:
    """Estimates a drifting baseline from a rolling low percentile of samples."""

    def __init__(self, maxlen: int = 90, percentile: float = 0.25) -> None:
        if maxlen < 5:
            raise ValueError("maxlen must be >= 5")
        if not 0.0 <= percentile <= 1.0:
            raise ValueError("percentile must be in [0, 1]")
        self._samples: deque[float] = deque(maxlen=maxlen)
        self.percentile = percentile

    def add(self, value: float) -> None:
        """Append a new observation to the rolling window."""
        self._samples.append(float(value))

    def reset(self) -> None:
        """Clear stored samples."""
        self._samples.clear()

    def estimate(self) -> float | None:
        """Return the rolling low-percentile value, or None when too few samples."""
        if len(self._samples) < 10:
            return None
        ordered = sorted(self._samples)
        index = int(self.percentile * (len(ordered) - 1))
        return ordered[index]
