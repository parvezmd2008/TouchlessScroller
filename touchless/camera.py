"""Threaded latest-frame webcam capture with Windows CAP_DSHOW and auto-reconnect.

Keeps only the newest captured frame to avoid queue lag, counts consecutive
read failures to recover from temporary camera disconnects, and guarantees safe
idempotent release so the camera indicator turns off cleanly on exit.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from touchless.config import CameraConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FramePacket:
    """Latest frame snapshot returned to the main processing loop."""

    frame: np.ndarray | None
    timestamp_s: float
    frame_id: int
    brightness: float
    capture_fps: float
    capture_latency_ms: float
    camera_ok: bool
    status_message: str = "OK"


class CameraStream:
    """Background webcam reader that exposes only the most recent frame."""

    def __init__(
        self,
        config: CameraConfig | None = None,
        capture_factory: Callable[[int, int], Any] | None = None,
    ) -> None:
        self.config = config or CameraConfig()
        self._capture_factory = capture_factory or self._default_capture_factory

        self._cap: Any = None
        self._lock = threading.Lock()
        self._frame_condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._released = False

        self._latest_frame: np.ndarray | None = None
        self._latest_timestamp_s: float = 0.0
        self._frame_id: int = 0
        self._latest_brightness: float = 0.0
        self._capture_fps: float = 0.0
        self._capture_latency_ms: float = 0.0
        self._camera_ok: bool = False
        self._status_message: str = "Starting camera..."
        self._consecutive_failures: int = 0

    def _default_capture_factory(self, index: int, backend: int) -> Any:
        """Open cv2.VideoCapture with explicit backend when supported."""
        if backend != cv2.CAP_ANY:
            return cv2.VideoCapture(index, backend)
        return cv2.VideoCapture(index)

    def _open_capture(self) -> bool:
        """Configure and open the underlying VideoCapture device."""
        if sys.platform.startswith("win"):
            primary_backend = (
                cv2.CAP_DSHOW if self.config.use_dshow_on_windows else cv2.CAP_MSMF
            )
            fallback_backend = (
                cv2.CAP_MSMF if primary_backend == cv2.CAP_DSHOW else cv2.CAP_DSHOW
            )
        else:
            primary_backend = cv2.CAP_ANY
            fallback_backend = cv2.CAP_ANY

        used_backend = primary_backend
        cap = self._capture_factory(self.config.device_index, primary_backend)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            if fallback_backend != primary_backend:
                used_backend = fallback_backend
                cap = self._capture_factory(self.config.device_index, fallback_backend)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
        cap.set(cv2.CAP_PROP_FPS, float(self.config.target_fps))
        if self.config.prefer_mjpg and used_backend == cv2.CAP_DSHOW:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self.config.buffer_size))

        self._cap = cap
        return True

    def _close_capture(self) -> None:
        """Release the active VideoCapture instance if present."""
        cap = self._cap
        self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:
                logger.warning("Error releasing VideoCapture: %s", exc)

    def start(self) -> CameraStream:
        """Open camera and start the background capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return self

        self._stop_event.clear()
        self._released = False

        if not self._open_capture():
            with self._lock:
                self._camera_ok = False
                self._status_message = "Camera unavailable (retrying...)"
        else:
            with self._lock:
                self._camera_ok = True
                self._status_message = "OK"

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="TouchlessCameraThread",
            daemon=True,
        )
        self._thread.start()
        return self

    def _capture_loop(self) -> None:
        """Continuously grab frames, replacing older ones and recovering on loss."""
        fps_window_start = time.monotonic()
        fps_frames = 0

        while not self._stop_event.is_set():
            if self._cap is None:
                if not self._open_capture():
                    with self._lock:
                        self._camera_ok = False
                        self._status_message = "Camera lost (reconnecting...)"
                    self._stop_event.wait(self.config.reconnect_delay_s)
                    continue
                with self._lock:
                    self._consecutive_failures = 0
                    self._camera_ok = True
                    self._status_message = "OK"

            read_start = time.monotonic()
            try:
                ok, frame = self._cap.read()
            except Exception as exc:
                logger.warning("Camera read raised exception: %s", exc)
                ok, frame = False, None
            read_end = time.monotonic()

            if not ok or frame is None or frame.size == 0:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.config.max_consecutive_failures:
                    logger.warning(
                        "Camera failed %d consecutive reads; releasing and retrying",
                        self._consecutive_failures,
                    )
                    with self._lock:
                        self._camera_ok = False
                        self._latest_frame = None
                        self._status_message = "Camera lost (reconnecting...)"
                    self._close_capture()
                    self._stop_event.wait(self.config.reconnect_delay_s)
                else:
                    self._stop_event.wait(0.01)
                continue

            self._consecutive_failures = 0
            if self._frame_id == 0:
                # Ignore one-time driver warmup latency on the very first frame.
                fps_window_start = read_end
                fps_frames = 0
                measured_fps = float(self.config.target_fps)
            else:
                fps_frames += 1
                elapsed = read_end - fps_window_start
                if elapsed >= 0.5:
                    measured_fps = fps_frames / elapsed
                    fps_window_start = read_end
                    fps_frames = 0
                else:
                    measured_fps = self._capture_fps

            # Cheap subsampled mean luma estimate to avoid scanning every pixel.
            brightness = float(np.mean(frame[::16, ::16]))
            latency_ms = (read_end - read_start) * 1000.0

            with self._frame_condition:
                self._latest_frame = frame
                self._latest_timestamp_s = read_end
                self._frame_id += 1
                self._latest_brightness = brightness
                self._capture_fps = measured_fps
                self._capture_latency_ms = latency_ms
                self._camera_ok = True
                self._status_message = "OK"
                self._frame_condition.notify_all()

    def _snapshot_locked(self) -> FramePacket:
        """Build FramePacket while holding self._lock."""
        return FramePacket(
            frame=self._latest_frame,
            timestamp_s=self._latest_timestamp_s,
            frame_id=self._frame_id,
            brightness=self._latest_brightness,
            capture_fps=self._capture_fps,
            capture_latency_ms=self._capture_latency_ms,
            camera_ok=self._camera_ok,
            status_message=self._status_message,
        )

    def read_latest(self) -> FramePacket:
        """Return the latest frame metadata and array without copying unnecessarily."""
        with self._lock:
            return self._snapshot_locked()

    def wait_for_frame(
        self,
        last_frame_id: int,
        timeout_s: float = 0.02,
    ) -> FramePacket:
        """Block efficiently until a newer frame_id arrives or timeout_s elapses."""
        with self._frame_condition:
            if (
                self._frame_id == last_frame_id
                and self._camera_ok
                and not self._released
            ):
                self._frame_condition.wait(timeout=timeout_s)
            return self._snapshot_locked()

    def release(self) -> None:
        """Stop capture thread and release camera. Safe to call multiple times."""
        if self._released:
            return
        self._released = True
        self._stop_event.set()
        with self._frame_condition:
            self._frame_condition.notify_all()

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

        self._close_capture()
        with self._frame_condition:
            self._latest_frame = None
            self._camera_ok = False
            self._status_message = "Camera released"
            self._frame_condition.notify_all()

    def __enter__(self) -> CameraStream:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


def run_preview_test(duration_seconds: float = 120.0) -> int:
    """Standalone Phase 2 webcam preview test (press Q or Esc to quit early)."""
    window_name = "Phase 2 Webcam Preview (Press Q to Quit)"
    start_time = time.monotonic()
    last_frame_id = -1

    with CameraStream() as stream:
        try:
            while (time.monotonic() - start_time) < duration_seconds:
                packet = stream.read_latest()
                if packet.frame is not None and packet.frame_id != last_frame_id:
                    last_frame_id = packet.frame_id
                    display = cv2.flip(packet.frame, 1)
                    label = (
                        f"FPS: {packet.capture_fps:4.1f} | "
                        f"Cap: {packet.capture_latency_ms:4.1f} ms | "
                        f"Light: {packet.brightness:3.0f}"
                    )
                    cv2.rectangle(display, (0, 0), (460, 32), (0, 0, 0), -1)
                    cv2.putText(
                        display,
                        label,
                        (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(window_name, display)
                elif not packet.camera_ok:
                    blank = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(
                        blank,
                        f"[CAMERA LOST] {packet.status_message}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 140, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(window_name, blank)

                key = cv2.waitKey(10) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_preview_test())
