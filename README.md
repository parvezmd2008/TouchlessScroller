# Touchless Scroller

A local, offline Windows desktop application that turns your laptop webcam into a hands-free document scroll controller using **MediaPipe Tasks**, **OpenCV**, **NumPy**, and **PyAutoGUI**. Built to run smoothly on CPU-only laptops (Intel Core i3 / 8 GB RAM) with fail-safe defaults: whenever tracking is lost, unreliable, or paused, scroll output drops immediately to zero.

---

## Features

- **Mode A — Hand Pinch Joystick (`H`):** Pinch thumb and index finger to grab an invisible anchor, then slide your hand up or down to control scroll speed and direction smoothly. Releasing your fingers stops scrolling within one frame.
- **Mode B — Deliberate Blink Scrolling (`B`):** One deliberate blink scrolls **down**, two quick deliberate blinks scroll **up**. Natural blinks, winks, long closures, and rapid eye flutter are filtered out.
- **Single-Model Lifecycle:** Loads only the active MediaPipe `.task` model at a time and unloads the inactive one when switching modes.
- **Fail-Safe Gateway:** All OS wheel actions flow through `scroll_controller.py` with a 200 ms watchdog, hard notch/second caps, 20 s continuous-scroll limit, `pyautogui.FAILSAFE = True`, and `--dry-run` logging mode.
- **Guided Calibration & Persistence:** `calibrate.py` learns your personal eye-open baseline, natural blink speed, and deliberate blink thresholds and saves them to `calibration.json`.
- **Always-on-Top Mini HUD:** Small mirrored `640x480` preview with `[MODE] state (hint)` banner, live sensitivity bar (`+`/`-`), debug telemetry (`D`), low-light/low-FPS warnings, and optional global hotkeys (`Ctrl+Alt+H/B/P/Q`).

---

## Demo

> Add your recorded GIFs here after running the live app:
> - `docs/demo_hand_mode.gif` — Hand pinch joystick scrolling a PDF/browser page
> - `docs/demo_blink_mode.gif` — Single & double deliberate blink scrolling

---

## Architecture

```mermaid
flowchart LR
    Cam["camera.py (Threaded CAP_DSHOW, latest frame)"] --> Loop["main.py (Mode switcher + hotkeys + HUD)"]
    Loop -->|Hand Mode| Hand["hand_controller.py (HandLandmarker + HandPinchLogic)"]
    Loop -->|Blink Mode| Blink["blink_controller.py (FaceLandmarker + BlinkStateMachine)"]
    Hand --> Scroll["scroll_controller.py (Watchdog + PyAutoGUI gateway)"]
    Blink --> Scroll
    Loop --> Hud["hud.py (OpenCV banner + meters)"]
    Cfg["config.py (Dataclasses + JSON persistence)"] --> Loop
    Filt["filters.py (EMA, hysteresis, dead zone)"] --> Hand
    Filt --> Blink
```

### Module Responsibilities

| File | Responsibility |
| --- | --- |
| [touchless/config.py](touchless/config.py) | `pathlib` project-relative paths, all tunable dataclasses, JSON load/save (`settings.json`, `calibration.json`). |
| [touchless/model_downloader.py](touchless/model_downloader.py) | Atomic one-time downloader and size verifier for MediaPipe `.task` bundles. |
| [touchless/camera.py](touchless/camera.py) | Background capture thread keeping only the newest frame, `CAP_DSHOW` setup, failure recovery, idempotent `release()`. |
| [touchless/filters.py](touchless/filters.py) | Pure math: EMA low-pass filter, hysteresis switch, dead zone, non-linear joystick curve, rolling baseline percentile. |
| [touchless/hand_controller.py](touchless/hand_controller.py) | `HandLandmarker` (`VIDEO` mode) + pure `HandPinchLogic` (two-hand lock, pinch ratio, anchor, glitch guard). |
| [touchless/blink_controller.py](touchless/blink_controller.py) | `FaceLandmarker` (`VIDEO` mode, blendshapes + EAR fallback) + pure `BlinkStateMachine` + calibration formulas. |
| [touchless/scroll_controller.py](touchless/scroll_controller.py) | **Only** module importing `pyautogui`. Enforces 200 ms watchdog, notch caps, 20 s continuous cap, and `--dry-run`. |
| [touchless/hud.py](touchless/hud.py) | All OpenCV drawing: `[MODE] state (hint)` banner, hand joystick bar, L/R eye meters, sensitivity bar, warnings. |
| [main.py](main.py) | Main loop, single-model switching, local + `pynput` global hotkeys, 10 s auto-pause, rotating logs, `try/finally`. |
| [calibrate.py](calibrate.py) | Interactive 3-stage blink calibration wizard saving `calibration.json`. |

---

## Installation (Windows / PyCharm Terminal)

1. Activate your virtual environment in PyCharm Terminal:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Download the MediaPipe `.task` model files (one-time internet step):
   ```powershell
   python -m touchless.model_downloader
   ```
4. Verify your environment and model loading:
   ```powershell
   python tests/test_phase1_setup.py
   ```

> **Important:** `PyAutoGUI` scrolls whichever window is **under your mouse pointer**, not necessarily the window with keyboard focus. Always hover your mouse cursor over the PDF, article, or browser tab you want to scroll.

---

## Usage & Key Bindings

Launch the app (starts safely in `PAUSED` mode by default):

```powershell
python main.py
```

Useful CLI flags:
- `python main.py --dry-run --debug` — Test gestures safely without sending OS wheel events, with live ratios/latencies shown.
- `python main.py --mode hand` — Start directly in Hand Pinch mode.
- `python main.py --mode blink` — Start directly in Blink mode.
- `python main.py --low-res-inference` — Downscale inference frames to `320x240` for lower CPU usage.
- `python main.py --profile-seconds 30 --dry-run` — Benchmark average FPS and per-stage latency.

| Action | Preview Window Focused | Global Hotkey (`pynput`) |
| --- | --- | --- |
| Switch to Hand Pinch mode | `H` | `Ctrl+Alt+H` |
| Switch to Blink mode | `B` | `Ctrl+Alt+B` |
| Pause / Resume | `P` | `Ctrl+Alt+P` |
| Quit cleanly | `Q` or `Esc` | `Ctrl+Alt+Q` |
| Adjust sensitivity (`0.25x–3.0x`) | `+` / `-` | — |
| Toggle debug overlay | `D` | — |
| Toggle grab-vs-joystick direction | `I` | — |

---

## Calibration Guide (Blink Mode)

Run the calibration wizard once in your normal reading posture and lighting before relying on Blink Mode:

```powershell
python calibrate.py
```

1. **Stage 1 (5 s):** Look naturally at your reading area to record your open-eye baseline (captures downward-gaze lid droop).
2. **Stage 2 (10 s):** Blink naturally while reading so natural blink durations are measured.
3. **Stage 3 (5 blinks):** Perform 5 firm, deliberate blinks.

Thresholds (`t_open`, `t_close`, `min_dur_s`, `max_dur_s`, `peak_min`) are written to `calibration.json` and loaded automatically whenever `main.py` starts.

---

## Gesture Mathematics (Mode A)

- **Aspect-corrected coordinates:** `p = (x * W, y * H)`
- **Scale-invariant pinch ratio:** `pinch_ratio = dist(L4, L8) / dist(L0, L9)` (wrist `L0` to middle-finger MCP `L9`)
- **Hysteresis:** Engage when `pinch_ratio < 0.22` for 3 consecutive frames; release when `pinch_ratio > 0.38` or tracking is lost `> 150 ms`.
- **EMA smoothing:** `y_s = alpha * y + (1 - alpha) * y_s_prev` (`alpha = 0.35`)
- **Dead zone & joystick curve:**
  - `d = anchor_y - y_s` (positive upward)
  - Zero output if `|d| < 0.03`
  - `t = clamp((|d| - 0.03) / (0.20 - 0.03), 0, 1)`
  - `speed = sign(d) * 14.0 * (t ** 1.5) * sensitivity` (wheel notches/sec, accumulated with fractional remainder)

---

## Blink State Machine (Mode B)

```mermaid
stateDiagram-v2
    [*] --> NO_FACE
    NO_FACE --> IDLE: Face found
    IDLE --> PENDING_ONE: Valid deliberate blink
    PENDING_ONE --> IDLE: Face lost resets to NO_FACE
    PENDING_ONE --> COOLDOWN: Deadline passes -> Fire DOWN
    PENDING_ONE --> PENDING_TWO: 2nd valid blink inside window
    PENDING_ONE --> COOLDOWN: Wink / natural / weak blink -> Cancel
    PENDING_TWO --> COOLDOWN: Triple window passes -> Fire UP
    PENDING_TWO --> COOLDOWN: 3rd blink starts -> Cancel
    COOLDOWN --> IDLE: Cooldown elapsed AND eyes open
```

---

## Performance Profiling

Target rates on CPU-only laptops: **>= 15 FPS** in Hand mode and **>= 20 FPS** in Blink mode. Measure your machine's real numbers with:

```powershell
python main.py --mode hand --dry-run --profile-seconds 20
python main.py --mode blink --dry-run --profile-seconds 20
```

If FPS drops below target, enable `--low-res-inference` (`320x240` inference input) or increase `process_every_n_frames` in `touchless/config.py`.

---

## Troubleshooting

- **Scroll goes to the wrong window:** PyAutoGUI scrolls the window directly beneath the **mouse cursor**. Move your mouse over the PDF/browser pane.
- **Camera busy or wrong index:** Close Zoom/Teams/browser camera tabs, or pass `python main.py --camera 1`.
- **Low light / glasses glare:** Add front-facing lighting; if blendshapes saturate poorly through thick reflections, set `"signal_source": "ear"` in `settings.json` (`blink.signal_source`).
- **Blink false positives while reading:** Re-run `python calibrate.py` while looking down at the same reading area, and use `P` / `Ctrl+Alt+P` to pause during long reading stretches.

---

## Limitations & Privacy

- **Blink reliability:** Even with calibration, hysteresis, yaw gating, and flutter guards, blink scrolling is inherently less reliable than Hand Pinch mode because natural blinks vary with fatigue and reading posture.
- **Privacy:** All video frames stay strictly in memory on your machine. No frames, images, or landmarks are saved to disk or transmitted over the network (only the two public MediaPipe `.task` files are downloaded once during setup).

---

## Design Decisions & Trade-Offs

- **Pure-logic controllers + injectable clocks:** `HandPinchLogic` and `BlinkStateMachine` take plain data and explicit monotonic timestamps rather than touching `cv2.VideoCapture` or `pyautogui`, enabling deterministic `pytest` runs with zero webcam hardware.
- **Single-model loading:** Unloading `HandLandmarker` when entering Blink mode (and vice versa) trades ~0.5 s mode-switch latency for roughly half the steady-state CPU/RAM load on low-power laptops.
- **Synchronous `VIDEO` mode over `LIVE_STREAM`:** Slightly simpler deterministic frame-to-timestamp coupling without async callback race conditions.
