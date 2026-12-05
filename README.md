# Gesture OS Control (Rust)

Production-oriented **Rust** port of [RaeesRaqeeb/Mouse-controller](https://github.com/RaeesRaqeeb/Mouse-controller) (Gesture OS Control) — headless webcam → hand landmarker → two-hand gestures → Linux `uinput` absolute pointer + system keys → voice wake/sleep supervisor.

This is a **new repository**. It does not live inside the Python lab tree.

## Workspace

| Crate | Role |
|-------|------|
| `gesture-engine` | Pure FSM / gate / role assigner (unit-tested; Python parity) |
| `gesture-input` | Linux `/dev/uinput` absolute mouse + Super/Ctrl key combos |
| `gesture-infer` | V4L2 capture (`v4l` YUYV→RGB) + MediaPipe Tasks worker + optional ORT |
| `gesture-voice` | Wake/sleep phrase parse + mock listener (**live mic deferred**) |
| `gesture-os-daemon` | Binaries: `gesture-os-daemon` (supervisor), `gesture-os-session` (session) |

## Build

```bash
cd /home/raqeeb/gesture-os-control-rs
. "$HOME/.cargo/env"
cargo build --release -p gesture-os-daemon
cargo test --workspace
```

Optional ONNX Runtime backend (when you have `models/*.onnx`):

```bash
cargo build --release -p gesture-os-daemon --features ort
```

## Run — Linux desktop (real camera + uinput)

**What works today:** laptop V4L2 webcam → MediaPipe Hand Landmarker (`.task` via Python worker) → gesture engine → `/dev/uinput` mouse + keys. Session starts **armed** (`--arm`, default).

**What does not:** live microphone / wake-word ASR (Vosk). Voice is deferred — do not expect “wake up buddy” to open the camera. Use the session binary directly, or the daemon with `--mock-voice --auto-wake`.

### Exact command (recommended)

```bash
cd /home/raqeeb/gesture-os-control-rs
. "$HOME/.cargo/env"

# Python with mediapipe (lab venv on this machine)
export GESTURE_MP_PYTHON="/home/raqeeb/Mouse controller/.venv/bin/python"

# Live session: opens /dev/video0, landmarker worker, /dev/uinput
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Stop with Ctrl-C.

Permissions already needed on this laptop: write ACL on `/dev/video0` and `/dev/uinput` (or `video`/`input` groups + udev). Model file: `models/hand_landmarker.task`.

### Supervisor with mock wake (still no mic)

```bash
export GESTURE_MP_PYTHON="/home/raqeeb/Mouse controller/.venv/bin/python"
cargo run -p gesture-os-daemon --release -- \
  --mock-voice --auto-wake --screen 1920x1080
```

Without `--dry-run`, that starts a **live** camera session after the mock wake.

## Run — cloud / CI smoke (no camera)

```bash
cargo run -p gesture-os-daemon --bin gesture-os-session -- --dry-run --dry-frames 30
cargo run -p gesture-os-daemon -- --mock-voice --auto-wake --dry-run
```

## Model

See [`models/README.md`](models/README.md) and `./scripts/download_model.sh`.

Live default uses MediaPipe Tasks (`hand_landmarker.task`) through `scripts/mp_landmarker_worker.py`. ONNX (`--features ort` + `GESTURE_MODEL=…onnx`) is optional once conversion exists.

## Install (systemd user unit)

`./deploy/install.sh` then `systemctl --user enable --now gesture-os-control.service`.

## Parity checklist (vs Python headless)

| Capability | Python | Rust v1 |
|------------|--------|---------|
| Control gate ARMED/DISARMED + lock/volume | ✅ | ✅ (`gesture-engine`) |
| Role assigner + selfie flip + flicker hold | ✅ | ✅ |
| Two-hand poses (pinch/click/drag/scroll, OK/peace/shaka/fist/X-close/tabs) | ✅ | ✅ |
| Dual sticky trackpads + 1€ filter | ✅ | ✅ |
| Absolute `uinput` mouse + wheel | ✅ | ✅ |
| System keys (Super+H, Ctrl+Tab, …) | ✅ | ✅ |
| Volume via wpctl/pactl | ✅ | ✅ (when tools exist) |
| Voice wake/sleep phrases | ✅ Vosk | ✅ parse + mock; **live mic/Vosk deferred** |
| Camera → hand landmarker | ✅ MediaPipe | ✅ V4L2 + MediaPipe Tasks worker (ORT optional) |
| Streamlit UI | ✅ lab | ❌ out of scope |

### Honest gaps

- **Voice / wake words:** not live yet. `--arm` or `--mock-voice --auto-wake` only.
- **ONNX INT8 path:** scaffolded; laptop live path uses the MediaPipe `.task` worker until ONNX conversion is finished.
- **`/dev/uinput` / camera:** require a real Linux desktop with device access (this repo’s dry-run covers CI).

## License

MIT
