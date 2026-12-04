# Gesture OS Control (Rust)

Production-oriented **Rust** port of [RaeesRaqeeb/Mouse-controller](https://github.com/RaeesRaqeeb/Mouse-controller) (Gesture OS Control) — headless webcam → quantized hand landmarker → two-hand gestures → Linux `uinput` absolute pointer + system keys → voice wake/sleep supervisor.

This is a **new repository**. It does not live inside the Python lab tree.

## Workspace

| Crate | Role |
|-------|------|
| `gesture-engine` | Pure FSM / gate / role assigner (unit-tested; Python parity) |
| `gesture-input` | Linux `/dev/uinput` absolute mouse + Super/Ctrl key combos |
| `gesture-infer` | Hand landmarker trait; mock default; optional `--features ort` |
| `gesture-voice` | Wake/sleep phrase parse + mock listener |
| `gesture-os-daemon` | Binaries: `gesture-os-daemon` (supervisor), `gesture-os-session` (session) |

## Build

```bash
cargo build --release -p gesture-os-daemon
cargo test --workspace
```

Optional ONNX Runtime backend:

```bash
cargo build --release -p gesture-os-daemon --features ort
```

## Run (cloud / CI smoke)

```bash
# Session alone (synthetic landmarks, mock input — no camera/uinput required)
cargo run -p gesture-os-daemon --bin gesture-os-session -- --dry-run --dry-frames 30

# Supervisor that spawns a dry-run session on mock "wake"
cargo run -p gesture-os-daemon -- --mock-voice --auto-wake --dry-run
```

## Run (Linux desktop)

1. **Permissions**
   - `/dev/uinput`: write access (user in `input` group, or `sudo setfacl -m u:$USER:rw /dev/uinput`, plus a udev rule that persists it).
   - Camera: user in `video` group; V4L2 device present.
   - Mic (voice): PipeWire/Pulse; Vosk model when the live ASR backend is enabled.
2. **Model**: see [`models/README.md`](models/README.md) and `./scripts/download_model.sh`.
3. **Install**: `./deploy/install.sh` then `systemctl --user enable --now gesture-os-control.service`.

```bash
gesture-os-daemon          # waits for wake (mock until Vosk FFI lands)
gesture-os-session --screen 1920x1080
```

## Parity checklist (vs Python headless)

| Capability | Python | Rust v1 |
|------------|--------|---------|
| Control gate ARMED/DISARMED + lock/volume | ✅ | ✅ (`gesture-engine`) |
| Role assigner + selfie flip + flicker hold | ✅ | ✅ |
| Two-hand poses (pinch/click/drag/scroll, OK/peace/shaka/fist/X-close/tabs) | ✅ | ✅ (ported; unit-tested core paths) |
| Dual sticky trackpads + 1€ filter | ✅ | ✅ |
| Absolute `uinput` mouse + wheel | ✅ | ✅ (`gesture-input`, needs real `/dev/uinput`) |
| System keys (Super+H, Ctrl+Tab, …) | ✅ | ✅ |
| Volume via wpctl/pactl | ✅ | ✅ (when tools exist) |
| Voice wake/sleep phrases | ✅ Vosk | ✅ parse + mock; live mic/Vosk FFI **stub** |
| Camera → MediaPipe landmarker | ✅ | 🟡 ORT backend scaffold + model download script; live V4L capture **not wired** in cloud milestone |
| Streamlit UI | ✅ lab | ❌ out of scope |

### Honest gaps

- **Camera capture** and end-to-end landmark inference need a real Linux desktop (V4L2 + model file). Cloud CI proves engine/gate/input routing via `--dry-run`.
- **`/dev/uinput`** cannot be fully verified in this cloud VM without device access; open/create is implemented and falls back cleanly.
- **Vosk** mic loop is not linked yet; phrase parsing matches Python and the daemon lifecycle matches `voice_daemon.py`.

## License

MIT
