# Gesture OS Control (Rust)

Headless Linux gesture control: webcam → hand landmarker → two-hand gestures → `uinput` absolute pointer and system keys. This is a Rust port of the [Mouse-controller](https://github.com/RaeesRaqeeb/Mouse-controller) Gesture OS Control lab (separate repository).

## Crates

| Crate | Role |
|-------|------|
| `gesture-engine` | Gesture FSM, control gate, hand role assigner |
| `gesture-input` | Linux `/dev/uinput` absolute mouse + key combos |
| `gesture-infer` | V4L2 capture + YOLO26/ORT landmarker (default) + MediaPipe worker fallback |
| `gesture-voice` | Wake/sleep phrase parsing (**live microphone deferred**) |
| `gesture-os-daemon` | Binaries: `gesture-os-daemon` (supervisor), `gesture-os-session` (session) |

## Build

```bash
cargo build --release -p gesture-os-daemon
cargo test --workspace
```

ONNX Runtime (`ort`, downloadable binaries) is enabled by default. To build without it:

```bash
cargo build -p gesture-os-daemon --no-default-features --features camera
```

## Models (not shipped in git)

**Weight files (`.onnx`, `.pt`, `.task`) are gitignored.** The `models/` directory in the repo only contains docs and license text. Obtain weights locally:

| Asset | How |
|-------|-----|
| Stock YOLO26 hand-pose | `./scripts/download_yolo26_hand_pose.sh` |
| MediaPipe Tasks | `./scripts/download_model.sh` |
| Personal fine-tune (recommended) | [`scripts/finetune/README.md`](scripts/finetune/README.md) |

### Recommended live weights

After a personal fine-tune on ~4k+ labeled frames, prefer:

| File | Role |
|------|------|
| `models/best.onnx` | Canonical “latest good” (symlink/copy of personal 416) |
| `models/yolo26_hand_pose_416_4k+_data.onnx` | Personal distill @416 (quality) |
| `models/yolo26_hand_pose_320_4k+_data.onnx` | Same distill @320 (faster CPU) |
| `models/yolo26_hand_pose_416.onnx` | Stock poptoz baseline @416 |

Session auto-picks the first existing file in that preference order (override with `GESTURE_MODEL`).

**License:** Ultralytics YOLO26 weights are **AGPL-3.0** (or Enterprise) — see `models/YOLO26_LICENSE.txt`.

## Run (Linux desktop)

Default landmarker: **YOLO26 hand-pose ONNX** via ORT. Session starts **armed** (`--arm`).

```bash
# once: stock weights (or place a personal best.onnx under models/)
./scripts/download_yolo26_hand_pose.sh

export GESTURE_INFER=ort   # default
# optional: export GESTURE_MODEL=models/best.onnx
# optional: export GESTURE_YOLO_IMGSZ=320   # prefer 320 exports when present
# optional: export GESTURE_PINCH_THRESHOLD=0.28

cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Requires access to `/dev/video*` and `/dev/uinput` (`video` / `input` groups or equivalent udev rules).

### Backends

| Backend | Env | Notes |
|---------|-----|--------|
| YOLO26 + ORT | `GESTURE_INFER=ort` | Default; CPU ORT on most laptops |
| MediaPipe Tasks | `GESTURE_INFER=mediapipe` | Python worker; needs `GESTURE_MP_PYTHON` + `.task` |
| Hybrid | `GESTURE_INFER=hybrid` | YOLO every frame for cursor; MediaPipe for gesture tips |

```bash
export GESTURE_INFER=mediapipe
export GESTURE_MP_PYTHON="/path/to/venv/bin/python"   # mediapipe installed
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm
```

### Personal fine-tune

When stock YOLO tips are weak on a specific camera/hands, distill MediaPipe labels into YOLO:

→ [`scripts/finetune/README.md`](scripts/finetune/README.md)  
→ Phased results / latency tables: [`docs/CHANGELOG-yolo26-ort.md`](docs/CHANGELOG-yolo26-ort.md)

### Debug probes

```bash
cargo build -p gesture-os-daemon --release --bin gesture-probe
./scripts/debug/run_probe.sh image path/to/hand.jpg --model models/best.onnx
```

See [`scripts/debug/README.md`](scripts/debug/README.md).

## CI / no camera

```bash
cargo run -p gesture-os-daemon --bin gesture-os-session -- --dry-run --dry-frames 30
cargo run -p gesture-os-daemon -- --mock-voice --auto-wake --dry-run
```

## Install (systemd user unit)

```bash
./deploy/install.sh
systemctl --user enable --now gesture-os-control.service
```

## Parity vs Python lab

| Capability | Status |
|------------|--------|
| Control gate, roles, two-hand poses | ✅ |
| Absolute uinput mouse + system keys | ✅ |
| Camera landmarker | ✅ YOLO26/ORT (MediaPipe optional) |
| Voice wake / live mic | Deferred (`--arm` / mock voice) |
| Streamlit UI | Out of scope |

## License

MIT for this Rust code. Downloaded YOLO26 weights remain AGPL-3.0 unless an Ultralytics Enterprise license applies.
