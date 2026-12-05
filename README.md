# Gesture OS Control (Rust)

Production-oriented **Rust** port of [RaeesRaqeeb/Mouse-controller](https://github.com/RaeesRaqeeb/Mouse-controller) (Gesture OS Control) — headless webcam → hand landmarker → two-hand gestures → Linux `uinput` absolute pointer + system keys → voice wake/sleep supervisor.

This is a **new repository**. It does not live inside the Python lab tree.

## Workspace

| Crate | Role |
|-------|------|
| `gesture-engine` | Pure FSM / gate / role assigner (unit-tested; Python parity) |
| `gesture-input` | Linux `/dev/uinput` absolute mouse + Super/Ctrl key combos |
| `gesture-infer` | V4L2 capture + YOLO26/ORT landmarker (default) + MediaPipe worker fallback |
| `gesture-voice` | Wake/sleep phrase parse + mock listener (**live mic deferred**) |
| `gesture-os-daemon` | Binaries: `gesture-os-daemon` (supervisor), `gesture-os-session` (session) |

## Build

```bash
cd /home/raqeeb/gesture-os-control-rs
. "$HOME/.cargo/env"
cargo build --release -p gesture-os-daemon
cargo test --workspace
```

`ort` (ONNX Runtime with downloadable binaries) is enabled by default. To build
without it: `cargo build -p gesture-os-daemon --no-default-features --features camera`.

## Run — Linux desktop (real camera + uinput)

**Default landmarker:** in-process **YOLO26 hand-pose** ONNX via `ort` (21 MediaPipe-order keypoints).  
**Fallback / hybrid:** MediaPipe Tasks `.task` via `scripts/mp_landmarker_worker.py`  
(`GESTURE_INFER=mediapipe` or `GESTURE_INFER=hybrid` = YOLO every frame + MP for left/OK).

Session starts **armed** (`--arm`, default). Live mic / wake-word ASR is deferred.

### Download the YOLO26 model (once)

```bash
# Creates models/yolo26_hand_pose_320.onnx (CPU-friendly) from hand-finetuned weights
./scripts/download_yolo26_hand_pose.sh
```

Default live model is **imgsz=416** (hand-finetuned YOLO26**s** weights — better fingertips than 320).  
Speed: `export GESTURE_YOLO_IMGSZ=320`. Full MediaPipe: `export GESTURE_INFER=mediapipe`.  
**Hybrid:** YOLO moves the cursor palm every frame; MediaPipe supplies all gesture
landmarks (clicks / OK). MP runs every 2nd frame for pointer-only, every frame
when the left hand is up (`GESTURE_HYBRID_MP_EVERY` to tune):
```bash
GESTURE_INFER=hybrid cargo run -p gesture-os-daemon --bin gesture-os-session --release -- --arm
```
Ticks show `infer_tag=hybrid_mp=0|1`. Only the **right** hand moves the cursor.
Override path: `export GESTURE_MODEL=models/yolo26_hand_pose_fp16.onnx` for the 640 baseline.

**What YOLO vs MediaPipe means:** YOLO26 here is a fast hand *detector + 21 keypoints* ONNX model for CPU. Cursor tracking only needs coarse palm position (feels fast). Clicks / OK / peace need precise fingertip spacing — MediaPipe is still more reliable for those; hybrid keeps YOLO for the right hand and swaps in MediaPipe for the left.

**Personal fine-tune (recommended when hybrid isn’t enough):** MediaPipe→YOLO distill on your webcam — see [`scripts/finetune/README.md`](scripts/finetune/README.md).

**Release notes (YOLO26/ORT phases, latency tables, Kaggle train results):** [`docs/CHANGELOG-yolo26-ort.md`](docs/CHANGELOG-yolo26-ort.md).

Model is **AGPL-3.0** (Ultralytics YOLO26 base) unless you have an Enterprise license — see `models/YOLO26_LICENSE.txt` and [`models/README.md`](models/README.md).

**Note:** Ultralytics’ `yolo26n-pose` + `hand-keypoints.yaml` snippet is a *training* recipe. There is no ready public **n**-hand ONNX; stock nano-pose is body keypoints, not hands.

### Exact command (ORT / YOLO26 — recommended)

```bash
cd /home/raqeeb/gesture-os-control-rs
. "$HOME/.cargo/env"

# optional; ort is the default
export GESTURE_INFER=ort

cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Stop with Ctrl-C. Live ticks log `fps=…` every ~5s.

### MediaPipe Python worker (optional fallback)

```bash
export GESTURE_INFER=mediapipe
export GESTURE_MP_PYTHON="/home/raqeeb/Mouse controller/.venv/bin/python"
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Permissions: write ACL on `/dev/video0` and `/dev/uinput` (or `video`/`input` groups + udev).

### Supervisor with mock wake (still no mic)

```bash
cargo run -p gesture-os-daemon --release -- \
  --mock-voice --auto-wake --screen 1920x1080
```

### Debug: model / engine / OS layers

Still-image landmark overlays + pose timing, engine-only microbench, and uinput smoke:

```bash
cargo build -p gesture-os-daemon --release --bin gesture-probe
./scripts/debug/run_probe.sh image data/personal_hands/raw/images/left_ok_*.jpg \
  --model models/best.onnx --out-dir probe-out/yolo
./target/release/gesture-probe engine-synthetic --frames 200
./target/release/gesture-probe smoke-uinput --screen 1920x1080
```

See `scripts/debug/README.md` (includes MediaPipe vs YOLO compare).

Without `--dry-run`, that starts a **live** camera session after the mock wake.

## Run — cloud / CI smoke (no camera)

```bash
cargo run -p gesture-os-daemon --bin gesture-os-session -- --dry-run --dry-frames 30
cargo run -p gesture-os-daemon -- --mock-voice --auto-wake --dry-run
```

## Model / backends

| Backend | Env | Asset |
|---------|-----|--------|
| YOLO26 + ort (default) | `GESTURE_INFER=ort` | `models/yolo26_hand_pose_416.onnx` (or 320 / fp16-640) |
| MediaPipe Tasks worker | `GESTURE_INFER=mediapipe` | `models/hand_landmarker.task` + mediapipe Python |
| Hybrid YOLO+MP | `GESTURE_INFER=hybrid` | YOLO 320 (cursor) + MP on demand (left/OK) |

See [`models/README.md`](models/README.md).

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
| Camera → hand landmarker | ✅ MediaPipe | ✅ V4L2 + YOLO26/ORT (MediaPipe optional) |
| Streamlit UI | ✅ lab | ❌ out of scope |

### Honest gaps

- **Voice / wake words:** not live yet. `--arm` or `--mock-voice --auto-wake` only.
- **YOLO26 imgsz:** default ONNX is **320×320** (re-export of hand-finetuned s). True YOLO26n-hand needs training — not shipped upstream.
- **`/dev/uinput` / camera:** require a real Linux desktop with device access (this repo’s dry-run covers CI).

## License

MIT for this Rust code. **Bundled/downloaded YOLO26 weights are AGPL-3.0** (Ultralytics) unless you use an Enterprise license — see `models/YOLO26_LICENSE.txt`.
