# YOLO26 / ORT landmarker — local merge notes

Branch `cursor/yolo26-ort-landmarker-148d` → `main`  
Date: 2026-12-05 (Asia/Karachi)

This document summarizes the phased work merged into `main`, with problem → solution → measured results.

---

## Phase 1 — Live session + YOLO26 ORT backend

**Commits:** `d0305d2` … `9e3e2f0`

| Problem | Solution |
|---------|----------|
| Need headless Linux session (camera → gestures → uinput) | `gesture-os-session` with V4L2 + RoleAssigner + TwoHandGestureEngine |
| MediaPipe Python IPC was slow / heavy on this laptop | Default landmarker = **YOLO26s-pose ONNX** via in-process **ORT** (`GESTURE_INFER=ort`) |
| Right hand not driving cursor | Selfie-aware handedness / label fix |

**Results:** Live path works with `--arm`; ticks log hands, poses, fps.

---

## Phase 2 — Latency visibility + imgsz tradeoffs

**Commits:** `b46c496` … `7d0e7ad`

| Problem | Solution |
|---------|----------|
| Cursor felt laggy; unclear if camera or model | Live ticks: `ms_grab` / `ms_detect` / `ms_engine` / `ms_uinput` + periodic `ort_run_ms` |
| YOLO@640 ~5–7 FPS on CPU | Prefer **320** then default **416** personal/stock exports |
| False pinches / sticky clicks | Threshold + right-click disambiguation; click-on-hand-lost |

**Results (this laptop, CPU ORT):**

| Model / size | Typical `ms_detect` | Live FPS |
|--------------|---------------------|----------|
| YOLO@640 | ~145–165 ms | ~5–7 |
| YOLO@416 | ~40–65 ms | ~15–18 |
| YOLO@320 | ~35–50 ms | ~18–22 |

`ms_grab` stays ~2 ms — bottleneck is ORT inference, not capture.

---

## Phase 3 — Hybrid YOLO + MediaPipe

**Commits:** `8d40fdf`, `bca5fc2`

| Problem | Solution |
|---------|----------|
| YOLO fast but weak tips for OK/pinch | `GESTURE_INFER=hybrid`: YOLO every frame for palm/cursor; MediaPipe for gesture landmarks |

**Results:** Better OK accuracy when MP runs; two-hand hybrid can drop FPS. Led to personal fine-tune instead of relying on hybrid alone.

---

## Phase 4 — Personal fine-tune pipeline (append-safe)

**Commits:** `fcb356b` … `bea347b`, Kaggle speed/export fixes `fcd2eba` … `2e8c619`

| Problem | Solution |
|---------|----------|
| Stock YOLO tips not matched to user’s hands/camera | MediaPipe → YOLO **distill**: collect → pseudo-label → train → export ONNX |
| Must not delete prior captures | `data/personal_hands/raw/` append-only; `label` rebuilds `dataset/` from **all** raw |
| Laptop Quadro T2000 slow for ~5k images | `pipeline.sh pack` + `kaggle_train_hand_pose.py` (multi-GPU, batch 96, `cache=ram`) |
| Kaggle export crashed (`results` is a dict) | Resolve `best.pt` from known run path |

**Driver:** `./scripts/finetune/pipeline.sh` (`collect` / `label` / `train` / `pack` / `status`)  
**Docs:** `scripts/finetune/README.md`

**Train data (this round):** ~5759 raw → **4845 train + 855 val** (59 skipped).  
**Kaggle:** 80 epochs in **~0.68 h** on T4; pose mAP50 ≈ 0.99 on val (pseudo-label ceiling).

**A/B stills (`bench_models.sh`, 300 imgs @416):**

| | Stock `yolo26_hand_pose_416.onnx` | Personal `best.onnx` |
|--|--|--|
| detect_rate | 0.980 | **1.000** |
| score_mean | 0.872 | **0.959** |
| ms_mean | 37.5 | 38.6 (≈ same speed) |

Fine-tune improves **detection/landmarks**, not ORT wall time.

---

## Phase 5 — Gesture debug probes

**Commit:** `6d24ea7` (+ `8d68258` bench)

| Tool | Layer |
|------|-------|
| `gesture-probe image` | Model landmarks + engine poses |
| `compare_mp_yolo.py` | MediaPipe vs YOLO overlay |
| `bench_onnx_models.py` / `bench_models.sh` | Old vs new ONNX speed/quality |
| `smoke-uinput` | OS inject |

See `scripts/debug/README.md`.

---

## Phase 6 — Gesture UX fixes (post personal model)

**Commits:** `00a61ca` … `a56dc51`, then `885da59` … `150b58c`

| Problem | Solution |
|---------|----------|
| OK stuck as volume / fought app-switch | Disable `SetVolume` on open palm; OK = **launcher only**; open palm = **app_switch** |
| Left-click fired before tips touched (`pinch_index≈0.41`) | ORT `pinch_threshold` **0.40 → 0.28**; tighten YOLO quirk (`GESTURE_PINCH_THRESHOLD` override) |
| Left OK fired mid-approach (`left_pinch≈0.66–0.78`) | OK enter ≈ `thr*1.15`; hold capped ~0.42 |
| Index-point tab swipe never stuck | `workspace` = index-only (no thumb≈middle); swipe tip → Ctrl+Tab / Ctrl+Shift+Tab |
| Drag / click felt stuck | Shorter YOLO `hold_time` (0.35s) |

**Live after personal@320 + tight thresholds:** ~18–22 FPS; pinch/OK/workspace feel correct when tips actually meet / index-only held.

---

## How to run (current)

```bash
cd /home/raqeeb/gesture-os-control-rs
. "$HOME/.cargo/env"
export GESTURE_INFER=ort
# quality: models/best.onnx (personal 416)  |  speed: personal_320
export GESTURE_MODEL=models/best.onnx
# optional: export GESTURE_PINCH_THRESHOLD=0.22   # stricter tip-touch
# optional: export GESTURE_ORT_THREADS=2

cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Retrain / more data: `scripts/finetune/README.md`  
ORT speed next steps: smaller imgsz (320), thread tune, future CUDA EP — see session notes; fine-tune alone does not cut `ort_run_ms`.

---

## Not in git (local artifacts)

**No weight blobs were pushed to GitHub.** The remote `models/` tree only has README + license text.

Ignored by design: `models/*.onnx`, `models/*.task`, `models/checkpoints/`, `data/personal_hands/`, `runs/`, `*.zip`, `graphify-out/`.

Recommended local naming after the ~4k+ personal distill:

- `models/yolo26_hand_pose_416_4k+_data.onnx` (quality)
- `models/yolo26_hand_pose_320_4k+_data.onnx` (speed)
- `models/best.onnx` ← copy of the preferred 416 export

## License note

Ultralytics YOLO26 weights: **AGPL-3.0** — `models/YOLO26_LICENSE.txt`.
