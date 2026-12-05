# Gesture guide

Two-hand control: **right hand = pointer / mouse**, **left hand = system actions**.  
Use one primary hand at a time when possible; both hands together are for a few special poses.

Tips must nearly **touch** for pinch and OK (distance thresholds are intentionally tight).

## Right hand (pointer)

| Pose | How | Action |
|------|-----|--------|
| **Move** | Open hand (or index extended), palm facing camera | Move absolute cursor |
| **Left-click / drag** | Pinch **thumb + index** until tips touch; hold to drag; open to release | Click or drag-select |
| **Right-click** | Index tip **up**; pinch **thumb + middle** (middle not index) | Right-click |
| **Scroll** | Index + middle up; move hand up/down | Scroll wheel |
| **Release** | Open hand after a pinch | End click / end drag |

## Left hand (system)

| Pose | How | Action |
|------|-----|--------|
| **OK** | Thumb + index tips **touching**; other fingers up | Toggle app launcher |
| **Open palm** | All fingers open (not OK) | App switcher — swipe palm sideways to step apps; leave pose to dismiss |
| **Index point** | **Only** index up (others curled) | Swipe fingertip L/R or U/D → next/prev tab (`Ctrl+Tab` / `Ctrl+Shift+Tab`) |
| **Peace** | Index + middle up | Volume-unlock toggle (volume *slider* gestures stay off by default) |
| **Fist** | All fingers closed; hold briefly | Minimize / hide window (`Super+H`) |
| **Shaka** | Thumb + pinky only | Lock / unlock all gesture controls |

## Two hands

| Pose | How | Action |
|------|-----|--------|
| **X close** | Both index fingers crossed into an X; hold briefly | Close tab (`Ctrl+W`) |

## Roles & tips

- **Selfie camera:** “left/right” follow the user’s body (mirrored labels).
- **Right** drives the mouse; **left** should not move the cursor when roles assign correctly.
- If a click fires early, tips are still too far — wait until they meet.
- If tab swipe does nothing, check logs for `left_pose=workspace` (index only). `peace` means the middle finger is still up.
- Volume up/down from open-palm was disabled so OK and app-switch stay reliable.

## Run

```bash
export GESTURE_INFER=ort
export GESTURE_MODEL=models/best.onnx   # fine-tuned 4k+ @416 when present
cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \
  --screen 1920x1080 --camera 0 --arm
```

Optional: `GESTURE_PINCH_THRESHOLD=0.14` (default tip-touch) or `0.18` (slightly looser). Pointer: Dual is hand-relative (`GESTURE_POINTER_GAIN=2.0`, `GESTURE_ROI_MARGIN=0.05`).
