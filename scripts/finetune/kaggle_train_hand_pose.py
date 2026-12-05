# %% [markdown]
# Personal YOLO26 hand-pose fine-tune (Kaggle GPU)
#
# **Before this notebook**
# 1. On your laptop: collect frames + run `mp_pseudo_label.py`
# 2. Zip and upload a Kaggle Dataset that contains:
#    ```
#    personal_hands/
#      dataset/
#        images/train/ ...
#        images/val/   ...
#        labels/train/ ...
#        labels/val/   ...
#      yolo26_hand_pose.pt   # from models/checkpoints/yolo26_hand_pose.pt
#    ```
# 3. Add that dataset to this notebook (Input).
# 4. Runtime → Accelerator → GPU.
#
# **After training**
# Download from Output:
#   - yolo26_hand_pose_personal_416.onnx
#   - yolo26_hand_pose_personal_320.onnx
#   - yolo26_hand_pose_personal.pt
# Copy the `.onnx` into `gesture-os-control-rs/models/` and test with `GESTURE_INFER=ort`.

# %%
# Install deps (Kaggle usually has torch+CUDA; ultralytics pulls the rest)
import subprocess
import sys

subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-U",
        "ultralytics",
        "onnx",
        "onnxslim",
        "opencv-python-headless",
    ]
)

# %%
from pathlib import Path
import os
import shutil
import yaml
from ultralytics import YOLO

# --- EDIT IF YOUR KAGGLE DATASET NAME / LAYOUT DIFFERS ---
# After you "Add data", Kaggle mounts it under /kaggle/input/<dataset-slug>/
INPUT_ROOT = Path("/kaggle/input")
# Prefer an explicit slug if you know it; else auto-find.
DATASET_SLUG = None  # e.g. "personal-hands-yolo" → /kaggle/input/personal-hands-yolo

EPOCHS = 80
IMGSZ = 416
BATCH = 16  # drop to 8 if OOM
DEVICE = 0  # GPU
EXPORT_SIZES = (320, 416)
PROJECT = Path("/kaggle/working/runs/pose")
NAME = "personal_hand_pose"
# ---------------------------------------------------------


def find_dataset_root() -> Path:
    if DATASET_SLUG:
        root = INPUT_ROOT / DATASET_SLUG
        if not root.is_dir():
            raise FileNotFoundError(f"Missing {root}")
        return root
    # Auto: first input folder that contains dataset/images/train
    for p in sorted(INPUT_ROOT.iterdir()):
        if (p / "dataset" / "images" / "train").is_dir():
            return p
        if (p / "personal_hands" / "dataset" / "images" / "train").is_dir():
            return p / "personal_hands"
        # zip extracted flat: images/train at top
        if (p / "images" / "train").is_dir() and (p / "labels" / "train").is_dir():
            return p
    raise FileNotFoundError(
        f"No dataset under {INPUT_ROOT}. "
        "Upload personal_hands with dataset/images/train + labels/train "
        "and yolo26_hand_pose.pt"
    )


root = find_dataset_root()
print("dataset root:", root)

# Resolve image/label tree
if (root / "dataset" / "images" / "train").is_dir():
    data_dir = root / "dataset"
elif (root / "images" / "train").is_dir():
    data_dir = root
else:
    raise FileNotFoundError(f"Cannot find images/train under {root}")

ckpt = root / "yolo26_hand_pose.pt"
if not ckpt.is_file():
    # common alternate locations
    for alt in (
        root / "checkpoints" / "yolo26_hand_pose.pt",
        root / "models" / "checkpoints" / "yolo26_hand_pose.pt",
    ):
        if alt.is_file():
            ckpt = alt
            break
if not ckpt.is_file():
    raise FileNotFoundError(
        f"Base weights not found next to dataset (looked for yolo26_hand_pose.pt under {root})"
    )

n_train = len(list((data_dir / "images" / "train").glob("*")))
n_val = len(list((data_dir / "images" / "val").glob("*")))
print(f"images train={n_train} val={n_val}")
print("base ckpt:", ckpt, f"({ckpt.stat().st_size / 1e6:.1f} MB)")

# Write yaml with Kaggle-local absolute path (required — laptop path will break)
yaml_path = Path("/kaggle/working/hand_keypoints.yaml")
yaml_path.write_text(
    "\n".join(
        [
            "# Auto-generated for Kaggle — MediaPipe kpt order (21)",
            f"path: {data_dir}",
            "train: images/train",
            "val: images/val",
            "",
            "kpt_shape: [21, 3]",
            # Identity flip_idx: selfie frames; do not remap left/right tips
            "flip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]",
            "",
            "names:",
            "  0: hand",
            "",
        ]
    ),
    encoding="utf-8",
)
print("wrote", yaml_path)
print(yaml_path.read_text())

# %%
# Train
model = YOLO(str(ckpt))
results = model.train(
    data=str(yaml_path),
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    device=DEVICE,
    project=str(PROJECT),
    name=NAME,
    exist_ok=True,
    patience=20,
    pretrained=True,
    # Collected mirrored (selfie); random LR flip breaks tip geometry.
    fliplr=0.0,
    workers=2,
)

best = Path(results.save_dir) / "weights" / "best.pt"
print("best weights:", best)
assert best.is_file(), best

# %%
# Export ONNX for gesture-os-session (must match local: nms=False, opset=17)
out_dir = Path("/kaggle/working")
m2 = YOLO(str(best))
for sz in EXPORT_SIZES:
    exported = m2.export(format="onnx", imgsz=sz, nms=False, simplify=True, opset=17)
    src = Path(exported)
    dst = out_dir / f"yolo26_hand_pose_personal_{sz}.onnx"
    shutil.copy2(src, dst)
    print("wrote", dst, f"{dst.stat().st_size / 1e6:.1f} MB")

pt_dst = out_dir / "yolo26_hand_pose_personal.pt"
shutil.copy2(best, pt_dst)
print("wrote", pt_dst, f"{pt_dst.stat().st_size / 1e6:.1f} MB")

print("\nDownload from /kaggle/working:")
for p in sorted(out_dir.glob("yolo26_hand_pose_personal*")):
    print(" ", p.name)

print(
    """
On laptop:
  cp yolo26_hand_pose_personal_416.onnx ~/gesture-os-control-rs/models/
  export GESTURE_INFER=ort
  export GESTURE_MODEL=models/yolo26_hand_pose_personal_416.onnx
  cargo run -p gesture-os-daemon --bin gesture-os-session --release -- \\
    --screen 1920x1080 --camera 0 --arm
"""
)
