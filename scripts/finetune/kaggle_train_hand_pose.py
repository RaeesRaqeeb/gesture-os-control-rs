# %% [markdown]
# Personal YOLO26 hand-pose fine-tune (Kaggle GPU)
#
# Your uploaded zip layout (matches this script):
# ```
# data/personal_hands/dataset/images/{train,val}
# data/personal_hands/dataset/labels/{train,val}
# models/checkpoints/yolo26_hand_pose.pt
# ```
#
# Add the dataset as **Input**, Runtime → GPU, then Run All.
# Download from `/kaggle/working`:
#   yolo26_hand_pose_personal_{320,416}.onnx + .pt

# %%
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
import shutil
import torch
from ultralytics import YOLO

EPOCHS = 80
IMGSZ = 416
# BATCH is TOTAL across GPUs (Ultralytics splits it). 2×T4 ≈ 48–64 per card.
BATCH = 96  # OOM → 80 → 64 → 48
EXPORT_SIZES = (320, 416)
PROJECT = Path("/kaggle/working/runs/pose")
NAME = "personal_hand_pose"
INPUT_ROOT = Path("/kaggle/input")
WORKERS = 8

n_gpu = torch.cuda.device_count()
print(f"CUDA devices: {n_gpu}")
for i in range(n_gpu):
    print(f"  [{i}] {torch.cuda.get_device_name(i)}")
# Use EVERY visible GPU (T4 x2 → [0, 1])
DEVICE = list(range(n_gpu)) if n_gpu > 1 else (0 if n_gpu == 1 else "cpu")
print("training device:", DEVICE, "batch(total):", BATCH)


def list_inputs() -> None:
    print("=== /kaggle/input tree (depth≤4) ===")
    if not INPUT_ROOT.is_dir():
        print("MISSING", INPUT_ROOT, "- add your dataset via Add data")
        return
    for p in sorted(INPUT_ROOT.rglob("*")):
        try:
            rel = p.relative_to(INPUT_ROOT)
        except ValueError:
            continue
        if len(rel.parts) > 4:
            continue
        mark = "dir" if p.is_dir() else f"file:{p.stat().st_size}"
        print(f"  {rel}  ({mark})")


def find_data_dir() -> Path:
    """Find Ultralytics pose dataset root (folder that contains images/train)."""
    candidates: list[Path] = []
    for train_img in INPUT_ROOT.rglob("images/train"):
        if not train_img.is_dir():
            continue
        root = train_img.parent.parent  # .../dataset
        labels = root / "labels" / "train"
        if labels.is_dir():
            candidates.append(root)
    # Also accept flat images/train + labels/train under same parent
    for train_img in INPUT_ROOT.rglob("train"):
        if not train_img.is_dir():
            continue
        # skip label trains and nested noise
        if train_img.parent.name == "labels":
            continue
        if train_img.parent.name == "images":
            continue
        # dataset/train (no images/ wrapper) — rare
        labels = train_img.parent / "labels" / "train"
        imgs_ok = any(train_img.glob("*.jpg")) or any(train_img.glob("*.png"))
        if labels.is_dir() and imgs_ok:
            candidates.append(train_img.parent)

    # Prefer path containing personal_hands/dataset
    preferred = [c for c in candidates if "personal_hands" in str(c)]
    pick = preferred[0] if preferred else (candidates[0] if candidates else None)
    if pick is None:
        list_inputs()
        raise FileNotFoundError(
            "Could not find dataset/images/train under /kaggle/input. "
            "In the notebook: Add data → your 'Gesture base model…' dataset."
        )
    return pick


def find_base_ckpt() -> Path:
    """Prefer previous personal.pt (continue fine-tune); else base hand weights."""
    personal = list(INPUT_ROOT.rglob("yolo26_hand_pose_personal.pt"))
    if personal:
        print("continuing from personal checkpoint:", personal[0])
        return personal[0]
    base = list(INPUT_ROOT.rglob("yolo26_hand_pose.pt"))
    if base:
        return base[0]
    list_inputs()
    raise FileNotFoundError(
        "No yolo26_hand_pose.pt / yolo26_hand_pose_personal.pt under /kaggle/input"
    )


list_inputs()
data_dir = find_data_dir()
ckpt = find_base_ckpt()

n_train = len(list((data_dir / "images" / "train").glob("*")))
n_val = len(list((data_dir / "images" / "val").glob("*")))
print("data_dir:", data_dir)
print(f"images train={n_train} val={n_val}")
print("base ckpt:", ckpt, f"({ckpt.stat().st_size / 1e6:.1f} MB)")
assert n_train > 0, "train image folder empty"

# Kaggle-local yaml (ignore laptop absolute path in uploaded hand_keypoints.yaml)
yaml_path = Path("/kaggle/working/hand_keypoints.yaml")
yaml_path.write_text(
    "\n".join(
        [
            "# Auto-generated for Kaggle — MediaPipe 21-kpt order",
            f"path: {data_dir}",
            "train: images/train",
            "val: images/val",
            "",
            "kpt_shape: [21, 3]",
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
# Multi-GPU: Ultralytics DDP. In a Kaggle *notebook*, DDP can be flaky —
# if train() hangs/errors on device=[0,1], run the FALLBACK cell below instead.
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
    fliplr=0.0,  # selfie frames — do not LR-flip
    workers=WORKERS,
    cache="ram",  # pin dataset in RAM for faster epochs
    amp=True,
)

# Ultralytics may return a Results object OR a dict (multi-GPU / newer builds).
def _best_pt(train_out) -> Path:
    candidates = [
        PROJECT / NAME / "weights" / "best.pt",
        Path("/kaggle/working/runs/pose/personal_hand_pose/weights/best.pt"),
    ]
    save_dir = getattr(train_out, "save_dir", None)
    if save_dir is None and isinstance(train_out, dict):
        save_dir = train_out.get("save_dir")
    if save_dir is not None:
        candidates.insert(0, Path(save_dir) / "weights" / "best.pt")
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"best.pt not found; tried: {candidates}")


best = _best_pt(results)
print("best weights:", best)
assert best.is_file(), best

# %%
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

# %% [markdown]
# ### Fallback if notebook DDP fails (both GPUs via torchrun)
# Interrupt, then run this in a **new code cell** (after the setup/yaml cells succeeded):
# ```python
# %%writefile /kaggle/working/train_ddp.py
# from pathlib import Path
# from ultralytics import YOLO
# YOLO("/kaggle/input/.../yolo26_hand_pose_personal.pt").train(
#     data="/kaggle/working/hand_keypoints.yaml",
#     epochs=80, imgsz=416, batch=96, device=[0, 1],
#     project="/kaggle/working/runs/pose", name="personal_hand_pose",
#     exist_ok=True, patience=20, fliplr=0.0, workers=8, cache="ram", amp=True,
# )
# ```
# ```bash
# !torchrun --nproc_per_node=2 /kaggle/working/train_ddp.py
# ```
