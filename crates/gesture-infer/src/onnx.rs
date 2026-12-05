//! YOLO26 hand-pose ONNX Runtime backend (NMS-free end-to-end head).
//!
//! Expected model (e.g. `models/yolo26_hand_pose_fp16.onnx` from
//! [vbalab/YOLO26s-pose-hands](https://github.com/vbalab/YOLO26s-pose-hands) /
//! [poptoz/yolo26-hand-pose-face-detection](https://huggingface.co/poptoz/yolo26-hand-pose-face-detection)):
//! - input `images`: NCHW float32 `[1, 3, S, S]` RGB normalized 0..1 (S typically 640)
//! - output `output0`: `[1, 300, 69]` rows of
//!   `[x1,y1,x2,y2, conf, class, kp0_x,kp0_y,kp0_vis, … kp20_…]`
//!   with 21 MediaPipe-order keypoints in letterbox pixel space.
//!
//! No NMS is required; filter by confidence and keep up to two hands.

use std::path::Path;

use gesture_engine::{topology::NUM_LANDMARKS, HandLabel, HandObservation};
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use tracing::{info, warn};

use crate::{HandLandmarker, InferError, RgbFrame};

/// Default detection confidence gate (YOLO box score).
const DEFAULT_CONF: f32 = 0.25;
/// Max hands returned per frame (matches MediaPipe `max_num_hands=2`).
const MAX_HANDS: usize = 2;

/// Prefer CUDA EP when built with `ort-cuda`, unless `GESTURE_ORT_EP=cpu`.
///
/// Set `GESTURE_ORT_EP=cuda` to force (no-op without the feature).
fn prefer_cuda_ep() -> bool {
    match std::env::var("GESTURE_ORT_EP")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "cpu" => false,
        "cuda" | "gpu" => cfg!(feature = "ort-cuda"),
        _ => cfg!(feature = "ort-cuda"),
    }
}

/// Preload CUDA/cuDNN dylibs so the CUDA EP does not silently fall back to CPU.
///
/// Looks at `GESTURE_CUDA_LIB` / `GESTURE_CUDNN_LIB`, then `.venv-ort-cuda/.../nvidia/{cu13,cudnn}/lib`.
#[cfg(feature = "ort-cuda")]
fn preload_cuda_dylibs() {
    use std::path::{Path, PathBuf};

    let candidates_cuda = [
        std::env::var_os("GESTURE_CUDA_LIB").map(PathBuf::from),
        Some(PathBuf::from(".venv-ort-cuda/lib/python3.14/site-packages/nvidia/cu13/lib")),
        Some(PathBuf::from(".venv-ort-cuda/lib/python3.12/site-packages/nvidia/cu13/lib")),
        Some(PathBuf::from(".venv-ort-cuda/lib/python3.13/site-packages/nvidia/cu13/lib")),
    ];
    let candidates_cudnn = [
        std::env::var_os("GESTURE_CUDNN_LIB").map(PathBuf::from),
        Some(PathBuf::from(".venv-ort-cuda/lib/python3.14/site-packages/nvidia/cudnn/lib")),
        Some(PathBuf::from(".venv-ort-cuda/lib/python3.12/site-packages/nvidia/cudnn/lib")),
        Some(PathBuf::from(".venv-ort-cuda/lib/python3.13/site-packages/nvidia/cudnn/lib")),
    ];

    let cuda_root = candidates_cuda
        .into_iter()
        .flatten()
        .find(|p| p.join("libcudart.so.13").is_file() || p.join("libcublasLt.so.13").is_file());
    let cudnn_root = candidates_cudnn
        .into_iter()
        .flatten()
        .find(|p| p.join("libcudnn.so.9").is_file());

    match (cuda_root.as_deref(), cudnn_root.as_deref()) {
        (None, None) => {
            warn!(
                "CUDA EP requested but no CUDA/cuDNN libs found. Run ./scripts/setup_ort_cuda_libs.sh \
                 (or set GESTURE_CUDA_LIB / GESTURE_CUDNN_LIB). Falling back to CPU — expect ~60–80 ms @416."
            );
        }
        (cuda, cudnn) => {
            if let Err(e) = ort::ep::cuda::preload_dylibs(cuda.map(Path::new), cudnn.map(Path::new)) {
                warn!(
                    error = %e,
                    cuda = ?cuda,
                    cudnn = ?cudnn,
                    "CUDA/cuDNN preload failed — CUDA EP will likely fall back to CPU"
                );
            } else {
                info!(cuda = ?cuda, cudnn = ?cudnn, "preloaded CUDA/cuDNN dylibs for ORT");
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Letterbox {
    /// Input square size (model height/width).
    size: usize,
    /// `min(size/src_w, size/src_h)`.
    ratio: f32,
    /// Pad left (pixels in letterboxed canvas).
    pad_x: f32,
    /// Pad top (pixels in letterboxed canvas).
    pad_y: f32,
    src_w: u32,
    src_h: u32,
}

impl Letterbox {
    fn from_frame(src_w: u32, src_h: u32, size: usize) -> Self {
        let size_f = size as f32;
        let ratio = (size_f / src_w as f32).min(size_f / src_h as f32);
        let new_w = (src_w as f32 * ratio).round();
        let new_h = (src_h as f32 * ratio).round();
        let pad_x = ((size_f - new_w) / 2.0).round();
        let pad_y = ((size_f - new_h) / 2.0).round();
        Self {
            size,
            ratio,
            pad_x,
            pad_y,
            src_w,
            src_h,
        }
    }

    fn undo_xy(&self, x: f32, y: f32) -> (f64, f64) {
        let ox = ((x - self.pad_x) / self.ratio) as f64;
        let oy = ((y - self.pad_y) / self.ratio) as f64;
        (
            ox.clamp(0.0, self.src_w.saturating_sub(1) as f64),
            oy.clamp(0.0, self.src_h.saturating_sub(1) as f64),
        )
    }
}

pub struct OrtHandLandmarker {
    /// Kept alive for the session (Environment is Arc-backed; clone is cheap).
    _env: Environment,
    session: Session,
    input_name: String,
    input_size: usize,
    conf_threshold: f32,
    /// Reused NCHW letterbox tensor to avoid per-frame allocation.
    input_buf: Array4<f32>,
}

impl OrtHandLandmarker {
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self, InferError> {
        Self::load_with_conf(model_path, DEFAULT_CONF)
    }

    pub fn load_with_conf(
        model_path: impl AsRef<Path>,
        conf_threshold: f32,
    ) -> Result<Self, InferError> {
        let path = model_path.as_ref();
        let prefer_cuda = prefer_cuda_ep();
        #[cfg(feature = "ort-cuda")]
        if prefer_cuda {
            preload_cuda_dylibs();
        }
        // Register CUDA EP once (session only). Registering on both env + session
        // errors with "Provider CUDAExecutionProvider has already been registered."
        let env = ort::init()
            .with_name("gesture-os-yolo26")
            .build()
            .map_err(|e| InferError::Model(format!("ort env: {e}")))?;

        let threads = std::env::var("GESTURE_ORT_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().clamp(2, 4))
                    .unwrap_or(4)
            });

        let mut session_builder = Session::builder(&env)
            .map_err(|e| InferError::Model(e.to_string()))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| InferError::Model(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| InferError::Model(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| InferError::Model(e.to_string()))?;

        #[cfg(feature = "ort-cuda")]
        if prefer_cuda {
            session_builder = session_builder
                .with_execution_providers([ort::ep::CUDA::default().with_device_id(0).build()])
                .map_err(|e| InferError::Model(format!("cuda ep: {e}")))?;
        }

        let session = session_builder
            .commit_from_file(path)
            .map_err(|e| InferError::Model(format!("load {}: {e}", path.display())))?;

        let input = session
            .inputs()
            .first()
            .ok_or_else(|| InferError::Model("model has no inputs".into()))?;
        let input_name = input.name().to_string();
        // Prefer static NCHW H (=W) from the ONNX graph (320/416/640 exports).
        let probed = input
            .dtype()
            .tensor_shape()
            .and_then(|shape| {
                let dims: Vec<i64> = shape.iter().copied().collect();
                if dims.len() == 4 && dims[2] > 0 && dims[2] == dims[3] {
                    Some(dims[2] as usize)
                } else {
                    None
                }
            })
            .unwrap_or(640);
        let input_size = std::env::var("GESTURE_YOLO_IMGSZ")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|n: &usize| *n >= 160 && *n <= 1280)
            .unwrap_or(probed);

        info!(
            model = %path.display(),
            input = %input_name,
            input_size,
            ort_threads = threads,
            conf_threshold,
            prefer_cuda,
            "YOLO26 ONNX Runtime hand-pose landmarker ready"
        );

        Ok(Self {
            _env: env,
            session,
            input_name,
            input_size,
            conf_threshold,
            input_buf: Array4::<f32>::zeros((1, 3, input_size, input_size)),
        })
    }
}

fn letterbox_nchw_into(
    frame: &RgbFrame<'_>,
    lb: Letterbox,
    buf: &mut Array4<f32>,
) -> Result<(), InferError> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if frame.data.len() < w * h * 3 {
        return Err(InferError::Model("RGB buffer too small".into()));
    }
    let s = lb.size;
    // Ultralytics letterbox pad color is 114/255.
    let pad = 114.0 / 255.0;
    buf.fill(pad);

    let new_w = (w as f32 * lb.ratio).round() as usize;
    let new_h = (h as f32 * lb.ratio).round() as usize;
    let pad_x = lb.pad_x as usize;
    let pad_y = lb.pad_y as usize;
    let inv_ratio = 1.0 / lb.ratio;

    for dy in 0..new_h {
        let sy = ((dy as f32) * inv_ratio) as usize;
        let sy = sy.min(h.saturating_sub(1));
        let oy = pad_y + dy;
        if oy >= s {
            continue;
        }
        let row = sy * w;
        for dx in 0..new_w {
            let sx = ((dx as f32) * inv_ratio) as usize;
            let sx = sx.min(w.saturating_sub(1));
            let i = (row + sx) * 3;
            let ox = pad_x + dx;
            if ox >= s {
                continue;
            }
            buf[[0, 0, oy, ox]] = frame.data[i] as f32 * (1.0 / 255.0);
            buf[[0, 1, oy, ox]] = frame.data[i + 1] as f32 * (1.0 / 255.0);
            buf[[0, 2, oy, ox]] = frame.data[i + 2] as f32 * (1.0 / 255.0);
        }
    }
    Ok(())
}

/// Decode YOLO26 NMS-free pose rows into [`HandObservation`]s (MediaPipe landmark order).
fn decode_yolo26_hands(
    flat: &[f32],
    rows: usize,
    cols: usize,
    conf_threshold: f32,
    lb: Letterbox,
) -> Vec<HandObservation> {
    if rows == 0 || cols < 6 + NUM_LANDMARKS * 3 {
        return Vec::new();
    }

    let mut scored: Vec<(f32, usize)> = Vec::new();
    for r in 0..rows {
        let conf = flat[r * cols + 4];
        if conf >= conf_threshold {
            scored.push((conf, r));
        }
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(MAX_HANDS);

    let mut hands = Vec::with_capacity(scored.len());
    for (conf, r) in scored {
        let off = r * cols;
        let mut norm = [[0.0_f64; 3]; NUM_LANDMARKS];
        let mut px = [[0.0_f64; 2]; NUM_LANDMARKS];
        for k in 0..NUM_LANDMARKS {
            let base = off + 6 + k * 3;
            let (x, y) = lb.undo_xy(flat[base], flat[base + 1]);
            let vis = flat[base + 2] as f64;
            px[k] = [x, y];
            norm[k] = [
                x / lb.src_w.max(1) as f64,
                y / lb.src_h.max(1) as f64,
                vis,
            ];
        }
        hands.push(HandObservation {
            label: HandLabel::Right, // filled by assign_handedness
            score: conf as f64,
            landmarks_norm: norm,
            landmarks_px: px,
        });
    }
    assign_handedness(&mut hands, lb.src_w);
    hands
}

/// Assign MediaPipe-style *raw* labels for an already selfie-flipped frame.
///
/// The live session always calls [`crate::apply_selfie_labels`] after detect
/// (same as the MediaPipe worker). MediaPipe returns anatomical labels on the
/// flipped image (user's right hand → model says Left); selfie swap then yields
/// user-perspective Right = pointer.
///
/// Screen-x must match that raw convention: left-of-frame → Right, right-of-frame
/// → Left, so after selfie swap left-of-view is Left and right-of-view is Right.
fn assign_handedness(hands: &mut [HandObservation], src_w: u32) {
    match hands.len() {
        0 => {}
        1 => {
            // Prefer pointer (user Right after selfie): treat as raw Left when
            // the hand sits on the right half, else raw Right.
            let cx = palm_x(&hands[0]);
            hands[0].label = if cx < src_w as f64 * 0.5 {
                HandLabel::Right // left-of-frame → raw Right → selfie Left
            } else {
                HandLabel::Left // right-of-frame → raw Left → selfie Right (pointer)
            };
        }
        _ => {
            // Sort by x: left-of-frame first.
            let mut order: Vec<usize> = (0..hands.len()).collect();
            order.sort_by(|&a, &b| {
                palm_x(&hands[a])
                    .partial_cmp(&palm_x(&hands[b]))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let left_of_frame = order[0];
            let right_of_frame = order[order.len() - 1];
            // Raw labels (pre-selfie): opposite of screen side.
            hands[left_of_frame].label = HandLabel::Right;
            hands[right_of_frame].label = HandLabel::Left;
            for (i, h) in hands.iter_mut().enumerate() {
                if i != left_of_frame && i != right_of_frame {
                    h.label = if palm_x(h) < src_w as f64 * 0.5 {
                        HandLabel::Right
                    } else {
                        HandLabel::Left
                    };
                }
            }
        }
    }
}

fn palm_x(h: &HandObservation) -> f64 {
    // Prefer wrist; fall back to mean of available landmarks.
    if h.landmarks_px[0][0] > 0.0 || h.landmarks_px[0][1] > 0.0 {
        return h.landmarks_px[0][0];
    }
    let mut sx = 0.0;
    for p in &h.landmarks_px {
        sx += p[0];
    }
    sx / NUM_LANDMARKS as f64
}

impl HandLandmarker for OrtHandLandmarker {
    fn detect(&mut self, frame: &RgbFrame<'_>) -> Result<Vec<HandObservation>, InferError> {
        use std::time::Instant;
        let lb = Letterbox::from_frame(frame.width, frame.height, self.input_size);
        let t_lb = Instant::now();
        letterbox_nchw_into(frame, lb, &mut self.input_buf)?;
        let letterbox_ms = t_lb.elapsed().as_secs_f64() * 1000.0;
        let input = TensorRef::from_array_view(self.input_buf.view())
            .map_err(|e| InferError::Model(e.to_string()))?;
        let t_run = Instant::now();
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|e| InferError::Model(e.to_string()))?;
        let ort_run_ms = t_run.elapsed().as_secs_f64() * 1000.0;
        // Occasional detail so live ticks can be cross-checked (letterbox vs ORT run).
        static DETAIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = DETAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n % 30 == 0 {
            tracing::info!(
                letterbox_ms = format!("{letterbox_ms:.1}"),
                ort_run_ms = format!("{ort_run_ms:.1}"),
                input_size = self.input_size,
                "ort detect detail"
            );
        }

        for (_name, value) in outputs.iter() {
            let Ok((shape, data)) = value.try_extract_tensor::<f32>() else {
                continue;
            };
            let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
            // Prefer end-to-end `[1, N, C]` with C = 6 + 21*3.
            if shape.len() == 3 && shape[2] >= 6 + NUM_LANDMARKS * 3 {
                let rows = shape[1];
                let cols = shape[2];
                return Ok(decode_yolo26_hands(
                    data,
                    rows,
                    cols,
                    self.conf_threshold,
                    lb,
                ));
            }
            // Some exports use `[1, C, N]`.
            if shape.len() == 3 && shape[1] >= 6 + NUM_LANDMARKS * 3 && shape[2] > shape[1] {
                let cols = shape[1];
                let rows = shape[2];
                let mut transposed = vec![0.0_f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        transposed[r * cols + c] = data[c * rows + r];
                    }
                }
                return Ok(decode_yolo26_hands(
                    &transposed,
                    rows,
                    cols,
                    self.conf_threshold,
                    lb,
                ));
            }
        }

        Err(InferError::Model(
            "ONNX outputs did not contain YOLO26 pose rows (expected [1,N,69] or similar)"
                .into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_filters_and_labels_by_x_raw_for_selfie_swap() {
        let lb = Letterbox::from_frame(640, 480, 640);
        // Two synthetic rows: left + right wrists in letterbox space.
        let cols = 6 + NUM_LANDMARKS * 3;
        let mut flat = vec![0.0_f32; 2 * cols];
        // hand A (left side of flipped frame) → raw Right (→ selfie Left)
        flat[4] = 0.9;
        flat[6] = 100.0; // kp0 x
        flat[7] = 200.0;
        // hand B (right side) → raw Left (→ selfie Right / pointer)
        let o = cols;
        flat[o + 4] = 0.8;
        flat[o + 6] = 500.0;
        flat[o + 7] = 200.0;
        let hands = decode_yolo26_hands(&flat, 2, cols, 0.25, lb);
        assert_eq!(hands.len(), 2);
        assert_eq!(hands[0].label, HandLabel::Right);
        assert_eq!(hands[1].label, HandLabel::Left);
        assert!(hands[0].landmarks_px[0][0] < hands[1].landmarks_px[0][0]);

        // After session selfie swap, sides match user perspective.
        let mut swapped = hands.clone();
        crate::apply_selfie_labels(&mut swapped);
        assert_eq!(swapped[0].label, HandLabel::Left);
        assert_eq!(swapped[1].label, HandLabel::Right);
    }

    #[test]
    fn single_hand_right_of_frame_becomes_pointer_after_selfie() {
        let lb = Letterbox::from_frame(640, 480, 640);
        let cols = 6 + NUM_LANDMARKS * 3;
        let mut flat = vec![0.0_f32; cols];
        flat[4] = 0.95;
        flat[6] = 480.0;
        flat[7] = 240.0;
        let mut hands = decode_yolo26_hands(&flat, 1, cols, 0.25, lb);
        assert_eq!(hands[0].label, HandLabel::Left); // raw
        crate::apply_selfie_labels(&mut hands);
        assert_eq!(hands[0].label, HandLabel::Right); // pointer
    }

    #[test]
    fn letterbox_undo_roundtrip_center() {
        let lb = Letterbox::from_frame(640, 480, 640);
        // Center of original maps near letterbox center.
        let x = lb.pad_x + 320.0 * lb.ratio;
        let y = lb.pad_y + 240.0 * lb.ratio;
        let (ox, oy) = lb.undo_xy(x, y);
        assert!((ox - 320.0).abs() < 2.0, "ox={ox}");
        assert!((oy - 240.0).abs() < 2.0, "oy={oy}");
    }
}
