//! Hand landmarker abstraction + Linux camera capture.
//!
//! Production laptop path (default): V4L2 (`v4l`, YUYV→RGB) frames → in-process
//! YOLO26 hand-pose via ONNX Runtime (`OrtHandLandmarker`, `--features ort`).
//! Optional fallback: MediaPipe Tasks Python worker (`MpProcessLandmarker`).
//! Cloud CI uses [`MockLandmarker`] / `--dry-run` (no camera or model blob).
//!
//! Select backend with `GESTURE_INFER=ort|mediapipe|hybrid` (default `ort` when
//! the model file is present). Hybrid = YOLO every frame + MediaPipe on demand.

use gesture_engine::{HandLabel, HandObservation};
use thiserror::Error;

mod capture;
#[cfg(feature = "ort")]
mod hybrid;
mod mp_process;

pub use capture::{CameraCapture, CaptureError, OwnedRgbFrame, V4lCamera};
#[cfg(feature = "ort")]
pub use hybrid::HybridLandmarker;
pub use mp_process::MpProcessLandmarker;

#[derive(Debug, Error)]
pub enum InferError {
    #[error("model error: {0}")]
    Model(String),
    #[error("backend unavailable: {0}")]
    Unavailable(String),
}

/// RGB888 frame buffer (row-major).
pub struct RgbFrame<'a> {
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

pub trait HandLandmarker: Send {
    fn detect(&mut self, frame: &RgbFrame<'_>) -> Result<Vec<HandObservation>, InferError>;

    /// Optional per-frame tag for live logs (e.g. hybrid `mp=1`).
    fn debug_tag(&self) -> String {
        String::new()
    }
}

/// Deterministic stub for tests / headless CI.
#[derive(Debug, Default)]
pub struct MockLandmarker {
    pub next: Vec<HandObservation>,
}

impl HandLandmarker for MockLandmarker {
    fn detect(&mut self, _frame: &RgbFrame<'_>) -> Result<Vec<HandObservation>, InferError> {
        Ok(self.next.clone())
    }
}

/// Apply selfie (horizontal flip) handedness correction after detection.
pub fn apply_selfie_labels(obs: &mut [HandObservation]) {
    for o in obs {
        o.label = gesture_engine::selfie_hand_label(o.label);
    }
}

#[cfg(feature = "ort")]
mod onnx;

#[cfg(feature = "ort")]
pub use onnx::OrtHandLandmarker;

/// Placeholder when `ort` feature is off — documents the intended API.
#[cfg(not(feature = "ort"))]
pub struct OrtHandLandmarker;

#[cfg(not(feature = "ort"))]
impl OrtHandLandmarker {
    pub fn load(_model_path: impl AsRef<std::path::Path>) -> Result<Self, InferError> {
        Err(InferError::Unavailable(
            "rebuild with `--features ort` (default) and place YOLO26 ONNX under models/".into(),
        ))
    }
}

#[cfg(not(feature = "ort"))]
impl HandLandmarker for OrtHandLandmarker {
    fn detect(&mut self, _frame: &RgbFrame<'_>) -> Result<Vec<HandObservation>, InferError> {
        Err(InferError::Unavailable("ort feature disabled".into()))
    }
}

pub fn parse_hand_label(s: &str) -> Option<HandLabel> {
    match s.to_ascii_lowercase().as_str() {
        "left" => Some(HandLabel::Left),
        "right" => Some(HandLabel::Right),
        _ => None,
    }
}

/// Which landmarker backend to prefer for live sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferBackend {
    Ort,
    MediaPipe,
    /// YOLO every frame (cursor) + MediaPipe when left hand / probe needs accuracy.
    Hybrid,
}

impl InferBackend {
    /// Parse `GESTURE_INFER` (`ort` | `mediapipe` | `hybrid`). Default: `ort`.
    pub fn from_env() -> Self {
        match std::env::var("GESTURE_INFER")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "mediapipe" | "mp" | "python" => Self::MediaPipe,
            "hybrid" | "both" | "yolo+mp" | "yolo_mp" => Self::Hybrid,
            _ => Self::Ort,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gesture_engine::topology::NUM_LANDMARKS;

    #[test]
    fn mock_returns_injected_hands() {
        let mut m = MockLandmarker::default();
        let mut norm = [[0.0; 3]; NUM_LANDMARKS];
        let mut px = [[0.0; 2]; NUM_LANDMARKS];
        for i in 0..NUM_LANDMARKS {
            norm[i] = [0.5, 0.5, 0.0];
            px[i] = [640.0, 360.0];
        }
        m.next.push(HandObservation {
            label: HandLabel::Right,
            score: 0.9,
            landmarks_norm: norm,
            landmarks_px: px,
        });
        let frame = RgbFrame {
            width: 64,
            height: 64,
            data: &[0u8; 64 * 64 * 3],
        };
        let out = m.detect(&frame).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].label, HandLabel::Right);
    }

    #[test]
    fn flip_horizontal_swaps_edges() {
        let mut frame = OwnedRgbFrame {
            width: 2,
            height: 1,
            data: vec![1, 2, 3, 4, 5, 6],
        };
        frame.flip_horizontal_inplace();
        assert_eq!(frame.data, vec![4, 5, 6, 1, 2, 3]);
    }
}
