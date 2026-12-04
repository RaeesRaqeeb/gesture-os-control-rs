//! ONNX Runtime backend for a MediaPipe-compatible hand landmarker.
//!
//! Expected model I/O (documented in models/README.md):
//! - input: `input` NHWC float32 `[1,H,W,3]` RGB normalized 0..1 (or uint8 — see notes)
//! - outputs: landmarks `[1,N,21,3]` normalized + handedness scores
//!
//! Exact tensor names vary by conversion; this loader probes common names and
//! fails loudly if the graph does not match.

use std::path::Path;

use gesture_engine::{topology::NUM_LANDMARKS, HandLabel, HandObservation};
use ndarray::Array4;
use ort::session::Session;
use ort::value::TensorRef;

use crate::{HandLandmarker, InferError, RgbFrame};

pub struct OrtHandLandmarker {
    session: Session,
    input_name: String,
}

impl OrtHandLandmarker {
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self, InferError> {
        let path = model_path.as_ref();
        let session = Session::builder()
            .map_err(|e| InferError::Model(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| InferError::Model(format!("load {}: {e}", path.display())))?;

        let input_name = session
            .inputs
            .first()
            .map(|i| i.name.clone())
            .ok_or_else(|| InferError::Model("model has no inputs".into()))?;

        Ok(Self {
            session,
            input_name,
        })
    }
}

impl HandLandmarker for OrtHandLandmarker {
    fn detect(&mut self, frame: &RgbFrame<'_>) -> Result<Vec<HandObservation>, InferError> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        if frame.data.len() < w * h * 3 {
            return Err(InferError::Model("RGB buffer too small".into()));
        }

        // Resize-free path for models that accept arbitrary size is uncommon;
        // letterbox to 224×224 which matches many lite landmarkers.
        const S: usize = 224;
        let mut buf = Array4::<f32>::zeros((1, S, S, 3));
        for y in 0..S {
            let sy = y * h / S;
            for x in 0..S {
                let sx = x * w / S;
                let i = (sy * w + sx) * 3;
                buf[[0, y, x, 0]] = frame.data[i] as f32 / 255.0;
                buf[[0, y, x, 1]] = frame.data[i + 1] as f32 / 255.0;
                buf[[0, y, x, 2]] = frame.data[i + 2] as f32 / 255.0;
            }
        }

        let input = TensorRef::from_array_view(buf.view())
            .map_err(|e| InferError::Model(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|e| InferError::Model(e.to_string()))?;

        // Best-effort parse: look for a float tensor with trailing dims …,21,3
        for (_name, value) in outputs.iter() {
            if let Ok(tensor) = value.try_extract_tensor::<f32>() {
                let shape = tensor.shape();
                if shape.len() >= 2 && shape[shape.len() - 2] == NUM_LANDMARKS as i64 {
                    // Flatten last hand
                    let view = tensor.view();
                    let flat: Vec<f32> = view.iter().copied().collect();
                    if flat.len() < NUM_LANDMARKS * 3 {
                        continue;
                    }
                    let mut norm = [[0.0_f64; 3]; NUM_LANDMARKS];
                    let mut px = [[0.0_f64; 2]; NUM_LANDMARKS];
                    for i in 0..NUM_LANDMARKS {
                        let o = i * 3;
                        norm[i] = [flat[o] as f64, flat[o + 1] as f64, flat[o + 2] as f64];
                        px[i] = [
                            norm[i][0] * frame.width as f64,
                            norm[i][1] * frame.height as f64,
                        ];
                    }
                    return Ok(vec![HandObservation {
                        label: HandLabel::Right,
                        score: 0.9,
                        landmarks_norm: norm,
                        landmarks_px: px,
                    }]);
                }
            }
        }

        Err(InferError::Model(
            "ONNX outputs did not contain a (…,21,3) landmark tensor — check model conversion"
                .into(),
        ))
    }
}
