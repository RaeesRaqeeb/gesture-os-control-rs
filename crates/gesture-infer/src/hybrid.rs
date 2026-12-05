//! Hybrid landmarker: YOLO/ORT every frame (fast cursor) + MediaPipe on demand
//! (accurate left-hand / OK gestures).
//!
//! Label convention matches YOLO/MediaPipe *before* session `apply_selfie_labels`:
//! - raw `Left`  → after selfie = user Right (pointer)
//! - raw `Right` → after selfie = user Left (OK / system gestures)
//!
//! MediaPipe runs when YOLO sees a raw-Right hand or two hands, while a cached
//! OK hand is fresh, or on a slow probe. Pointer landmarks always come from YOLO.

use gesture_engine::{HandLabel, HandObservation};
use tracing::debug;

use crate::mp_process::MpProcessLandmarker;
use crate::onnx::OrtHandLandmarker;
use crate::{HandLandmarker, InferError, RgbFrame};

pub struct HybridLandmarker {
    ort: OrtHandLandmarker,
    mp: MpProcessLandmarker,
    frame_i: u64,
    /// Probe MediaPipe every N frames even with no left (catch MP-only OK hand).
    mp_probe_every: u64,
    /// Keep serving/refreshing a cached OK hand for this many frames after last MP hit.
    left_ttl_frames: u64,
    /// Cached MediaPipe hand with raw `Right` label (user Left after selfie).
    cached_ok: Option<HandObservation>,
    cached_ok_frame: u64,
    last_ran_mp: bool,
}

impl HybridLandmarker {
    pub fn new(ort: OrtHandLandmarker, mp: MpProcessLandmarker) -> Self {
        let mp_probe_every = std::env::var("GESTURE_HYBRID_MP_EVERY")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);
        let left_ttl_frames = std::env::var("GESTURE_HYBRID_LEFT_TTL")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        Self {
            ort,
            mp,
            frame_i: 0,
            mp_probe_every: mp_probe_every.max(1),
            left_ttl_frames: left_ttl_frames.max(1),
            cached_ok: None,
            cached_ok_frame: 0,
            last_ran_mp: false,
        }
    }

    fn ok_cache_fresh(&self) -> bool {
        self.cached_ok.is_some()
            && self.frame_i.saturating_sub(self.cached_ok_frame) <= self.left_ttl_frames
    }

    fn should_run_mp(&self, yolo: &[HandObservation]) -> bool {
        // raw Right = OK / user-left side after selfie.
        let yolo_ok_side = yolo.iter().any(|h| h.label == HandLabel::Right);
        let two_hands = yolo.len() >= 2;
        let probe = self.frame_i % self.mp_probe_every == 0;
        let refresh_ok = self.ok_cache_fresh() && self.frame_i % 2 == 0;
        yolo_ok_side || two_hands || probe || refresh_ok
    }

    fn merge(
        &mut self,
        yolo: Vec<HandObservation>,
        mp: Option<Vec<HandObservation>>,
    ) -> Vec<HandObservation> {
        if let Some(ref mp_hands) = mp {
            // MP raw Right → selfie Left (OK hand).
            if let Some(ok) = mp_hands.iter().find(|h| h.label == HandLabel::Right) {
                self.cached_ok = Some(ok.clone());
                self.cached_ok_frame = self.frame_i;
            } else if !self.ok_cache_fresh() {
                self.cached_ok = None;
            }
        } else if !self.ok_cache_fresh() {
            self.cached_ok = None;
        }

        // YOLO raw Left → selfie Right (pointer). Prefer highest-score if several.
        let mut pointers: Vec<HandObservation> = yolo
            .iter()
            .filter(|h| h.label == HandLabel::Left)
            .cloned()
            .collect();
        if pointers.is_empty() {
            // Single-hand edge case: take best detection as pointer.
            if let Some(best) = yolo
                .iter()
                .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal))
            {
                let mut h = best.clone();
                h.label = HandLabel::Left;
                pointers.push(h);
            }
        } else if pointers.len() > 1 {
            pointers.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            pointers.truncate(1);
        }

        let mut out = pointers;

        if let Some(ok) = self.cached_ok.clone() {
            if self.ok_cache_fresh() {
                out.push(ok);
            }
        } else {
            // No MP cache: fall back to YOLO raw Right as OK hand.
            if let Some(ok) = yolo.iter().find(|h| h.label == HandLabel::Right) {
                out.push(ok.clone());
            }
        }

        out
    }
}

impl HandLandmarker for HybridLandmarker {
    fn detect(&mut self, frame: &RgbFrame<'_>) -> Result<Vec<HandObservation>, InferError> {
        self.frame_i = self.frame_i.saturating_add(1);
        let yolo = self.ort.detect(frame)?;
        let run_mp = self.should_run_mp(&yolo);
        self.last_ran_mp = run_mp;

        let mp = if run_mp {
            match self.mp.detect(frame) {
                Ok(h) => Some(h),
                Err(e) => {
                    debug!(error = %e, "hybrid MediaPipe detect failed; using YOLO only");
                    None
                }
            }
        } else {
            None
        };

        Ok(self.merge(yolo, mp))
    }

    fn debug_tag(&self) -> String {
        if self.last_ran_mp {
            "hybrid_mp=1".into()
        } else {
            "hybrid_mp=0".into()
        }
    }
}
