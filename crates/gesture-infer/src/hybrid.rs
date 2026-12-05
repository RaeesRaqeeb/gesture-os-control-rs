//! Hybrid landmarker (v2):
//! - **YOLO every frame** → fast pointer *palm* (cursor only)
//! - **MediaPipe** → *all* landmarks for clicks / OK / system gestures
//!
//! Pre-selfie labels (session applies selfie after detect):
//! - raw `Left`  → user Right (pointer)
//! - raw `Right` → user Left (OK)
//!
//! MediaPipe runs every frame when a left/OK hand is present, otherwise on a
//! cadence (default every 2 frames). Between MP frames we keep the last MP
//! hands and only move the pointer palm from YOLO — cursor stays smooth without
//! stacking full YOLO+MP cost every frame. YOLO landmarks are never used alone
//! for gestures (avoids left-hand-as-cursor and tip noise).

use gesture_engine::topology::{
    INDEX_MCP, MIDDLE_MCP, NUM_LANDMARKS, PINKY_MCP, RING_MCP, WRIST,
};
use gesture_engine::{HandLabel, HandObservation};
use tracing::debug;

use crate::mp_process::MpProcessLandmarker;
use crate::onnx::OrtHandLandmarker;
use crate::{HandLandmarker, InferError, RgbFrame};

const PALM_IDX: [usize; 5] = [WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP];

pub struct HybridLandmarker {
    ort: OrtHandLandmarker,
    mp: MpProcessLandmarker,
    frame_i: u64,
    /// MediaPipe every N frames when only the pointer hand is visible.
    mp_every: u64,
    mp_cache: Vec<HandObservation>,
    mp_cache_frame: u64,
    last_ran_mp: bool,
    cache_ttl: u64,
}

impl HybridLandmarker {
    pub fn new(ort: OrtHandLandmarker, mp: MpProcessLandmarker) -> Self {
        let mp_every = std::env::var("GESTURE_HYBRID_MP_EVERY")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2);
        let cache_ttl = std::env::var("GESTURE_HYBRID_LEFT_TTL")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);
        Self {
            ort,
            mp,
            frame_i: 0,
            mp_every: mp_every.max(1),
            mp_cache: Vec::new(),
            mp_cache_frame: 0,
            last_ran_mp: false,
            cache_ttl: cache_ttl.max(1),
        }
    }

    fn cache_fresh(&self) -> bool {
        !self.mp_cache.is_empty()
            && self.frame_i.saturating_sub(self.mp_cache_frame) <= self.cache_ttl
    }

    fn should_run_mp(&self, yolo: &[HandObservation]) -> bool {
        if yolo.is_empty() {
            return false;
        }
        if !self.cache_fresh() {
            return true;
        }
        // Left/OK side or two hands → MediaPipe every frame.
        if yolo.iter().any(|h| h.label == HandLabel::Right) || yolo.len() >= 2 {
            return true;
        }
        self.frame_i % self.mp_every == 0
    }

    /// YOLO palm → MediaPipe pointer hand (cursor). Fingertips stay MediaPipe.
    fn splice_pointer_palm(mp_hands: &mut [HandObservation], yolo: &[HandObservation]) {
        let Some(yolo_ptr) = yolo.iter().find(|h| h.label == HandLabel::Left) else {
            return;
        };
        let Some(mp_ptr) = mp_hands.iter_mut().find(|h| h.label == HandLabel::Left) else {
            return;
        };
        for &i in &PALM_IDX {
            if i < NUM_LANDMARKS {
                mp_ptr.landmarks_px[i] = yolo_ptr.landmarks_px[i];
                mp_ptr.landmarks_norm[i] = yolo_ptr.landmarks_norm[i];
            }
        }
    }
}

impl HandLandmarker for HybridLandmarker {
    fn detect(&mut self, frame: &RgbFrame<'_>) -> Result<Vec<HandObservation>, InferError> {
        self.frame_i = self.frame_i.saturating_add(1);

        // If MediaPipe recently saw a left/OK hand, skip YOLO this frame — avoids
        // ~200ms YOLO+MP stacks (logs showed ~5 FPS). MP alone owns all ops.
        let cache_has_ok = self.mp_cache.iter().any(|h| h.label == HandLabel::Right);
        if cache_has_ok && self.cache_fresh() {
            self.last_ran_mp = true;
            match self.mp.detect(frame) {
                Ok(hands) => {
                    self.mp_cache = hands;
                    self.mp_cache_frame = self.frame_i;
                }
                Err(e) => {
                    debug!(error = %e, "hybrid MediaPipe (OK path) failed");
                }
            }
            return Ok(if self.cache_fresh() {
                self.mp_cache.clone()
            } else {
                vec![]
            });
        }

        let yolo = self.ort.detect(frame)?;
        let run_mp = self.should_run_mp(&yolo);
        self.last_ran_mp = run_mp;

        if yolo.is_empty() && !self.cache_fresh() {
            self.mp_cache.clear();
            return Ok(vec![]);
        }

        if run_mp {
            match self.mp.detect(frame) {
                Ok(hands) => {
                    self.mp_cache = hands;
                    self.mp_cache_frame = self.frame_i;
                }
                Err(e) => {
                    debug!(error = %e, "hybrid MediaPipe detect failed; keeping cache");
                }
            }
        }

        if !self.cache_fresh() {
            // Do not fall back to YOLO-only landmarks (left-as-cursor / bad tips).
            return Ok(vec![]);
        }

        let mut out = self.mp_cache.clone();
        Self::splice_pointer_palm(&mut out, &yolo);

        // Drop OK hand from cache when YOLO only sees the pointer side for a bit.
        if yolo.iter().all(|h| h.label != HandLabel::Right)
            && yolo.len() < 2
            && self.frame_i.saturating_sub(self.mp_cache_frame) > self.mp_every
        {
            out.retain(|h| h.label != HandLabel::Right);
        }

        Ok(out)
    }

    fn debug_tag(&self) -> String {
        if self.last_ran_mp {
            format!("hybrid_mp=1/cache={}", self.mp_cache.len())
        } else {
            format!("hybrid_mp=0/cache={}", self.mp_cache.len())
        }
    }
}
