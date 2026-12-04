use crate::topology::{
    LONG_FINGERS, MIDDLE_MCP, MIDDLE_TIP, NUM_LANDMARKS, PINKY_MCP, THUMB_TIP, WRIST, INDEX_TIP,
};

/// Pixel landmarks: 21 × (x, y).
pub type LandmarksPx = [[f64; 2]; NUM_LANDMARKS];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandFeatures {
    pub palm_scale: f64,
    pub pinch_index: f64,
    pub pinch_middle: f64,
    pub index_reach: f64,
    /// thumb, index, middle, ring, pinky
    pub fingers: [bool; 5],
}

pub fn dist(lm: &LandmarksPx, a: usize, b: usize) -> f64 {
    let dx = lm[a][0] - lm[b][0];
    let dy = lm[a][1] - lm[b][1];
    (dx * dx + dy * dy).sqrt()
}

pub fn palm_scale(lm: &LandmarksPx) -> f64 {
    dist(lm, WRIST, MIDDLE_MCP)
}

pub fn normalized_distance(lm: &LandmarksPx, a: usize, b: usize, scale: f64) -> f64 {
    dist(lm, a, b) / scale.max(1e-6)
}

#[derive(Debug, Clone)]
pub struct FingerStateDetector {
    finger_open: f64,
    finger_close: f64,
    thumb_open: f64,
    thumb_close: f64,
    state: [bool; 5],
}

impl Default for FingerStateDetector {
    fn default() -> Self {
        Self::new(1.18, 1.06, 1.05, 0.92)
    }
}

impl FingerStateDetector {
    pub fn new(finger_open: f64, finger_close: f64, thumb_open: f64, thumb_close: f64) -> Self {
        Self {
            finger_open,
            finger_close,
            thumb_open,
            thumb_close,
            state: [false; 5],
        }
    }

    pub fn reset(&mut self) {
        self.state = [false; 5];
    }

    fn hysteresis(prev: bool, value: f64, lo: f64, hi: f64) -> bool {
        if value > hi {
            true
        } else if value < lo {
            false
        } else {
            prev
        }
    }

    pub fn detect(&mut self, lm: &LandmarksPx, scale: f64) -> [bool; 5] {
        let thumb_ratio = dist(lm, THUMB_TIP, PINKY_MCP) / scale.max(1e-6);
        self.state[0] = Self::hysteresis(self.state[0], thumb_ratio, self.thumb_close, self.thumb_open);
        for (i, (tip, pip)) in LONG_FINGERS.iter().enumerate() {
            let ratio = dist(lm, WRIST, *tip) / dist(lm, WRIST, *pip).max(1e-6);
            self.state[i + 1] =
                Self::hysteresis(self.state[i + 1], ratio, self.finger_close, self.finger_open);
        }
        self.state
    }
}

pub fn extract_features(lm: &LandmarksPx, detector: &mut FingerStateDetector) -> HandFeatures {
    let s = palm_scale(lm);
    HandFeatures {
        palm_scale: s,
        pinch_index: normalized_distance(lm, THUMB_TIP, INDEX_TIP, s),
        pinch_middle: normalized_distance(lm, THUMB_TIP, MIDDLE_TIP, s),
        index_reach: normalized_distance(lm, WRIST, INDEX_TIP, s),
        fingers: detector.detect(lm, s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::{
        INDEX_PIP, MIDDLE_PIP, PINKY_PIP, PINKY_TIP, RING_PIP, RING_TIP,
    };

    fn open_hand() -> LandmarksPx {
        let mut lm = [[0.0; 2]; NUM_LANDMARKS];
        // wrist at origin, middle MCP at (0,100) → palm_scale=100
        lm[WRIST] = [200.0, 400.0];
        lm[MIDDLE_MCP] = [200.0, 300.0];
        // stretch tips far from wrist
        lm[INDEX_TIP] = [200.0, 100.0];
        lm[INDEX_PIP] = [200.0, 220.0];
        lm[MIDDLE_TIP] = [220.0, 100.0];
        lm[MIDDLE_PIP] = [220.0, 220.0];
        lm[13] = [240.0, 300.0]; // RING_MCP
        lm[RING_TIP] = [240.0, 100.0];
        lm[RING_PIP] = [240.0, 220.0];
        lm[PINKY_MCP] = [260.0, 300.0];
        lm[PINKY_TIP] = [260.0, 100.0];
        lm[PINKY_PIP] = [260.0, 220.0];
        lm[THUMB_TIP] = [100.0, 350.0]; // abducted from pinky MCP
        lm
    }

    #[test]
    fn palm_scale_wrist_to_middle_mcp() {
        let lm = open_hand();
        assert!((palm_scale(&lm) - 100.0).abs() < 1e-9);
    }

    #[test]
    fn open_hand_detects_fingers() {
        let lm = open_hand();
        let mut det = FingerStateDetector::default();
        let feat = extract_features(&lm, &mut det);
        assert!(feat.fingers.iter().all(|&f| f), "expected open hand: {:?}", feat.fingers);
    }
}
