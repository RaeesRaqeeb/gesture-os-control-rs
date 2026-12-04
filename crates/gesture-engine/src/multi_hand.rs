use crate::features::LandmarksPx;
use crate::topology::NUM_LANDMARKS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandLabel {
    Left,
    Right,
}

impl HandLabel {
    pub fn as_str(self) -> &'static str {
        match self {
            HandLabel::Left => "left",
            HandLabel::Right => "right",
        }
    }
}

/// Invert MediaPipe handedness for a horizontally mirrored (selfie) frame.
pub fn selfie_hand_label(label: HandLabel) -> HandLabel {
    match label {
        HandLabel::Left => HandLabel::Right,
        HandLabel::Right => HandLabel::Left,
    }
}

#[derive(Debug, Clone)]
pub struct HandObservation {
    pub label: HandLabel,
    pub score: f64,
    pub landmarks_norm: [[f64; 3]; NUM_LANDMARKS],
    pub landmarks_px: LandmarksPx,
}

#[derive(Debug, Clone, Default)]
pub struct AssignedHands {
    pub left: Option<HandObservation>,
    pub right: Option<HandObservation>,
    pub rejected: Vec<HandObservation>,
}

fn centroid(obs: &HandObservation) -> (f64, f64) {
    let mut sx = 0.0;
    let mut sy = 0.0;
    for p in &obs.landmarks_px {
        sx += p[0];
        sy += p[1];
    }
    (sx / NUM_LANDMARKS as f64, sy / NUM_LANDMARKS as f64)
}

fn near(a: &HandObservation, b: &HandObservation, max_px: f64) -> bool {
    let (ax, ay) = centroid(a);
    let (bx, by) = centroid(b);
    let dx = ax - bx;
    let dy = ay - by;
    (dx * dx + dy * dy).sqrt() <= max_px
}

fn relabel(obs: &HandObservation, label: HandLabel) -> HandObservation {
    HandObservation {
        label,
        score: obs.score,
        landmarks_norm: obs.landmarks_norm,
        landmarks_px: obs.landmarks_px,
    }
}

#[derive(Debug, Clone)]
pub struct RoleAssigner {
    pub min_score: f64,
    pub edge_margin: f64,
    pub handedness_stability_frames: usize,
    prev_left: Option<HandObservation>,
    prev_right: Option<HandObservation>,
    flip_left: usize,
    flip_right: usize,
    miss_left: usize,
    miss_right: usize,
}

impl Default for RoleAssigner {
    fn default() -> Self {
        Self::new(0.5, 0.02, 3)
    }
}

impl RoleAssigner {
    pub fn new(min_score: f64, edge_margin: f64, handedness_stability_frames: usize) -> Self {
        Self {
            min_score,
            edge_margin,
            handedness_stability_frames: handedness_stability_frames.max(1),
            prev_left: None,
            prev_right: None,
            flip_left: 0,
            flip_right: 0,
            miss_left: 0,
            miss_right: 0,
        }
    }

    pub fn assign(&mut self, observations: &[HandObservation], frame_size: (i32, i32)) -> AssignedHands {
        let (width, height) = (frame_size.0 as f64, frame_size.1 as f64);
        let proximity = 0.18 * width.max(height);
        let mut left = None;
        let mut right = None;
        let mut rejected = Vec::new();

        let mut sorted: Vec<_> = observations.iter().cloned().collect();
        sorted.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        for obs in sorted {
            let xs: Vec<f64> = obs.landmarks_px.iter().map(|p| p[0]).collect();
            let ys: Vec<f64> = obs.landmarks_px.iter().map(|p| p[1]).collect();
            let xmin = xs.iter().cloned().fold(f64::INFINITY, f64::min);
            let xmax = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ymin = ys.iter().cloned().fold(f64::INFINITY, f64::min);
            let ymax = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let near_edge = xmin < self.edge_margin * width
                || xmax > width * (1.0 - self.edge_margin)
                || ymin < self.edge_margin * height
                || ymax > height * (1.0 - self.edge_margin);
            if obs.score < self.min_score || near_edge {
                rejected.push(obs);
                continue;
            }
            match obs.label {
                HandLabel::Left if left.is_none() => left = Some(obs),
                HandLabel::Right if right.is_none() => right = Some(obs),
                _ => rejected.push(obs),
            }
        }

        let (l, r) = self.hold_through_flicker(left, right, proximity);
        let (l, r) = self.hold_brief_gap(l, r, proximity);
        self.prev_left = l.clone();
        self.prev_right = r.clone();
        AssignedHands {
            left: l,
            right: r,
            rejected,
        }
    }

    fn hold_through_flicker(
        &mut self,
        mut left: Option<HandObservation>,
        mut right: Option<HandObservation>,
        proximity: f64,
    ) -> (Option<HandObservation>, Option<HandObservation>) {
        if self.prev_left.is_some()
            && left.is_none()
            && right.is_some()
            && near(right.as_ref().unwrap(), self.prev_left.as_ref().unwrap(), proximity)
        {
            self.flip_left += 1;
            if self.flip_left < self.handedness_stability_frames {
                left = Some(relabel(right.as_ref().unwrap(), HandLabel::Left));
                right = None;
            }
        } else if left.is_some() {
            self.flip_left = 0;
        }

        if self.prev_right.is_some()
            && right.is_none()
            && left.is_some()
            && near(left.as_ref().unwrap(), self.prev_right.as_ref().unwrap(), proximity)
        {
            self.flip_right += 1;
            if self.flip_right < self.handedness_stability_frames {
                right = Some(relabel(left.as_ref().unwrap(), HandLabel::Right));
                left = None;
            }
        } else if right.is_some() {
            self.flip_right = 0;
        }
        (left, right)
    }

    fn hold_brief_gap(
        &mut self,
        mut left: Option<HandObservation>,
        mut right: Option<HandObservation>,
        proximity: f64,
    ) -> (Option<HandObservation>, Option<HandObservation>) {
        let flipped_left = left.is_none()
            && right.is_some()
            && self.prev_left.is_some()
            && near(right.as_ref().unwrap(), self.prev_left.as_ref().unwrap(), proximity);
        let flipped_right = right.is_none()
            && left.is_some()
            && self.prev_right.is_some()
            && near(left.as_ref().unwrap(), self.prev_right.as_ref().unwrap(), proximity);

        if left.is_none() && self.prev_left.is_some() && !flipped_left {
            self.miss_left += 1;
            if self.miss_left < self.handedness_stability_frames {
                left = self.prev_left.clone();
            }
        } else {
            self.miss_left = 0;
        }
        if right.is_none() && self.prev_right.is_some() && !flipped_right {
            self.miss_right += 1;
            if self.miss_right < self.handedness_stability_frames {
                right = self.prev_right.clone();
            }
        } else {
            self.miss_right = 0;
        }
        (left, right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand(label: HandLabel, score: f64, cx: f64, cy: f64) -> HandObservation {
        let mut norm = [[0.0; 3]; NUM_LANDMARKS];
        let mut px = [[0.0; 2]; NUM_LANDMARKS];
        for i in 0..NUM_LANDMARKS {
            norm[i] = [cx, cy, 0.0];
            px[i] = [cx * 1280.0, cy * 720.0];
        }
        HandObservation {
            label,
            score,
            landmarks_norm: norm,
            landmarks_px: px,
        }
    }

    #[test]
    fn selfie_swaps_labels() {
        assert_eq!(selfie_hand_label(HandLabel::Left), HandLabel::Right);
        assert_eq!(selfie_hand_label(HandLabel::Right), HandLabel::Left);
    }

    #[test]
    fn assign_keeps_best_left_and_right() {
        let mut a = RoleAssigner::new(0.5, 0.02, 1);
        let assigned = a.assign(
            &[
                hand(HandLabel::Left, 0.97, 0.25, 0.45),
                hand(HandLabel::Right, 0.96, 0.75, 0.45),
            ],
            (1280, 720),
        );
        assert!(assigned.left.is_some());
        assert!(assigned.right.is_some());
    }

    #[test]
    fn assign_holds_through_handedness_flicker() {
        let mut a = RoleAssigner::new(0.5, 0.02, 3);
        let first = a.assign(&[hand(HandLabel::Left, 0.97, 0.25, 0.45)], (1280, 720));
        assert!(first.left.is_some() && first.right.is_none());
        let flicker = hand(HandLabel::Right, 0.97, 0.25, 0.45);
        let held = a.assign(&[flicker.clone()], (1280, 720));
        assert!(held.left.is_some() && held.right.is_none());
        let still = a.assign(&[flicker.clone()], (1280, 720));
        assert!(still.left.is_some() && still.right.is_none());
        let accepted = a.assign(&[flicker], (1280, 720));
        assert!(accepted.left.is_none() && accepted.right.is_some());
    }

    #[test]
    fn rejects_low_score() {
        let mut a = RoleAssigner::new(0.8, 0.02, 1);
        let assigned = a.assign(
            &[
                hand(HandLabel::Left, 0.97, 0.25, 0.45),
                hand(HandLabel::Right, 0.31, 0.75, 0.45),
            ],
            (1280, 720),
        );
        assert!(assigned.left.is_some());
        assert!(assigned.right.is_none());
        assert_eq!(assigned.rejected.len(), 1);
    }
}
