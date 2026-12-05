#[derive(Debug, Clone)]
pub struct GestureConfig {
    pub pinch_threshold: f64,
    pub pre_click_factor: f64,
    pub release_factor: f64,
    pub hold_time: f64,
    pub double_click_gap: f64,
    pub right_click_cooldown: f64,
    pub scroll_sensitivity: f64,
    pub scroll_deadzone: f64,
    pub roi_margin: f64,
    pub roi_placement: RoiPlacement,
    pub box_tolerance: f64,
    pub frame_edge_margin: f64,
    /// Amplify hand→screen mapping around the ROI centre (`1.0` = linear).
    /// `1.4` reaches screen edges with less arm travel.
    pub pointer_gain: f64,
    pub min_cutoff: f64,
    pub beta: f64,
    pub d_cutoff: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoiPlacement {
    Center,
    Bottom,
    Hand,
    Dual,
}

impl Default for GestureConfig {
    fn default() -> Self {
        Self {
            // Near tip-touch (normalized thumb–index / palm). YOLO contact ≈0.12–0.20.
            pinch_threshold: 0.14,
            pre_click_factor: 1.25,
            release_factor: 1.20,
            hold_time: 2.50,
            double_click_gap: 0.35,
            right_click_cooldown: 0.60,
            scroll_sensitivity: 18.0,
            scroll_deadzone: 0.12,
            // Smaller margin + higher gain ⇒ less hand travel for full-screen reach.
            roi_margin: 0.05,
            roi_placement: RoiPlacement::Center,
            box_tolerance: 0.06,
            frame_edge_margin: 0.01,
            pointer_gain: 2.0,
            min_cutoff: 0.8,
            beta: 0.020,
            d_cutoff: 1.0,
        }
    }
}
