use std::collections::HashMap;

use crate::actions::{Action, ActionType, FsmState, SystemAction, SystemActionType};
use crate::config::{GestureConfig, RoiPlacement};
use crate::features::{
    extract_features, normalized_distance, FingerStateDetector, HandFeatures, LandmarksPx,
};
use crate::filters::OneEuroFilter;
use crate::multi_hand::{AssignedHands, HandObservation};
use crate::topology::{INDEX_MCP, INDEX_TIP, PALM_POINTS, RING_TIP};

const DISCRETE_COOLDOWN_S: f64 = 0.60;
const CLOSE_X_HOLD_S: f64 = 0.35;
const CLOSE_X_COOLDOWN_S: f64 = 1.0;
const TAB_REBOUND_S: f64 = 0.45;
const FIST_MINIMIZE_HOLD_S: f64 = 1.0;

const POINTER_FREEZE_POSES: &[&str] = &[
    "right_click",
    "middle_click",
    "scroll",
    "scroll_up",
    "scroll_down",
];

/// Left-hand poses that own the interaction — freeze/cancel right pointer ops.
const LEFT_SUPPRESS_POINTER_POSES: &[&str] = &[
    "fist",
    "ok",
    "peace",
    "shaka",
    "app_switch",
    "workspace",
    "close_x",
    "volume_set",
];

fn pose_fsm(pose: &str) -> FsmState {
    match pose {
        "open" => FsmState::Tracking,
        "fist" => FsmState::Clutch,
        "pinch" => FsmState::Pinch,
        "drag_start" | "drag_hold" => FsmState::Dragging,
        "right_click" | "middle_click" => FsmState::RightClick,
        "scroll" | "scroll_up" | "scroll_down" => FsmState::Scrolling,
        "ok" | "peace" | "workspace" | "close_tab" | "volume_set" | "app_switch" => {
            FsmState::Idle
        }
        "shaka" => FsmState::Clutch,
        _ => FsmState::Idle,
    }
}

fn indicator(state: FsmState) -> &'static str {
    match state {
        FsmState::Tracking => "tracking",
        FsmState::PreClick | FsmState::Pinch | FsmState::Dragging | FsmState::RightClick => {
            "active"
        }
        FsmState::Scrolling => "active",
        FsmState::OutOfBox => "out",
        _ => "frozen",
    }
}

/// True when both index fingers clearly cross like an X.
pub fn indexes_form_x(left_lm: &LandmarksPx, right_lm: &LandmarksPx) -> bool {
    let l_dir = [
        left_lm[INDEX_TIP][0] - left_lm[INDEX_MCP][0],
        left_lm[INDEX_TIP][1] - left_lm[INDEX_MCP][1],
    ];
    let r_dir = [
        right_lm[INDEX_TIP][0] - right_lm[INDEX_MCP][0],
        right_lm[INDEX_TIP][1] - right_lm[INDEX_MCP][1],
    ];
    let ln = (l_dir[0] * l_dir[0] + l_dir[1] * l_dir[1]).sqrt();
    let rn = (r_dir[0] * r_dir[0] + r_dir[1] * r_dir[1]).sqrt();
    if ln < 40.0 || rn < 40.0 {
        return false;
    }
    let tip_dx = left_lm[INDEX_TIP][0] - right_lm[INDEX_TIP][0];
    let tip_dy = left_lm[INDEX_TIP][1] - right_lm[INDEX_TIP][1];
    let tip_dist = (tip_dx * tip_dx + tip_dy * tip_dy).sqrt();
    if tip_dist > 90.0 {
        return false;
    }
    let mcp_dx = left_lm[INDEX_MCP][0] - right_lm[INDEX_MCP][0];
    let mcp_dy = left_lm[INDEX_MCP][1] - right_lm[INDEX_MCP][1];
    let mcp_dist = (mcp_dx * mcp_dx + mcp_dy * mcp_dy).sqrt();
    if tip_dist >= mcp_dist * 0.85 {
        return false;
    }
    let cos = (l_dir[0] * r_dir[0] + l_dir[1] * r_dir[1]) / (ln * rn);
    cos < 0.05
}

#[derive(Debug, Clone)]
pub struct TwoHandFrameOutput {
    pub mouse_actions: Vec<Action>,
    pub system_actions: Vec<SystemAction>,
    pub pointer_owner: String,
    pub debug_state: HashMap<String, String>,
    pub cursor: (i32, i32),
    pub tip_px: Option<(i32, i32)>,
    pub in_box: bool,
    pub roi_px: (i32, i32, i32, i32),
    pub left_roi_px: (i32, i32, i32, i32),
    pub overlay_state: FsmState,
    pub indicator: String,
}

impl Default for TwoHandFrameOutput {
    fn default() -> Self {
        Self {
            mouse_actions: vec![],
            system_actions: vec![],
            pointer_owner: "none".into(),
            debug_state: HashMap::new(),
            cursor: (0, 0),
            tip_px: None,
            in_box: false,
            roi_px: (0, 0, 0, 0),
            left_roi_px: (0, 0, 0, 0),
            overlay_state: FsmState::NoHand,
            indicator: "frozen".into(),
        }
    }
}

#[derive(Debug)]
pub struct TwoHandGestureEngine {
    screen_w: i32,
    screen_h: i32,
    pub config: GestureConfig,
    fx: OneEuroFilter,
    fy: OneEuroFilter,
    right_detector: FingerStateDetector,
    left_detector: FingerStateDetector,
    dragging: bool,
    cursor: (i32, i32),
    right_pose: String,
    left_pose: String,
    last_discrete: HashMap<String, f64>,
    scroll_anchor: Option<f64>,
    scroll_palm: f64,
    had_pointer: bool,
    pinch_entry: bool,
    pinch_t0: f64,
    pending_click_t: Option<f64>,
    pending_click_pos: Option<(i32, i32)>,
    right_click_held: bool,
    middle_click_held: bool,
    tab_anchor_x: Option<f64>,
    tab_anchor_y: Option<f64>,
    tab_last_dir: Option<(f64, f64)>,
    tab_last_t: f64,
    app_switch_open: bool,
    fist_t0: Option<f64>,
    fist_fired: bool,
    close_x_t0: Option<f64>,
    forced_right_pose: Option<String>,
    forced_left_pose: Option<String>,
    /// YOLO@320 often puts the middle tip on the thumb/index pinch cluster, so
    /// `pinch_middle` looks smaller than `pinch_index` during a real left-click.
    yolo_pinch_quirk: bool,
    /// True when a strong left system pose should freeze right pointer/clicks.
    left_suppress_pointer: bool,
    /// Previous palm (px) for hand-relative cursor deltas (Dual trackpad).
    last_palm: Option<(f64, f64)>,
}

impl TwoHandGestureEngine {
    pub fn new(screen_size: (i32, i32), config: Option<GestureConfig>) -> Self {
        let config = config.unwrap_or_default();
        let (w, h) = screen_size;
        Self {
            screen_w: w,
            screen_h: h,
            fx: OneEuroFilter::new(config.min_cutoff, config.beta, config.d_cutoff),
            fy: OneEuroFilter::new(config.min_cutoff, config.beta, config.d_cutoff),
            right_detector: FingerStateDetector::default(),
            left_detector: FingerStateDetector::default(),
            dragging: false,
            cursor: (w / 2, h / 2),
            right_pose: "idle".into(),
            left_pose: "idle".into(),
            last_discrete: HashMap::new(),
            scroll_anchor: None,
            scroll_palm: 1.0,
            had_pointer: false,
            pinch_entry: false,
            pinch_t0: 0.0,
            pending_click_t: None,
            pending_click_pos: None,
            right_click_held: false,
            middle_click_held: false,
            tab_anchor_x: None,
            tab_anchor_y: None,
            tab_last_dir: None,
            tab_last_t: -1e9,
            app_switch_open: false,
            fist_t0: None,
            fist_fired: false,
            close_x_t0: None,
            forced_right_pose: None,
            forced_left_pose: None,
            yolo_pinch_quirk: false,
            left_suppress_pointer: false,
            last_palm: None,
            config,
        }
    }

    /// Enable YOLO landmark disambiguation for pinch vs right-click.
    pub fn set_yolo_pinch_quirk(&mut self, enabled: bool) {
        self.yolo_pinch_quirk = enabled;
    }

    pub fn update_config_dual(&mut self, roi_margin: f64, hold_time: f64) {
        self.config.roi_margin = roi_margin;
        self.config.roi_placement = RoiPlacement::Dual;
        self.config.hold_time = hold_time;
        self.fx.min_cutoff = self.config.min_cutoff;
        self.fx.beta = self.config.beta;
        self.fx.d_cutoff = self.config.d_cutoff;
        self.fy.min_cutoff = self.config.min_cutoff;
        self.fy.beta = self.config.beta;
        self.fy.d_cutoff = self.config.d_cutoff;
    }

    /// Loosen finger open/close hysteresis (YOLO landmarks are noisier than MediaPipe).
    pub fn set_finger_hysteresis(
        &mut self,
        finger_open: f64,
        finger_close: f64,
        thumb_open: f64,
        thumb_close: f64,
    ) {
        self.right_detector = FingerStateDetector::new(finger_open, finger_close, thumb_open, thumb_close);
        self.left_detector = FingerStateDetector::new(finger_open, finger_close, thumb_open, thumb_close);
    }

    /// Snapshot of last poses for live diagnostics.
    pub fn pose_debug(&self) -> (String, String) {
        (self.left_pose.clone(), self.right_pose.clone())
    }

    pub fn release(&mut self) -> Vec<Action> {
        let mut actions = Vec::new();
        if self.dragging {
            let (cx, cy) = self.clamp_i(self.cursor.0, self.cursor.1);
            actions.push(Action::mouse_up(cx, cy));
        }
        self.dragging = false;
        self.pinch_entry = false;
        self.pinch_t0 = 0.0;
        self.pending_click_t = None;
        self.pending_click_pos = None;
        self.right_click_held = false;
        self.middle_click_held = false;
        self.scroll_anchor = None;
        actions
    }

    fn clamp_i(&self, x: i32, y: i32) -> (i32, i32) {
        (
            x.clamp(0, self.screen_w - 1),
            y.clamp(0, self.screen_h - 1),
        )
    }

    fn palm_anchor(lm: &LandmarksPx) -> (f64, f64) {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for &i in &PALM_POINTS {
            sx += lm[i][0];
            sy += lm[i][1];
        }
        (sx / 5.0, sy / 5.0)
    }

    fn mapping_roi(&self, frame_w: i32, frame_h: i32) -> (i32, i32, i32, i32) {
        let m = self.config.roi_margin;
        (
            (frame_w as f64 * m) as i32,
            (frame_h as f64 * m) as i32,
            (frame_w as f64 * (1.0 - m)) as i32,
            (frame_h as f64 * (1.0 - m)) as i32,
        )
    }

    fn hand_sticky_roi(
        &self,
        frame_w: i32,
        frame_h: i32,
        origin: Option<(f64, f64)>,
    ) -> (i32, i32, i32, i32) {
        let Some((cx, cy)) = origin else {
            return (0, 0, 0, 0);
        };
        let m = self.config.roi_margin;
        let bw = ((frame_w as f64 * (1.0 - 2.0 * m)) as i32).max(1);
        let bh = ((frame_h as f64 * (1.0 - 2.0 * m)) as i32).max(1);
        let mut hx = (cx - bw as f64 / 2.0).round() as i32;
        let mut hy = (cy - bh as f64 / 2.0).round() as i32;
        hx = hx.clamp(0, frame_w - bw);
        hy = hy.clamp(0, frame_h - bh);
        (hx, hy, hx + bw, hy + bh)
    }

    fn map_to_screen(&self, x: f64, y: f64, frame_w: i32, frame_h: i32) -> (f64, f64) {
        let (x0, y0, x1, y1) = self.mapping_roi(frame_w, frame_h);
        // Allow nx/ny outside 0..1 when the hand is past the ROI — relative uinput
        // uses that overshoot to keep pushing past a soft edge wall.
        let mut nx = (x - x0 as f64) / (x1 - x0).max(1) as f64;
        let mut ny = (y - y0 as f64) / (y1 - y0).max(1) as f64;
        let g = self.config.pointer_gain.max(0.25);
        nx = 0.5 + (nx - 0.5) * g;
        ny = 0.5 + (ny - 0.5) * g;
        (
            nx * (self.screen_w - 1) as f64,
            ny * (self.screen_h - 1) as f64,
        )
    }

    /// Hand-relative trackpad: cursor moves with palm *deltas*, not absolute
    /// position in the camera frame (so the pad stays with the hand).
    fn apply_relative_pointer(&mut self, palm: (f64, f64), frame_w: i32, frame_h: i32) {
        let g = self.config.pointer_gain.max(0.25);
        let m = self.config.roi_margin.clamp(0.0, 0.40);
        // Smaller usable span ⇒ more cursor travel per cm of hand motion.
        let span_x = (frame_w as f64 * (1.0 - 2.0 * m)).max(32.0);
        let span_y = (frame_h as f64 * (1.0 - 2.0 * m)).max(32.0);
        if let Some((lx, ly)) = self.last_palm {
            let sx = (palm.0 - lx) / span_x * (self.screen_w - 1) as f64 * g;
            let sy = (palm.1 - ly) / span_y * (self.screen_h - 1) as f64 * g;
            let nx = self.cursor.0 as f64 + sx;
            let ny = self.cursor.1 as f64 + sy;
            self.cursor = (nx.round() as i32, ny.round() as i32);
        }
        self.last_palm = Some(palm);
    }

    fn hand_cut_off(&self, lm: &LandmarksPx, frame_w: i32, frame_h: i32) -> bool {
        let m = self.config.frame_edge_margin;
        let w = frame_w as f64;
        let h = frame_h as f64;
        for p in lm {
            if p[0] < m * w || p[0] > (1.0 - m) * w || p[1] < m * h || p[1] > (1.0 - m) * h {
                return true;
            }
        }
        false
    }

    fn edge_discrete(&mut self, name: &str, timestamp: f64, cooldown: f64) -> bool {
        let last = self.last_discrete.get(name).copied().unwrap_or(-1e9);
        if timestamp - last < cooldown {
            return false;
        }
        self.last_discrete.insert(name.into(), timestamp);
        true
    }

    fn stop_app_switcher(&mut self) -> Vec<SystemAction> {
        if !self.app_switch_open {
            return vec![];
        }
        self.app_switch_open = false;
        vec![SystemAction::new(SystemActionType::AppSwitchEnd)]
    }

    fn flush_pending_click(&mut self, timestamp: f64, force: bool) -> Vec<Action> {
        let (Some(t0), Some(pos)) = (self.pending_click_t, self.pending_click_pos) else {
            return vec![];
        };
        let gap = self.config.double_click_gap;
        if !force && (timestamp - t0) <= gap {
            return vec![];
        }
        self.pending_click_t = None;
        self.pending_click_pos = None;
        vec![Action::click(pos.0, pos.1)]
    }

    /// Drop pending pinch/click state without emitting a click (used when entering fist
    /// or when left-hand system poses take over).
    fn cancel_pending_clicks(&mut self) {
        self.pending_click_t = None;
        self.pending_click_pos = None;
        self.pinch_entry = false;
        self.pinch_t0 = 0.0;
    }

    /// Finish a short pinch as a left-click (release / hand-lost / left ROI).
    fn complete_pinch_tap(&mut self) -> Vec<Action> {
        if self.pinch_entry && !self.dragging {
            self.pinch_entry = false;
            self.pinch_t0 = 0.0;
            let (cx, cy) = self.clamp_i(self.cursor.0, self.cursor.1);
            return vec![Action::click(cx, cy)];
        }
        self.pinch_entry = false;
        self.pinch_t0 = 0.0;
        vec![]
    }

    fn classify_right(&self, feat: &HandFeatures, lm: &LandmarksPx) -> String {
        let [thumb, index, middle, ring, pinky] = feat.fingers;
        let _ = thumb;
        let thr = self.config.pinch_threshold;
        let rel = thr * self.config.release_factor;
        let pi = feat.pinch_index;
        let pm = feat.pinch_middle;
        let pr = normalized_distance(lm, 4, RING_TIP, feat.palm_scale);

        if self.yolo_pinch_quirk {
            return self.classify_right_yolo(feat, index, middle, ring, pinky, thr, rel, pi, pm, pr);
        }

        if self.right_pose == "pinch" && pi <= rel {
            return "pinch".into();
        }
        if self.right_pose == "right_click" && pm <= rel {
            return "right_click".into();
        }
        if self.right_pose == "middle_click" && pr <= rel {
            return "middle_click".into();
        }
        if matches!(
            self.right_pose.as_str(),
            "scroll" | "scroll_up" | "scroll_down"
        ) && index
            && middle
            && !ring
            && !pinky
        {
            return "scroll".into();
        }
        if !feat.fingers.iter().any(|&f| f) {
            return "fist".into();
        }
        let pinches = [("pinch", pi), ("right_click", pm), ("middle_click", pr)];
        let (name, dist) = pinches
            .iter()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        if *dist < thr {
            return (*name).into();
        }
        if index && middle && !ring && !pinky {
            return "scroll".into();
        }
        if feat.fingers.iter().all(|&f| f)
            && pi > thr * self.config.pre_click_factor
            && pm > thr * self.config.pre_click_factor
        {
            return "open".into();
        }
        if index && !middle && !ring && !pinky && pi > thr * self.config.pre_click_factor {
            return "open".into();
        }
        "idle".into()
    }

    /// YOLO@320: middle tip often collapses onto the thumb/index pinch, so
    /// `pinch_middle < pinch_index` even for a real thumb+index left-click.
    /// Treat curled-index + close middle tip as left-click; require index *open*
    /// for a true right-click.
    fn classify_right_yolo(
        &self,
        feat: &HandFeatures,
        index: bool,
        middle: bool,
        ring: bool,
        pinky: bool,
        thr: f64,
        rel: f64,
        pi: f64,
        pm: f64,
        pr: f64,
    ) -> String {
        // Left-click only when thumb≈index are touching (near-zero tip distance).
        // Middle-collapse quirk still helps YOLO, but both tips must be close.
        let index_pinch = pi < thr
            || (pm < thr && !index && pi < thr * 1.10 && pi <= pm + 0.12);
        // True middle-pinch right-click: index stays extended, middle tip touching.
        let right_click =
            pm < thr && index && !middle && !ring && !pinky && pi > pm + 0.14;
        let middle_click = pr < thr && index && !ring && pi > thr && pm > thr * 0.85;

        // Release a little above enter so a firm pinch doesn't chatter.
        let yolo_rel = thr * (self.config.release_factor * 0.92).max(1.05);
        if self.right_pose == "pinch"
            && (pi <= yolo_rel || (pm <= yolo_rel && !index && pi < thr * 1.35))
        {
            return "pinch".into();
        }
        // Prefer right-click when middle is clearly closer than index.
        if self.right_pose == "right_click"
            && pm <= yolo_rel
            && index
            && !ring
            && !pinky
            && pm + 0.10 < pi
        {
            return "right_click".into();
        }
        if self.right_pose == "middle_click" && middle_click && pr <= rel {
            return "middle_click".into();
        }
        if matches!(
            self.right_pose.as_str(),
            "scroll" | "scroll_up" | "scroll_down"
        ) && index
            && middle
            && !ring
            && !pinky
        {
            return "scroll".into();
        }
        if !feat.fingers.iter().any(|&f| f) {
            return "fist".into();
        }
        if index_pinch {
            return "pinch".into();
        }
        if right_click {
            return "right_click".into();
        }
        if middle_click {
            return "middle_click".into();
        }
        if index && middle && !ring && !pinky {
            return "scroll".into();
        }
        if feat.fingers.iter().all(|&f| f)
            && pi > thr * self.config.pre_click_factor
            && pm > thr * self.config.pre_click_factor
        {
            return "open".into();
        }
        if index && !middle && !ring && !pinky && pi > thr * self.config.pre_click_factor {
            return "open".into();
        }
        "idle".into()
    }

    fn classify_left(&self, feat: &HandFeatures, _lm: &LandmarksPx) -> String {
        let [thumb, index, middle, ring, pinky] = feat.fingers;
        let thr = self.config.pinch_threshold;
        let pi = feat.pinch_index;

        // Hold OK only while thumb≈index stay near-touching. Loose 0.78 hold
        // kept OK alive through half-open tips and stole app_switch.
        let ok_hold = (thr * self.config.release_factor.max(1.25)).min(0.42);
        if self.left_pose == "ok" && pi <= ok_hold && middle && ring && pinky {
            return "ok".into();
        }
        // Index-point hold: keep workspace while index stays up (no middle/ring/pinky).
        // Do NOT require thumb≈middle — that blocked normal pointing.
        if self.left_pose == "workspace" && index && !middle && !ring && !pinky {
            return "workspace".into();
        }
        if self.left_pose == "peace" && index && middle && !ring && !pinky {
            return "peace".into();
        }
        if self.left_pose == "shaka" && thumb && pinky && !index && !middle && !ring {
            return "shaka".into();
        }
        // Open-palm app switcher (no volume) — hold while all fingers stay up.
        if self.left_pose == "app_switch"
            && feat.fingers.iter().all(|&f| f)
            && pi > 0.78
        {
            return "app_switch".into();
        }
        if self.left_pose == "fist" && !feat.fingers.iter().any(|&f| f) {
            return "fist".into();
        }
        if !feat.fingers.iter().any(|&f| f) {
            return "fist".into();
        }
        if thumb && pinky && !index && !middle && !ring {
            return "shaka".into();
        }
        // OK = middle/ring/pinky up + thumb≈index near tip-touch.
        // Do NOT use the old YOLO escape (`!index || !thumb`) — ghost/partial
        // hands (raising the right hand) often collapse landmarks and falsely OK.
        if middle && ring && pinky {
            let ok_enter = if self.yolo_pinch_quirk {
                thr // tip-touch only (default ~0.14)
            } else {
                thr * 1.10
            };
            if pi <= ok_enter {
                return "ok".into();
            }
        }
        // Tab/workspace swipe pose = left index ONLY (pointing).
        if index && !middle && !ring && !pinky {
            return "workspace".into();
        }
        if index && middle && !ring && !pinky && pi > thr {
            return "peace".into();
        }
        // Fully open palm → app switcher (volume stays off).
        if feat.fingers.iter().all(|&f| f) && pi > 0.78 {
            return "app_switch".into();
        }
        "idle".into()
    }

    fn left_system_actions(
        &mut self,
        assigned: &AssignedHands,
        timestamp: f64,
        volume_unlocked: bool,
    ) -> (Vec<SystemAction>, HashMap<String, String>, Option<HandFeatures>) {
        let Some(left) = &assigned.left else {
            let ended = self.stop_app_switcher();
            self.left_pose = "idle".into();
            self.left_suppress_pointer = false;
            self.fist_t0 = None;
            self.fist_fired = false;
            self.close_x_t0 = None;
            return (ended, HashMap::new(), None);
        };

        if assigned.right.is_some() && self.forced_left_pose.is_none() {
            let left_feat = extract_features(&left.landmarks_px, &mut self.left_detector);
            let right = assigned.right.as_ref().unwrap();
            let right_feat = extract_features(&right.landmarks_px, &mut self.right_detector);
            if left_feat.fingers[1]
                && right_feat.fingers[1]
                && indexes_form_x(&left.landmarks_px, &right.landmarks_px)
            {
                let mut ended = self.stop_app_switcher();
                self.left_pose = "close_x".into();
                self.left_suppress_pointer = true;
                let mut debug = HashMap::new();
                debug.insert("left_pose".into(), "close_x".into());
                if self.close_x_t0.is_none() {
                    self.close_x_t0 = Some(timestamp);
                }
                let held = timestamp - self.close_x_t0.unwrap();
                if held >= CLOSE_X_HOLD_S
                    && self.edge_discrete("close_x", timestamp, CLOSE_X_COOLDOWN_S)
                {
                    ended.push(SystemAction::new(SystemActionType::CloseTab));
                    return (ended, debug, Some(left_feat));
                }
                return (ended, debug, Some(left_feat));
            }
            self.close_x_t0 = None;
        } else {
            self.close_x_t0 = None;
        }

        let feat = extract_features(&left.landmarks_px, &mut self.left_detector);
        let pose = self
            .forced_left_pose
            .clone()
            .unwrap_or_else(|| self.classify_left(&feat, &left.landmarks_px));
        let mut debug = HashMap::new();
        debug.insert("left_pose".into(), pose.clone());
        debug.insert("left_pinch_index".into(), format!("{:.3}", feat.pinch_index));
        debug.insert("left_score".into(), format!("{:.2}", left.score));
        debug.insert(
            "left_fingers".into(),
            format!("{:?}", feat.fingers),
        );
        let prev = self.left_pose.clone();
        self.left_pose = pose.clone();
        let forced = self.forced_left_pose.is_some();
        // Ghost second hands (e.g. raising only the right) often score ~0.25–0.35.
        // Gate discrete left system actions on a higher score than role assignment.
        let left_action_min = std::env::var("GESTURE_LEFT_ACTION_MIN_SCORE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.55_f64);
        let left_strong_enough = forced || left.score >= left_action_min;
        // Also ignore a weak left when a much stronger right is present.
        let dominated = assigned
            .right
            .as_ref()
            .map(|r| r.score >= 0.85 && left.score < r.score * 0.55)
            .unwrap_or(false);
        let allow_left_system = left_strong_enough && !dominated;
        self.left_suppress_pointer =
            allow_left_system && LEFT_SUPPRESS_POINTER_POSES.contains(&pose.as_str());
        debug.insert(
            "left_system".into(),
            if allow_left_system {
                "allow".into()
            } else {
                "block".into()
            },
        );

        let mut ended = if pose != "app_switch" && pose != "volume_set" {
            self.stop_app_switcher()
        } else {
            vec![]
        };
        if pose != "fist" {
            self.fist_t0 = None;
            self.fist_fired = false;
        }

        match pose.as_str() {
            "ok" => {
                // OK = launcher toggle only. Workspace / app-switch are separate poses
                // (index-point `workspace`, open-palm `app_switch`).
                let mut actions = Vec::new();
                if allow_left_system
                    && (forced
                        || (prev != "ok"
                            && self.edge_discrete("ok", timestamp, DISCRETE_COOLDOWN_S)))
                {
                    actions.push(SystemAction::new(SystemActionType::ToggleLauncher));
                }
                self.tab_anchor_x = None;
                self.tab_anchor_y = None;
                ended.extend(actions);
                (ended, debug, Some(feat))
            }
            "peace" => {
                if allow_left_system
                    && (forced
                        || (prev != "peace"
                            && self.edge_discrete("peace", timestamp, DISCRETE_COOLDOWN_S)))
                {
                    ended.push(SystemAction::new(SystemActionType::ToggleVolumeUnlock));
                }
                (ended, debug, Some(feat))
            }
            "shaka" => {
                if allow_left_system
                    && (forced
                        || (prev != "shaka"
                            && self.edge_discrete("shaka", timestamp, DISCRETE_COOLDOWN_S)))
                {
                    ended.push(SystemAction::new(SystemActionType::LockAllControls));
                }
                (ended, debug, Some(feat))
            }
            "fist" => {
                let mut actions = Vec::new();
                if !allow_left_system {
                    self.fist_t0 = None;
                    self.fist_fired = false;
                } else if prev != "fist" || self.fist_t0.is_none() {
                    self.fist_t0 = Some(timestamp);
                    self.fist_fired = false;
                } else if !self.fist_fired
                    && (timestamp - self.fist_t0.unwrap()) >= FIST_MINIMIZE_HOLD_S
                {
                    actions.push(SystemAction::new(SystemActionType::MinimizeWindow));
                    self.fist_fired = true;
                }
                ended.extend(actions);
                (ended, debug, Some(feat))
            }
            "workspace" => {
                if !allow_left_system {
                    self.tab_anchor_x = None;
                    self.tab_anchor_y = None;
                    return (ended, debug, Some(feat));
                }
                let index_x = left.landmarks_px[INDEX_TIP][0];
                let index_y = left.landmarks_px[INDEX_TIP][1];
                let mut actions = Vec::new();
                if prev != "workspace" {
                    self.tab_anchor_x = Some(index_x);
                    self.tab_anchor_y = Some(index_y);
                    self.tab_last_dir = None;
                } else if let (Some(ax), Some(ay)) = (self.tab_anchor_x, self.tab_anchor_y) {
                    let dx = index_x - ax;
                    let dy = index_y - ay;
                    let step = (0.35 * feat.palm_scale).max(28.0);
                    if dx.abs().max(dy.abs()) >= step {
                        let (kind, primary) = if dx.abs() >= dy.abs() {
                            (
                                if dx > 0.0 {
                                    SystemActionType::TabPrev
                                } else {
                                    SystemActionType::WorkspaceSwitch
                                },
                                (if dx > 0.0 { 1.0 } else { -1.0 }, 0.0),
                            )
                        } else {
                            (
                                if dy < 0.0 {
                                    SystemActionType::TabPrev
                                } else {
                                    SystemActionType::WorkspaceSwitch
                                },
                                (0.0, if dy < 0.0 { -1.0 } else { 1.0 }),
                            )
                        };
                        let mut rebound = false;
                        if let Some((lx, ly)) = self.tab_last_dir {
                            if (timestamp - self.tab_last_t) < TAB_REBOUND_S
                                && ((lx != 0.0 && primary.0 == -lx)
                                    || (ly != 0.0 && primary.1 == -ly))
                            {
                                rebound = true;
                            }
                        }
                        if rebound {
                            self.tab_anchor_x = Some(index_x);
                            self.tab_anchor_y = Some(index_y);
                        } else if self.edge_discrete("tab_step", timestamp, 0.18) {
                            actions.push(SystemAction::new(kind));
                            self.tab_anchor_x = Some(index_x);
                            self.tab_anchor_y = Some(index_y);
                            self.tab_last_dir = Some(primary);
                            self.tab_last_t = timestamp;
                        }
                    }
                }
                ended.extend(actions);
                (ended, debug, Some(feat))
            }
            "app_switch" | "volume_set" => {
                // Open palm: app switcher only (SetVolume stays disabled).
                let _ = volume_unlocked;
                if !allow_left_system {
                    let _ = self.stop_app_switcher();
                    return (ended, debug, Some(feat));
                }
                let (palm_x, _) = Self::palm_anchor(&left.landmarks_px);
                let mut actions = Vec::new();
                if forced {
                    // debug hook — no volume
                    return (ended, debug, Some(feat));
                }
                if prev != "app_switch" && prev != "volume_set" {
                    self.tab_anchor_x = Some(palm_x);
                } else if let Some(ax) = self.tab_anchor_x {
                    let dx = palm_x - ax;
                    let step = (0.45 * feat.palm_scale).max(40.0);
                    if dx.abs() >= step && self.edge_discrete("app_step", timestamp, 0.22) {
                        let kind = if dx > 0.0 {
                            SystemActionType::AppSwitch
                        } else {
                            SystemActionType::AppSwitchPrev
                        };
                        actions.push(SystemAction::new(kind));
                        self.app_switch_open = true;
                        self.tab_anchor_x = Some(palm_x);
                    }
                }
                ended.extend(actions);
                (ended, debug, Some(feat))
            }
            _ => {
                self.tab_anchor_x = None;
                self.tab_anchor_y = None;
                (ended, debug, Some(feat))
            }
        }
    }

    fn map_pointer(
        &mut self,
        hand: &HandObservation,
        timestamp: f64,
        frame_w: i32,
        frame_h: i32,
        freeze: bool,
    ) -> ((i32, i32), (i32, i32), bool) {
        let lm = &hand.landmarks_px;
        let palm = Self::palm_anchor(lm);
        let cut_off = self.hand_cut_off(lm, frame_w, frame_h);
        let in_box = match self.config.roi_placement {
            RoiPlacement::Hand | RoiPlacement::Dual => !cut_off,
            _ => {
                let (x0, y0, x1, y1) = self.mapping_roi(frame_w, frame_h);
                let tx = self.config.box_tolerance * frame_w as f64;
                let ty = self.config.box_tolerance * frame_h as f64;
                (x0 as f64 - tx) <= palm.0
                    && palm.0 <= (x1 as f64 + tx)
                    && (y0 as f64 - ty) <= palm.1
                    && palm.1 <= (y1 as f64 + ty)
                    && !cut_off
            }
        };
        if in_box {
            if freeze {
                // Keep palm sample so unfreeze does not jump from a stale anchor.
                self.last_palm = Some(palm);
            } else if matches!(
                self.config.roi_placement,
                RoiPlacement::Dual | RoiPlacement::Hand
            ) {
                self.apply_relative_pointer(palm, frame_w, frame_h);
                let fx = self.fx.filter(self.cursor.0 as f64, timestamp);
                let fy = self.fy.filter(self.cursor.1 as f64, timestamp);
                self.cursor = (fx.round() as i32, fy.round() as i32);
            } else {
                let (mx, my) = self.map_to_screen(palm.0, palm.1, frame_w, frame_h);
                let fx = self.fx.filter(mx, timestamp);
                let fy = self.fy.filter(my, timestamp);
                // Keep unclamped logical coords so relative uinput can overshoot the
                // screen edge (fixes the "invisible wall" when deltas desync).
                self.cursor = (fx.round() as i32, fy.round() as i32);
            }
        } else {
            self.last_palm = None;
        }
        (
            self.cursor,
            (palm.0.round() as i32, palm.1.round() as i32),
            in_box,
        )
    }

    fn scroll_amount(&mut self, lm: &LandmarksPx, feat: &HandFeatures) -> f64 {
        let palm_y = PALM_POINTS.iter().map(|&i| lm[i][1]).sum::<f64>() / 5.0;
        if self.scroll_anchor.is_none() {
            self.scroll_anchor = Some(palm_y);
            self.scroll_palm = feat.palm_scale.max(1e-6);
            return 0.0;
        }
        let disp = (self.scroll_anchor.unwrap() - palm_y) / self.scroll_palm;
        let dead = (0.06_f64).max(self.config.scroll_deadzone * 0.5);
        let excess = disp.abs() - dead;
        if excess <= 0.0 {
            return 0.0;
        }
        let ticks: f64 = if excess < 0.35 { 1.0 } else { 2.0 };
        ticks.copysign(disp)
    }

    fn pointer_mouse(
        &mut self,
        hand: &HandObservation,
        timestamp: f64,
        left_actions: Vec<SystemAction>,
        left_debug: HashMap<String, String>,
        frame_size: (i32, i32),
    ) -> TwoHandFrameOutput {
        let (frame_w, frame_h) = frame_size;
        let feat = extract_features(&hand.landmarks_px, &mut self.right_detector);
        let mut pose = self
            .forced_right_pose
            .clone()
            .unwrap_or_else(|| self.classify_right(&feat, &hand.landmarks_px));
        self.right_pose = pose.clone();
        let freeze = POINTER_FREEZE_POSES.contains(&pose.as_str())
            || (pose == "pinch" && !self.dragging);
        let (cursor, tip_px, in_box) =
            self.map_pointer(hand, timestamp, frame_w, frame_h, freeze);
        let roi = self.hand_sticky_roi(frame_w, frame_h, Some((tip_px.0 as f64, tip_px.1 as f64)));

        let mut mouse = Vec::new();
        if !in_box {
            // YOLO often drops the hand mid-pinch; still count it as a tap.
            mouse.extend(self.complete_pinch_tap());
            mouse.extend(self.flush_pending_click(timestamp, true));
            mouse.extend(self.release());
            self.right_click_held = false;
            self.middle_click_held = false;
            self.scroll_anchor = None;
            let mut debug = left_debug;
            debug.insert("right_pose".into(), pose);
            debug.insert("pinch_index".into(), format!("{:.3}", feat.pinch_index));
            debug.insert("pinch_middle".into(), format!("{:.3}", feat.pinch_middle));
            debug.insert(
                "fingers".into(),
                format!("{:?}", feat.fingers),
            );
            return TwoHandFrameOutput {
                mouse_actions: mouse,
                system_actions: left_actions,
                pointer_owner: "right".into(),
                debug_state: debug,
                cursor,
                tip_px: Some(tip_px),
                in_box: false,
                roi_px: roi,
                left_roi_px: (0, 0, 0, 0),
                overlay_state: FsmState::OutOfBox,
                indicator: "out".into(),
            };
        }

        if pose == "fist" {
            // Entering fist must NOT convert a pending pinch into a click/right-click.
            self.cancel_pending_clicks();
            mouse.extend(self.release());
        } else if pose == "pinch" {
            if !self.pinch_entry {
                self.pinch_entry = true;
                self.pinch_t0 = timestamp;
            }
            let held = timestamp - self.pinch_t0;
            if held >= self.config.hold_time {
                mouse.extend(self.flush_pending_click(timestamp, true));
                if !self.dragging {
                    self.dragging = true;
                    mouse.push(Action::mouse_down(cursor.0, cursor.1));
                }
                mouse.push(Action::move_to(cursor.0, cursor.1));
            }
        } else if pose == "right_click" {
            // Switching into right-click cancels an in-progress pinch tap.
            self.pinch_entry = false;
            self.pinch_t0 = 0.0;
            mouse.extend(self.flush_pending_click(timestamp, true));
            if !self.right_click_held
                && self.edge_discrete("right_click", timestamp, DISCRETE_COOLDOWN_S)
            {
                mouse.push(Action::right_click(cursor.0, cursor.1));
            }
            self.right_click_held = true;
        } else if pose == "middle_click" {
            mouse.extend(self.flush_pending_click(timestamp, true));
            if !self.middle_click_held
                && self.edge_discrete("middle_click", timestamp, DISCRETE_COOLDOWN_S)
            {
                mouse.push(Action::middle_click(cursor.0, cursor.1));
            }
            self.middle_click_held = true;
        } else if matches!(pose.as_str(), "scroll" | "scroll_up" | "scroll_down") {
            mouse.extend(self.flush_pending_click(timestamp, true));
            let amount = if pose == "scroll_up" {
                1.0
            } else if pose == "scroll_down" {
                -1.0
            } else {
                self.scroll_amount(&hand.landmarks_px, &feat)
            };
            if amount > 0.0 {
                pose = "scroll_up".into();
                self.right_pose = pose.clone();
                mouse.push(Action::scroll(amount));
            } else if amount < 0.0 {
                pose = "scroll_down".into();
                self.right_pose = pose.clone();
                mouse.push(Action::scroll(amount));
            }
        } else {
            if self.pinch_entry && !self.dragging {
                let gap = self.config.double_click_gap;
                if let (Some(t0), Some(pos)) = (self.pending_click_t, self.pending_click_pos) {
                    if timestamp - t0 <= gap {
                        mouse.push(Action::double_click(pos.0, pos.1));
                        self.pending_click_t = None;
                        self.pending_click_pos = None;
                    } else {
                        self.pending_click_t = Some(timestamp);
                        self.pending_click_pos = Some(cursor);
                    }
                } else {
                    self.pending_click_t = Some(timestamp);
                    self.pending_click_pos = Some(cursor);
                }
            } else if self.dragging {
                mouse.push(Action::mouse_up(cursor.0, cursor.1));
            }
            self.dragging = false;
            self.pinch_entry = false;
            self.pinch_t0 = 0.0;
            if pose != "fist" {
                mouse.push(Action::move_to(cursor.0, cursor.1));
            }
            self.scroll_anchor = None;
            mouse.extend(self.flush_pending_click(timestamp, false));
        }

        if pose != "right_click" {
            self.right_click_held = false;
        }
        if pose != "middle_click" {
            self.middle_click_held = false;
        }
        if !matches!(pose.as_str(), "scroll" | "scroll_up" | "scroll_down") {
            self.scroll_anchor = None;
        }

        let overlay = pose_fsm(&pose);
        let mut debug = left_debug;
        debug.insert("right_pose".into(), pose);
        debug.insert("pinch_index".into(), format!("{:.3}", feat.pinch_index));
        debug.insert("pinch_middle".into(), format!("{:.3}", feat.pinch_middle));
        debug.insert("fingers".into(), format!("{:?}", feat.fingers));
        TwoHandFrameOutput {
            mouse_actions: mouse,
            system_actions: left_actions,
            pointer_owner: "right".into(),
            debug_state: debug,
            cursor,
            tip_px: Some(tip_px),
            in_box: true,
            roi_px: roi,
            left_roi_px: (0, 0, 0, 0),
            overlay_state: overlay,
            indicator: indicator(overlay).into(),
        }
    }

    pub fn process(
        &mut self,
        assigned: &AssignedHands,
        timestamp: f64,
        frame_size: (i32, i32),
        volume_unlocked: bool,
    ) -> TwoHandFrameOutput {
        let (left_actions, left_debug, _left_feat) =
            self.left_system_actions(assigned, timestamp, volume_unlocked);
        let (frame_w, frame_h) = frame_size;
        let left_origin = assigned
            .left
            .as_ref()
            .map(|h| Self::palm_anchor(&h.landmarks_px));
        let right_origin = assigned
            .right
            .as_ref()
            .map(|h| Self::palm_anchor(&h.landmarks_px));
        let (left_roi, roi) = if self.config.roi_placement == RoiPlacement::Dual {
            (
                self.hand_sticky_roi(frame_w, frame_h, left_origin),
                self.hand_sticky_roi(frame_w, frame_h, right_origin),
            )
        } else {
            ((0, 0, 0, 0), self.mapping_roi(frame_w, frame_h))
        };

        // While left fist / OK / app-switch / etc. is active, do not move or click
        // with a (often ghost) right hand — that stole minimize and fired right-clicks.
        let left_owns = self.left_suppress_pointer;
        let Some(right) = &assigned.right else {
            // Detection drop mid-pinch was discarding clicks (common with YOLO@320).
            let lost = if left_owns {
                self.cancel_pending_clicks();
                self.release()
            } else {
                let mut m = self.complete_pinch_tap();
                m.extend(self.flush_pending_click(timestamp, true));
                m.extend(self.release());
                m
            };
            self.right_click_held = false;
            self.middle_click_held = false;
            self.had_pointer = false;
            self.last_palm = None;
            self.right_pose = "idle".into();
            let overlay = if assigned.left.is_some() {
                pose_fsm(&self.left_pose)
            } else {
                FsmState::NoHand
            };
            return TwoHandFrameOutput {
                mouse_actions: lost,
                system_actions: left_actions,
                pointer_owner: "none".into(),
                debug_state: left_debug,
                cursor: self.cursor,
                tip_px: None,
                in_box: false,
                roi_px: roi,
                left_roi_px: left_roi,
                overlay_state: overlay,
                indicator: indicator(overlay).into(),
            };
        };

        if left_owns {
            self.cancel_pending_clicks();
            let mouse = self.release();
            self.right_click_held = false;
            self.middle_click_held = false;
            self.scroll_anchor = None;
            self.last_palm = None;
            self.right_pose = "idle".into();
            self.had_pointer = false;
            let mut debug = left_debug;
            debug.insert("right_pose".into(), "suppressed".into());
            debug.insert("pointer".into(), "left_owns".into());
            return TwoHandFrameOutput {
                mouse_actions: mouse,
                system_actions: left_actions,
                pointer_owner: "none".into(),
                debug_state: debug,
                cursor: self.cursor,
                tip_px: None,
                in_box: false,
                roi_px: roi,
                left_roi_px: left_roi,
                overlay_state: pose_fsm(&self.left_pose),
                indicator: indicator(pose_fsm(&self.left_pose)).into(),
            };
        }

        let mut out = self.pointer_mouse(right, timestamp, left_actions, left_debug, frame_size);
        self.had_pointer = true;
        if self.config.roi_placement == RoiPlacement::Dual {
            out.roi_px = roi;
            out.left_roi_px = left_roi;
        }
        // silence unused ActionType import warning path for docs
        let _ = ActionType::Move;
        out
    }

    /// Test hook: force left pose classification.
    pub fn debug_force_left_pose(&mut self, pose: Option<&str>) {
        self.forced_left_pose = pose.map(|s| s.to_string());
    }

    /// Test hook: run right-hand pose classifier on synthetic features.
    pub fn debug_classify_right(&self, feat: &HandFeatures, lm: &LandmarksPx) -> String {
        self.classify_right(feat, lm)
    }

    /// Test hook: run left-hand pose classifier on synthetic features.
    pub fn debug_classify_left(&self, feat: &HandFeatures, lm: &LandmarksPx) -> String {
        self.classify_left(feat, lm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multi_hand::HandLabel;
    use crate::topology::NUM_LANDMARKS;

    fn synth_hand(label: HandLabel, open: bool) -> HandObservation {
        let mut norm = [[0.0; 3]; NUM_LANDMARKS];
        let mut px = [[0.0; 2]; NUM_LANDMARKS];
        let cx = if label == HandLabel::Left { 400.0 } else { 900.0 };
        let cy = 360.0;
        for i in 0..NUM_LANDMARKS {
            px[i] = [cx, cy];
            norm[i] = [cx / 1280.0, cy / 720.0, 0.0];
        }
        px[0] = [cx, cy + 80.0]; // wrist
        px[9] = [cx, cy]; // middle MCP
        if open {
            px[4] = [cx - 80.0, cy + 40.0];
            px[8] = [cx, cy - 120.0];
            px[6] = [cx, cy - 40.0];
            px[12] = [cx + 20.0, cy - 120.0];
            px[10] = [cx + 20.0, cy - 40.0];
            px[16] = [cx + 40.0, cy - 120.0];
            px[14] = [cx + 40.0, cy - 40.0];
            px[20] = [cx + 60.0, cy - 120.0];
            px[18] = [cx + 60.0, cy - 40.0];
            px[17] = [cx + 60.0, cy];
        } else {
            // fist: tips near MCPs
            for tip in [4, 8, 12, 16, 20] {
                px[tip] = [cx, cy + 20.0];
            }
            for pip in [6, 10, 14, 18] {
                px[pip] = [cx, cy + 10.0];
            }
            px[17] = [cx + 30.0, cy];
        }
        HandObservation {
            label,
            score: 0.95,
            landmarks_norm: norm,
            landmarks_px: px,
        }
    }

    #[test]
    fn open_right_hand_emits_move() {
        let mut eng = TwoHandGestureEngine::new((1920, 1080), None);
        eng.update_config_dual(0.05, 2.5);
        eng.config.pointer_gain = 2.0;
        let mut hand = synth_hand(HandLabel::Right, true);
        let assigned0 = AssignedHands {
            left: None,
            right: Some(hand.clone()),
            rejected: vec![],
        };
        // First frame only anchors the hand-relative pad (no delta yet).
        let _ = eng.process(&assigned0, 1.0, (1280, 720), false);
        // Nudge the palm — Dual maps palm deltas onto the cursor.
        for i in 0..21 {
            hand.landmarks_px[i][0] += 40.0;
        }
        let assigned1 = AssignedHands {
            left: None,
            right: Some(hand),
            rejected: vec![],
        };
        let out = eng.process(&assigned1, 1.05, (1280, 720), false);
        assert_eq!(out.pointer_owner, "right");
        assert!(
            out.mouse_actions
                .iter()
                .any(|a| a.type_ == ActionType::Move),
            "expected MOVE from hand-relative delta, got {:?}",
            out.mouse_actions
        );
    }

    #[test]
    fn left_fist_hold_minimizes() {
        let mut eng = TwoHandGestureEngine::new((1920, 1080), None);
        eng.update_config_dual(0.28, 2.5);
        eng.debug_force_left_pose(Some("fist"));
        let assigned = AssignedHands {
            left: Some(synth_hand(HandLabel::Left, false)),
            right: Some(synth_hand(HandLabel::Right, true)),
            rejected: vec![],
        };
        let _ = eng.process(&assigned, 0.0, (1280, 720), false);
        let out = eng.process(&assigned, 1.05, (1280, 720), false);
        assert!(
            out.system_actions
                .iter()
                .any(|a| a.type_ == SystemActionType::MinimizeWindow),
            "expected MINIMIZE, got {:?}",
            out.system_actions
        );
        assert_eq!(out.pointer_owner, "none");
        assert!(
            !out
                .mouse_actions
                .iter()
                .any(|a| matches!(
                    a.type_,
                    ActionType::Move | ActionType::Click | ActionType::RightClick
                )),
            "left fist must suppress right pointer ops, got {:?}",
            out.mouse_actions
        );
    }

    #[test]
    fn left_fist_cancels_pending_right_click_state() {
        let mut eng = TwoHandGestureEngine::new((1920, 1080), None);
        eng.update_config_dual(0.28, 2.5);
        eng.config.pinch_threshold = 0.28;
        eng.set_yolo_pinch_quirk(true);
        // Seed a pending left-click, then left fist must cancel it (not flush).
        eng.pending_click_t = Some(1.0);
        eng.pending_click_pos = Some((100, 200));
        eng.pinch_entry = true;
        eng.debug_force_left_pose(Some("fist"));
        let assigned = AssignedHands {
            left: Some(synth_hand(HandLabel::Left, false)),
            right: Some(synth_hand(HandLabel::Right, true)),
            rejected: vec![],
        };
        let out = eng.process(&assigned, 1.2, (1280, 720), false);
        assert!(
            !out
                .mouse_actions
                .iter()
                .any(|a| a.type_ == ActionType::Click || a.type_ == ActionType::RightClick),
            "pending click must be cancelled under left fist, got {:?}",
            out.mouse_actions
        );
        assert!(eng.pending_click_t.is_none());
        assert!(!eng.pinch_entry);
    }

    #[test]
    fn forced_ok_toggles_launcher() {
        let mut eng = TwoHandGestureEngine::new((1920, 1080), None);
        eng.debug_force_left_pose(Some("ok"));
        let assigned = AssignedHands {
            left: Some(synth_hand(HandLabel::Left, true)),
            right: None,
            rejected: vec![],
        };
        let out = eng.process(&assigned, 0.5, (1280, 720), false);
        assert!(out
            .system_actions
            .iter()
            .any(|a| a.type_ == SystemActionType::ToggleLauncher));
    }

    #[test]
    fn indexes_form_x_rejects_parallel() {
        let mut left = [[0.0; 2]; NUM_LANDMARKS];
        let mut right = [[0.0; 2]; NUM_LANDMARKS];
        left[5] = [100.0, 200.0];
        left[8] = [100.0, 100.0];
        right[5] = [200.0, 200.0];
        right[8] = [200.0, 100.0];
        assert!(!indexes_form_x(&left, &right));
    }

    #[test]
    fn left_index_point_is_workspace() {
        use crate::features::HandFeatures;
        let mut eng = TwoHandGestureEngine::new((1920, 1080), None);
        eng.config.pinch_threshold = 0.28;
        eng.set_yolo_pinch_quirk(true);
        let lm = synth_hand(HandLabel::Left, true).landmarks_px;
        // Pure point: index up, others curled — thumb need not pinch middle.
        let point = HandFeatures {
            palm_scale: 90.0,
            pinch_index: 1.0,
            pinch_middle: 0.9,
            index_reach: 1.2,
            fingers: [false, true, false, false, false],
        };
        assert_eq!(eng.debug_classify_left(&point, &lm), "workspace");
        // Peace (two fingers) is not workspace.
        let peace = HandFeatures {
            fingers: [false, true, true, false, false],
            ..point
        };
        assert_eq!(eng.debug_classify_left(&peace, &lm), "peace");
    }

    #[test]
    fn yolo_quirk_ok_with_index_still_open() {
        use crate::features::HandFeatures;
        let mut eng = TwoHandGestureEngine::new((1920, 1080), None);
        eng.config.pinch_threshold = 0.14;
        eng.set_yolo_pinch_quirk(true);
        let lm = synth_hand(HandLabel::Left, true).landmarks_px;
        // Tip-touch OK only (thumb≈index).
        let okish = HandFeatures {
            palm_scale: 90.0,
            pinch_index: 0.12,
            pinch_middle: 0.95,
            index_reach: 1.0,
            fingers: [true, true, true, true, true],
        };
        assert_eq!(eng.debug_classify_left(&okish, &lm), "ok");
        // Approach / half-open must NOT fire OK.
        let approach = HandFeatures {
            pinch_index: 0.35,
            pinch_middle: 0.95,
            ..okish
        };
        assert_ne!(eng.debug_classify_left(&approach, &lm), "ok");
        // Fully open hand → app_switch (not OK).
        let open = HandFeatures {
            pinch_index: 0.90,
            pinch_middle: 0.95,
            ..okish
        };
        assert_eq!(eng.debug_classify_left(&open, &lm), "app_switch");
    }

    #[test]
    fn yolo_quirk_maps_collapsed_middle_tip_to_left_click() {
        use crate::features::HandFeatures;
        let mut eng = TwoHandGestureEngine::new((1920, 1080), None);
        eng.config.pinch_threshold = 0.28;
        eng.set_yolo_pinch_quirk(true);
        let lm = synth_hand(HandLabel::Right, true).landmarks_px;
        // Tip-touch: index tip close even if middle also collapses (YOLO).
        let feat = HandFeatures {
            palm_scale: 80.0,
            pinch_index: 0.12,
            pinch_middle: 0.10,
            index_reach: 1.0,
            fingers: [false, false, true, true, false], // index curled
        };
        eng.config.pinch_threshold = 0.14;
        assert_eq!(eng.debug_classify_right(&feat, &lm), "pinch");
        // Approach / mid-air (user complaint) — must NOT left-click.
        let approach = HandFeatures {
            pinch_index: 0.45,
            pinch_middle: 0.70,
            fingers: [true, true, false, false, false],
            ..feat
        };
        assert_ne!(eng.debug_classify_right(&approach, &lm), "pinch");
        // Idle-ish collapse with index tip still far → must NOT left-click.
        let spurious = HandFeatures {
            pinch_index: 0.86,
            pinch_middle: 0.10,
            fingers: [true, false, true, false, false],
            ..feat
        };
        assert_ne!(eng.debug_classify_right(&spurious, &lm), "pinch");
        // True right-click: index extended, middle tip touching thumb.
        let right = HandFeatures {
            pinch_index: 0.85,
            pinch_middle: 0.12,
            fingers: [true, true, false, false, false],
            ..feat
        };
        assert_eq!(eng.debug_classify_right(&right, &lm), "right_click");
    }

    #[test]
    fn pinch_then_hand_lost_emits_click() {
        let mut eng = TwoHandGestureEngine::new((1920, 1080), None);
        eng.update_config_dual(0.28, 2.5);
        eng.config.pinch_threshold = 0.28;
        let mut pinched = synth_hand(HandLabel::Right, true);
        let cx = 900.0;
        let cy = 360.0;
        // Thumb tip ≈ index tip → pinch_index small; keep other tips extended.
        pinched.landmarks_px[4] = [cx - 8.0, cy - 20.0];
        pinched.landmarks_px[8] = [cx, cy - 24.0];
        let with_hand = AssignedHands {
            left: None,
            right: Some(pinched),
            rejected: vec![],
        };
        let mid = eng.process(&with_hand, 1.0, (1280, 720), false);
        assert!(mid.in_box, "synth hand must be in-box for pinch_entry");
        assert_eq!(eng.pose_debug().1, "pinch", "debug={:?}", mid.debug_state);
        let lost = AssignedHands {
            left: None,
            right: None,
            rejected: vec![],
        };
        let out = eng.process(&lost, 1.1, (1280, 720), false);
        assert!(
            out.mouse_actions
                .iter()
                .any(|a| a.type_ == ActionType::Click),
            "expected Click after hand lost mid-pinch, got {:?}",
            out.mouse_actions
        );
    }
}
