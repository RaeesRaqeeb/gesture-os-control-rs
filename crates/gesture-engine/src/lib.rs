//! Pure computation crate: landmarks → mouse/system actions.
//! Ports the Python headless path (`control_gate`, `multi_hand`, `two_hand_gestures`,
//! `gestures` geometry, `filters`) without camera/OS I/O.

pub mod actions;
pub mod config;
pub mod control_gate;
pub mod features;
pub mod filters;
pub mod multi_hand;
pub mod topology;
pub mod two_hand;

pub use actions::{Action, ActionType, SystemAction, SystemActionType};
pub use config::GestureConfig;
pub use control_gate::{ControlGate, GateState, VoiceCommand};
pub use features::{extract_features, FingerStateDetector, HandFeatures};
pub use filters::OneEuroFilter;
pub use multi_hand::{
    selfie_hand_label, AssignedHands, HandLabel, HandObservation, RoleAssigner,
};
pub use two_hand::{TwoHandFrameOutput, TwoHandGestureEngine};
