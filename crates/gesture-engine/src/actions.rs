use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionType {
    Move,
    Click,
    DoubleClick,
    MouseDown,
    MouseUp,
    RightClick,
    MiddleClick,
    Scroll,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Action {
    pub type_: ActionType,
    pub x: Option<i32>,
    pub y: Option<i32>,
    /// SCROLL only: lines this frame (+ up / - down).
    pub amount: f64,
}

impl Action {
    pub fn move_to(x: i32, y: i32) -> Self {
        Self {
            type_: ActionType::Move,
            x: Some(x),
            y: Some(y),
            amount: 0.0,
        }
    }

    pub fn click(x: i32, y: i32) -> Self {
        Self {
            type_: ActionType::Click,
            x: Some(x),
            y: Some(y),
            amount: 0.0,
        }
    }

    pub fn double_click(x: i32, y: i32) -> Self {
        Self {
            type_: ActionType::DoubleClick,
            x: Some(x),
            y: Some(y),
            amount: 0.0,
        }
    }

    pub fn mouse_down(x: i32, y: i32) -> Self {
        Self {
            type_: ActionType::MouseDown,
            x: Some(x),
            y: Some(y),
            amount: 0.0,
        }
    }

    pub fn mouse_up(x: i32, y: i32) -> Self {
        Self {
            type_: ActionType::MouseUp,
            x: Some(x),
            y: Some(y),
            amount: 0.0,
        }
    }

    pub fn right_click(x: i32, y: i32) -> Self {
        Self {
            type_: ActionType::RightClick,
            x: Some(x),
            y: Some(y),
            amount: 0.0,
        }
    }

    pub fn middle_click(x: i32, y: i32) -> Self {
        Self {
            type_: ActionType::MiddleClick,
            x: Some(x),
            y: Some(y),
            amount: 0.0,
        }
    }

    pub fn scroll(amount: f64) -> Self {
        Self {
            type_: ActionType::Scroll,
            x: None,
            y: None,
            amount,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemActionType {
    ToggleLauncher,
    ToggleVolumeUnlock,
    LockAllControls,
    WorkspaceSwitch,
    TabPrev,
    GnomeWorkspaceNext,
    GnomeWorkspacePrev,
    AppSwitch,
    AppSwitchPrev,
    AppSwitchHold,
    AppSwitchEnd,
    CloseTab,
    MinimizeWindow,
    SetVolume,
    RollbackVolume,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SystemAction {
    pub type_: SystemActionType,
    pub value: Option<f64>,
}

impl SystemAction {
    pub fn new(type_: SystemActionType) -> Self {
        Self { type_, value: None }
    }

    pub fn with_value(type_: SystemActionType, value: f64) -> Self {
        Self {
            type_,
            value: Some(value),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FsmState {
    NoHand,
    OutOfBox,
    Idle,
    Tracking,
    PreClick,
    Pinch,
    Dragging,
    RightClick,
    Scrolling,
    Clutch,
}
