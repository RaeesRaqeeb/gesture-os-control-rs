//! Linux uinput absolute pointer + system key combos.
//!
//! Parity target: Python `OSController` (uinput-abs) + `LinuxSystemRouter`.

use gesture_engine::{Action, SystemAction, SystemActionType};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum InputError {
    #[error("uinput unavailable: {0}")]
    Unavailable(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub trait PointerBackend {
    fn execute_mouse(&mut self, actions: &[Action]) -> Result<(), InputError>;
    fn release_all(&mut self) -> Result<(), InputError>;
}

pub trait SystemBackend {
    fn execute_system(&mut self, actions: &[SystemAction]) -> Result<(), InputError>;
    fn release_held(&mut self) -> Result<(), InputError>;
    fn adopt_volume_baseline(&mut self, baseline: Option<i32>);
    fn volume_baseline(&self) -> Option<i32>;
}

/// Records actions for unit tests (no kernel device).
#[derive(Debug, Default)]
pub struct MockInput {
    pub mouse: Vec<Action>,
    pub system: Vec<SystemAction>,
    pub volume_baseline: Option<i32>,
    held_super: bool,
}

impl PointerBackend for MockInput {
    fn execute_mouse(&mut self, actions: &[Action]) -> Result<(), InputError> {
        self.mouse.extend_from_slice(actions);
        Ok(())
    }

    fn release_all(&mut self) -> Result<(), InputError> {
        Ok(())
    }
}

impl SystemBackend for MockInput {
    fn execute_system(&mut self, actions: &[SystemAction]) -> Result<(), InputError> {
        for a in actions {
            if a.type_ == SystemActionType::AppSwitchHold
                || a.type_ == SystemActionType::AppSwitch
                || a.type_ == SystemActionType::AppSwitchPrev
            {
                self.held_super = true;
            }
            if a.type_ == SystemActionType::AppSwitchEnd {
                self.held_super = false;
            }
            self.system.push(*a);
        }
        Ok(())
    }

    fn release_held(&mut self) -> Result<(), InputError> {
        self.held_super = false;
        Ok(())
    }

    fn adopt_volume_baseline(&mut self, baseline: Option<i32>) {
        if baseline.is_some() {
            self.volume_baseline = baseline;
        }
    }

    fn volume_baseline(&self) -> Option<i32> {
        self.volume_baseline
    }
}

#[cfg(target_os = "linux")]
mod linux;

#[cfg(target_os = "linux")]
pub use linux::{LinuxPointer, LinuxSystemRouter, UInputBundle};

/// Fallback stubs for non-Linux CI hosts.
#[cfg(not(target_os = "linux"))]
pub struct LinuxPointer;

#[cfg(not(target_os = "linux"))]
impl LinuxPointer {
    pub fn open(_screen: (i32, i32)) -> Result<Self, InputError> {
        Err(InputError::Unavailable(
            "uinput only available on Linux".into(),
        ))
    }
}

#[cfg(not(target_os = "linux"))]
impl PointerBackend for LinuxPointer {
    fn execute_mouse(&mut self, _actions: &[Action]) -> Result<(), InputError> {
        Err(InputError::Unavailable("not linux".into()))
    }
    fn release_all(&mut self) -> Result<(), InputError> {
        Ok(())
    }
}

#[cfg(not(target_os = "linux"))]
pub struct LinuxSystemRouter;

#[cfg(not(target_os = "linux"))]
impl LinuxSystemRouter {
    pub fn open() -> Result<Self, InputError> {
        Err(InputError::Unavailable(
            "system keys only available on Linux".into(),
        ))
    }
}

#[cfg(not(target_os = "linux"))]
impl SystemBackend for LinuxSystemRouter {
    fn execute_system(&mut self, _actions: &[SystemAction]) -> Result<(), InputError> {
        Err(InputError::Unavailable("not linux".into()))
    }
    fn release_held(&mut self) -> Result<(), InputError> {
        Ok(())
    }
    fn adopt_volume_baseline(&mut self, _baseline: Option<i32>) {}
    fn volume_baseline(&self) -> Option<i32> {
        None
    }
}

/// Describe which system combo a SystemAction maps to (for docs/tests).
pub fn system_action_keys(action: SystemActionType) -> &'static str {
    match action {
        SystemActionType::ToggleLauncher => "Super",
        SystemActionType::MinimizeWindow => "Super+H",
        SystemActionType::WorkspaceSwitch => "Ctrl+Tab",
        SystemActionType::TabPrev => "Ctrl+Shift+Tab",
        SystemActionType::GnomeWorkspaceNext => "Super+PageDown",
        SystemActionType::GnomeWorkspacePrev => "Super+PageUp",
        SystemActionType::CloseTab => "Ctrl+W",
        SystemActionType::AppSwitch | SystemActionType::AppSwitchHold => "Super (hold) + Tab",
        SystemActionType::AppSwitchPrev => "Super (hold) + Shift+Tab",
        SystemActionType::AppSwitchEnd => "Super up",
        _ => "(non-key)",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gesture_engine::ActionType;

    #[test]
    fn mock_records_mouse_and_system() {
        let mut m = MockInput::default();
        m.execute_mouse(&[Action::move_to(10, 20)]).unwrap();
        m.execute_system(&[SystemAction::new(SystemActionType::MinimizeWindow)])
            .unwrap();
        assert_eq!(m.mouse[0].type_, ActionType::Move);
        assert_eq!(m.system[0].type_, SystemActionType::MinimizeWindow);
        assert_eq!(
            system_action_keys(SystemActionType::MinimizeWindow),
            "Super+H"
        );
    }
}
