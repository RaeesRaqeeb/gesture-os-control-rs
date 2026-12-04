use crate::actions::{Action, SystemAction, SystemActionType};
use crate::two_hand::TwoHandFrameOutput;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceCommand {
    VoiceActivate,
    VoiceDeactivate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateState {
    pub armed: bool,
    pub controls_locked: bool,
    pub launcher_mode: bool,
    pub volume_unlocked: bool,
    pub pointer_owner: String,
    pub volume_baseline: Option<i32>,
}

impl Default for GateState {
    fn default() -> Self {
        Self {
            armed: false,
            controls_locked: false,
            launcher_mode: false,
            volume_unlocked: false,
            pointer_owner: "none".into(),
            volume_baseline: None,
        }
    }
}

#[derive(Debug, Default)]
pub struct ControlGate {
    pub state: GateState,
}

impl ControlGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn handle_voice(&mut self, command: VoiceCommand) -> &GateState {
        match command {
            VoiceCommand::VoiceActivate => {
                self.state.armed = true;
                if !self.state.launcher_mode {
                    self.state.pointer_owner = "right".into();
                }
            }
            VoiceCommand::VoiceDeactivate => {
                self.state = GateState::default();
            }
        }
        &self.state
    }

    pub fn route(
        &mut self,
        frame: &TwoHandFrameOutput,
    ) -> (Vec<Action>, Vec<SystemAction>, GateState) {
        if !self.state.armed {
            return (vec![], vec![], self.state.clone());
        }

        let inbound = &frame.system_actions;
        let mut outbound = inbound.clone();

        if inbound
            .iter()
            .any(|a| a.type_ == SystemActionType::ToggleLauncher)
        {
            self.state.launcher_mode = !self.state.launcher_mode;
            self.state.pointer_owner = "right".into();
        }

        for action in inbound {
            match action.type_ {
                SystemActionType::LockAllControls => {
                    self.state.controls_locked = !self.state.controls_locked;
                }
                SystemActionType::ToggleVolumeUnlock => {
                    self.state.volume_unlocked = !self.state.volume_unlocked;
                    if !self.state.volume_unlocked {
                        outbound.push(SystemAction::new(SystemActionType::RollbackVolume));
                        self.state.volume_baseline = None;
                    }
                }
                SystemActionType::RollbackVolume => {
                    self.state.volume_baseline = None;
                }
                _ => {}
            }
        }

        if !self.state.volume_unlocked {
            outbound.retain(|a| a.type_ != SystemActionType::SetVolume);
        }

        if self.state.controls_locked {
            return (vec![], vec![], self.state.clone());
        }

        self.state.pointer_owner = "right".into();
        (frame.mouse_actions.clone(), outbound, self.state.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::ActionType;

    fn frame_sys(sys: Vec<SystemAction>) -> TwoHandFrameOutput {
        TwoHandFrameOutput {
            mouse_actions: vec![],
            system_actions: sys,
            pointer_owner: "right".into(),
            ..Default::default()
        }
    }

    #[test]
    fn voice_activate_arms() {
        let mut g = ControlGate::new();
        g.handle_voice(VoiceCommand::VoiceActivate);
        assert!(g.state.armed);
    }

    #[test]
    fn launcher_toggles() {
        let mut g = ControlGate::new();
        g.handle_voice(VoiceCommand::VoiceActivate);
        let (_, sys, state) = g.route(&frame_sys(vec![SystemAction::new(
            SystemActionType::ToggleLauncher,
        )]));
        assert!(state.launcher_mode);
        assert_eq!(sys[0].type_, SystemActionType::ToggleLauncher);
    }

    #[test]
    fn shaka_locks() {
        let mut g = ControlGate::new();
        g.handle_voice(VoiceCommand::VoiceActivate);
        g.route(&frame_sys(vec![SystemAction::new(
            SystemActionType::LockAllControls,
        )]));
        assert!(g.state.controls_locked);
        let (mouse, sys, _) = g.route(&TwoHandFrameOutput {
            mouse_actions: vec![Action::move_to(1, 1)],
            system_actions: vec![SystemAction::new(SystemActionType::WorkspaceSwitch)],
            ..Default::default()
        });
        assert!(mouse.is_empty());
        assert!(sys.is_empty());
    }

    #[test]
    fn second_shaka_unlocks() {
        let mut g = ControlGate::new();
        g.handle_voice(VoiceCommand::VoiceActivate);
        let lock = frame_sys(vec![SystemAction::new(SystemActionType::LockAllControls)]);
        g.route(&lock);
        g.route(&lock);
        assert!(!g.state.controls_locked);
    }

    #[test]
    fn volume_unlock_cancel_emits_rollback() {
        let mut g = ControlGate::new();
        g.handle_voice(VoiceCommand::VoiceActivate);
        let unlock = frame_sys(vec![SystemAction::new(SystemActionType::ToggleVolumeUnlock)]);
        g.route(&unlock);
        let (_, sys, state) = g.route(&unlock);
        assert!(!state.volume_unlocked);
        assert!(sys.iter().any(|a| a.type_ == SystemActionType::RollbackVolume));
    }

    #[test]
    fn set_volume_suppressed_until_unlocked() {
        let mut g = ControlGate::new();
        g.handle_voice(VoiceCommand::VoiceActivate);
        let (_, sys, state) = g.route(&frame_sys(vec![SystemAction::with_value(
            SystemActionType::SetVolume,
            40.0,
        )]));
        assert!(!state.volume_unlocked);
        assert!(sys.is_empty());
    }

    #[test]
    fn disarmed_drops_everything() {
        let mut g = ControlGate::new();
        let (m, s, state) = g.route(&TwoHandFrameOutput {
            mouse_actions: vec![Action {
                type_: ActionType::Move,
                x: Some(1),
                y: Some(1),
                amount: 0.0,
            }],
            system_actions: vec![SystemAction::new(SystemActionType::ToggleLauncher)],
            ..Default::default()
        });
        assert!(!state.armed);
        assert!(m.is_empty() && s.is_empty());
    }

    #[test]
    fn voice_deactivate_clears() {
        let mut g = ControlGate::new();
        g.handle_voice(VoiceCommand::VoiceActivate);
        g.state.launcher_mode = true;
        g.state.pointer_owner = "left".into();
        g.handle_voice(VoiceCommand::VoiceDeactivate);
        assert!(!g.state.armed);
        assert!(!g.state.launcher_mode);
        assert_eq!(g.state.pointer_owner, "none");
    }

    #[test]
    fn launcher_still_forwards_mouse() {
        let mut g = ControlGate::new();
        g.handle_voice(VoiceCommand::VoiceActivate);
        g.route(&frame_sys(vec![SystemAction::new(
            SystemActionType::ToggleLauncher,
        )]));
        let (mouse, _, state) = g.route(&TwoHandFrameOutput {
            mouse_actions: vec![Action::move_to(200, 200)],
            system_actions: vec![],
            ..Default::default()
        });
        assert!(state.launcher_mode);
        assert_eq!(mouse.len(), 1);
        assert_eq!(mouse[0].type_, ActionType::Move);
    }
}
