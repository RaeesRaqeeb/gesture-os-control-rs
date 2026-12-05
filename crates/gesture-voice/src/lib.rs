//! Offline wake/sleep voice gate.
//!
//! Phrase parsing matches the Python lab. Live mic uses a Python Vosk worker
//! ([`vosk_process::VoskProcessVoiceListener`]); CI uses [`MockVoiceListener`].

use gesture_engine::VoiceCommand;
use std::collections::VecDeque;

mod vosk_process;
pub use vosk_process::{default_vosk_paths, VoskProcessVoiceListener};

const WAKE: &[&str] = &["wake", "wake up", "wake up buddy", "wakeup buddy"];
const SLEEP: &[&str] = &["sleep", "sleep time", "sleep time buddy", "sleep buddy"];

/// Parse a transcript into a wake/sleep command (Python parity).
pub fn parse_voice_command(text: &str, confidence: f64) -> Option<VoiceCommand> {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    if confidence < 0.75 || normalized.is_empty() {
        return None;
    }
    if WAKE.iter().any(|p| *p == normalized) || normalized.starts_with("wake") {
        return Some(VoiceCommand::VoiceActivate);
    }
    if SLEEP.iter().any(|p| *p == normalized) || normalized.starts_with("sleep") {
        return Some(VoiceCommand::VoiceDeactivate);
    }
    None
}

pub trait VoiceListener: Send {
    fn poll(&mut self) -> Vec<VoiceCommand>;
    fn status(&self) -> &str;
    fn last_heard(&self) -> &str;
}

#[derive(Debug, Default)]
pub struct MockVoiceListener {
    queue: VecDeque<VoiceCommand>,
    pub status: String,
    pub last_heard: String,
}

impl MockVoiceListener {
    pub fn new() -> Self {
        Self {
            status: "mock".into(),
            ..Default::default()
        }
    }

    pub fn submit_transcript(&mut self, text: &str, confidence: f64) -> Option<VoiceCommand> {
        self.last_heard = text.trim().to_string();
        let cmd = parse_voice_command(text, confidence);
        if let Some(c) = cmd {
            self.queue.push_back(c);
        }
        cmd
    }

    pub fn push(&mut self, cmd: VoiceCommand) {
        self.queue.push_back(cmd);
    }
}

impl VoiceListener for MockVoiceListener {
    fn poll(&mut self) -> Vec<VoiceCommand> {
        self.queue.drain(..).collect()
    }

    fn status(&self) -> &str {
        &self.status
    }

    fn last_heard(&self) -> &str {
        &self.last_heard
    }
}

/// Stdin line listener: type `wake` / `sleep` for desktop debugging without a mic.
#[derive(Debug, Default)]
pub struct StdinVoiceListener {
    last_heard: String,
    status: String,
    pending: VecDeque<VoiceCommand>,
}

impl StdinVoiceListener {
    pub fn new() -> Self {
        Self {
            status: "stdin".into(),
            ..Default::default()
        }
    }

    /// Non-blocking: drain any lines already available on stdin (best-effort).
    pub fn pump_line(&mut self, line: &str) {
        self.last_heard = line.trim().to_string();
        if let Some(c) = parse_voice_command(line, 0.99) {
            self.pending.push_back(c);
        }
    }
}

impl VoiceListener for StdinVoiceListener {
    fn poll(&mut self) -> Vec<VoiceCommand> {
        self.pending.drain(..).collect()
    }
    fn status(&self) -> &str {
        &self.status
    }
    fn last_heard(&self) -> &str {
        &self.last_heard
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_phrases() {
        assert_eq!(
            parse_voice_command("wake up buddy", 0.9),
            Some(VoiceCommand::VoiceActivate)
        );
        assert_eq!(
            parse_voice_command("WAKE", 0.9),
            Some(VoiceCommand::VoiceActivate)
        );
    }

    #[test]
    fn sleep_phrases() {
        assert_eq!(
            parse_voice_command("sleep time", 0.91),
            Some(VoiceCommand::VoiceDeactivate)
        );
        assert_eq!(
            parse_voice_command("sleep buddy", 0.9),
            Some(VoiceCommand::VoiceDeactivate)
        );
    }

    #[test]
    fn low_confidence_ignored() {
        assert_eq!(parse_voice_command("wake", 0.5), None);
    }

    #[test]
    fn mock_listener_queues() {
        let mut v = MockVoiceListener::new();
        v.submit_transcript("wake", 0.95);
        let cmds = v.poll();
        assert_eq!(cmds, vec![VoiceCommand::VoiceActivate]);
    }
}
