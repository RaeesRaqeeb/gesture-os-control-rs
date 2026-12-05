//! Always-on wake/sleep supervisor — Python `voice_daemon.py` parity.
//!
//! Starts `gesture-os-session` on wake; stops it on sleep.
//! In cloud / without a mic, use `--mock-voice` and submit commands via the
//! companion test binary path, or `--auto-wake` for an immediate session.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use anyhow::Result;
use clap::Parser;
use gesture_engine::VoiceCommand;
use gesture_voice::{MockVoiceListener, VoiceListener};
use tracing::{info, warn};

#[derive(Debug, Parser)]
#[command(
    name = "gesture-os-daemon",
    about = "Wake/sleep supervisor for gesture-os-session"
)]
struct Args {
    /// Path to gesture-os-session binary (default: same directory / PATH).
    #[arg(long, env = "GESTURE_SESSION_BIN")]
    session_bin: Option<PathBuf>,

    /// Use mock voice (no microphone). Live mic/Vosk is deferred — this is the
    /// supported wake path until ASR lands. Pair with --auto-wake to start a session.
    #[arg(long, default_value_t = false)]
    mock_voice: bool,

    /// Immediately queue a wake and start a session once (desktop smoke / CI).
    #[arg(long, default_value_t = false)]
    auto_wake: bool,

    /// Pass --dry-run to the session child (synthetic landmarks; no camera/uinput).
    #[arg(long, default_value_t = false)]
    dry_run: bool,

    /// Screen size for the session.
    #[arg(long, default_value = "1920x1080", env = "GESTURE_SCREEN")]
    screen: String,

    /// How long to keep the daemon alive after auto-wake in mock mode (ms).
    #[arg(long, default_value_t = 500)]
    mock_hold_ms: u64,
}

fn resolve_session_bin(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    if let Ok(exe) = std::env::current_exe() {
        let sibling = exe.with_file_name("gesture-os-session");
        if sibling.exists() {
            return sibling;
        }
    }
    PathBuf::from("gesture-os-session")
}

fn start_session(bin: &PathBuf, screen: &str, dry_run: bool) -> Result<Child> {
    let mut cmd = Command::new(bin);
    cmd.arg("--screen").arg(screen).arg("--arm");
    if dry_run {
        cmd.arg("--dry-run").arg("--dry-frames").arg("60");
    }
    cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    info!(?bin, dry_run, "starting session");
    Ok(cmd.spawn()?)
}

fn stop_session(child: &mut Option<Child>) {
    if let Some(c) = child.as_mut() {
        let _ = c.kill();
        let _ = c.wait();
    }
    *child = None;
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    let bin = resolve_session_bin(args.session_bin.clone());
    let running = Arc::new(AtomicBool::new(true));

    let mut voice: Box<dyn VoiceListener> = if args.mock_voice || args.auto_wake {
        let mut m = MockVoiceListener::new();
        if args.auto_wake {
            m.push(VoiceCommand::VoiceActivate);
        }
        Box::new(m)
    } else {
        warn!(
            "VOICE DEFERRED: live mic/Vosk is not linked — wake words will not work. \
             Use --mock-voice --auto-wake for a live camera session, or run \
             gesture-os-session --arm directly."
        );
        Box::new(MockVoiceListener::new())
    };

    info!(
        status = voice.status(),
        bin = %bin.display(),
        "gesture-os-daemon listening"
    );

    let mut session: Option<Child> = None;
    let started = std::time::Instant::now();

    while running.load(Ordering::SeqCst) {
        if let Some(c) = session.as_mut() {
            if let Ok(Some(status)) = c.try_wait() {
                info!(?status, "session exited");
                session = None;
                if args.auto_wake && args.mock_voice {
                    break;
                }
            }
        }

        for cmd in voice.poll() {
            info!(?cmd, heard = voice.last_heard(), "voice command");
            match cmd {
                VoiceCommand::VoiceActivate => {
                    if session.is_none() {
                        match start_session(&bin, &args.screen, args.dry_run) {
                            Ok(c) => session = Some(c),
                            Err(e) => warn!("failed to start session: {e}"),
                        }
                    }
                }
                VoiceCommand::VoiceDeactivate => {
                    stop_session(&mut session);
                    info!("stopped session");
                }
            }
        }

        if args.auto_wake
            && args.mock_voice
            && started.elapsed() > Duration::from_millis(args.mock_hold_ms)
            && session.is_none()
        {
            break;
        }

        thread::sleep(Duration::from_millis(100));
    }

    stop_session(&mut session);
    info!("daemon exit");
    Ok(())
}
