//! Always-on wake/sleep supervisor — Python `voice_daemon.py` parity.
//!
//! Starts `gesture-os-session` on **"wake up buddy"**; stops it on **"sleep buddy"**.
//! Live mic uses the Vosk Python worker. Mock / auto-wake remain for CI.

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Parser;
use gesture_engine::VoiceCommand;
use gesture_voice::{
    default_vosk_paths, MockVoiceListener, VoiceListener, VoskProcessVoiceListener,
};
use tracing::{info, warn};

#[derive(Debug, Parser)]
#[command(
    name = "gesture-os-daemon",
    about = "Wake/sleep supervisor for gesture-os-session (say \"wake up buddy\" / \"sleep buddy\")"
)]
struct Args {
    /// Path to gesture-os-session binary (default: same directory / PATH).
    #[arg(long, env = "GESTURE_SESSION_BIN")]
    session_bin: Option<PathBuf>,

    /// Repo root (for vosk worker + model). Default: walk up from cwd / exe.
    #[arg(long, env = "GESTURE_ROOT")]
    root: Option<PathBuf>,

    /// Use mock voice (no microphone).
    #[arg(long, default_value_t = false)]
    mock_voice: bool,

    /// Immediately queue a wake and start a session once (desktop smoke / CI).
    #[arg(long, default_value_t = false)]
    auto_wake: bool,

    /// Pass --dry-run to the session child (synthetic landmarks; no camera/uinput).
    #[arg(long, default_value_t = false)]
    dry_run: bool,

    /// Prefill CUDA ORT env for the session child (Quadro T2000 / ort-cuda build).
    #[arg(long, default_value_t = false, env = "GESTURE_DAEMON_CUDA")]
    cuda: bool,

    /// Screen size for the session.
    #[arg(long, default_value = "1920x1080", env = "GESTURE_SCREEN")]
    screen: String,

    /// Camera index for the session.
    #[arg(long, default_value_t = 0, env = "GESTURE_CAMERA")]
    camera: u32,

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

fn resolve_root(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    if let Ok(r) = std::env::var("GESTURE_ROOT") {
        return PathBuf::from(r);
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("scripts/vosk_voice_worker.py").is_file() {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().take(5) {
            if anc.join("scripts/vosk_voice_worker.py").is_file() {
                return anc.to_path_buf();
            }
        }
    }
    cwd
}

fn apply_cuda_env(cmd: &mut Command, root: &std::path::Path) {
    cmd.env("GESTURE_INFER", "ort");
    cmd.env("GESTURE_ORT_EP", "cuda");
    cmd.env("GESTURE_POINTER", std::env::var("GESTURE_POINTER").unwrap_or_else(|_| "rel".into()));
    cmd.env(
        "GESTURE_MODEL",
        std::env::var("GESTURE_MODEL").unwrap_or_else(|_| "models/best.onnx".into()),
    );

    // Prefer libs discovered by setup_ort_cuda_libs / run_session_cuda.
    if let Ok(v) = std::env::var("LD_LIBRARY_PATH") {
        cmd.env("LD_LIBRARY_PATH", v);
    }
    if let Ok(v) = std::env::var("GESTURE_CUDA_LIB") {
        cmd.env("GESTURE_CUDA_LIB", v);
    } else {
        let cu = root.join(".venv-ort-cuda/lib/python3.14/site-packages/nvidia/cu13/lib");
        if cu.is_dir() {
            cmd.env("GESTURE_CUDA_LIB", &cu);
        }
    }
    if let Ok(v) = std::env::var("GESTURE_CUDNN_LIB") {
        cmd.env("GESTURE_CUDNN_LIB", v);
    } else {
        let cudnn = root.join(".venv-ort-cuda/lib/python3.14/site-packages/nvidia/cudnn/lib");
        if cudnn.is_dir() {
            cmd.env("GESTURE_CUDNN_LIB", &cudnn);
        }
    }
}

fn start_session(
    bin: &PathBuf,
    root: &std::path::Path,
    screen: &str,
    camera: u32,
    dry_run: bool,
    cuda: bool,
) -> Result<Child> {
    let mut cmd = Command::new(bin);
    cmd.arg("--screen")
        .arg(screen)
        .arg("--camera")
        .arg(camera.to_string())
        .arg("--arm")
        .current_dir(root);
    if dry_run {
        cmd.arg("--dry-run").arg("--dry-frames").arg("60");
    }
    if cuda {
        apply_cuda_env(&mut cmd, root);
    }
    cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
    info!(?bin, dry_run, cuda, "starting session");
    Ok(cmd.spawn()?)
}

fn stop_session(child: &mut Option<Child>) {
    if let Some(c) = child.as_mut() {
        let _ = c.kill();
        let _ = c.wait();
    }
    *child = None;
}

fn open_voice(args: &Args, root: &std::path::Path) -> Result<Box<dyn VoiceListener>> {
    if args.mock_voice || args.auto_wake {
        let mut m = MockVoiceListener::new();
        if args.auto_wake {
            m.push(VoiceCommand::VoiceActivate);
        }
        return Ok(Box::new(m));
    }

    let (worker, py) = default_vosk_paths(root);
    match VoskProcessVoiceListener::spawn(&worker, &py, Some(root)) {
        Ok(v) => Ok(Box::new(v)),
        Err(e) => {
            bail!(
                "live mic/Vosk failed: {e}\n\
                 Fix:\n\
                   ./scripts/setup_vosk_voice.sh\n\
                   # ensure mic capture: pw-record or parec\n\
                 Or smoke without mic:\n\
                   gesture-os-daemon --mock-voice --auto-wake --cuda"
            );
        }
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    let root = resolve_root(args.root.clone());
    let bin = resolve_session_bin(args.session_bin.clone());
    let running = Arc::new(AtomicBool::new(true));
    {
        let r = running.clone();
        ctrlc::set_handler(move || {
            r.store(false, Ordering::SeqCst);
        })
        .context("ctrlc")?;
    }

    let mut voice = open_voice(&args, &root)?;

    info!(
        status = voice.status(),
        bin = %bin.display(),
        root = %root.display(),
        cuda = args.cuda,
        "gesture-os-daemon listening — say \"wake up buddy\" / \"sleep buddy\""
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
                        match start_session(
                            &bin,
                            &root,
                            &args.screen,
                            args.camera,
                            args.dry_run,
                            args.cuda,
                        ) {
                            Ok(c) => session = Some(c),
                            Err(e) => warn!("failed to start session: {e}"),
                        }
                    } else {
                        info!("session already running");
                    }
                }
                VoiceCommand::VoiceDeactivate => {
                    stop_session(&mut session);
                    info!("stopped session (sleep buddy)");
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
