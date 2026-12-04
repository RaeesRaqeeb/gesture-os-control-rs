//! Headless gesture session — Python `headless_session.py` parity.
//!
//! Without a camera (cloud CI / `--dry-run`), runs a short synthetic loop to
//! prove the gate + engine + input routing path.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use gesture_engine::{
    topology::NUM_LANDMARKS, AssignedHands, ControlGate, HandLabel, HandObservation, RoleAssigner,
    TwoHandGestureEngine, VoiceCommand,
};
use gesture_input::{MockInput, PointerBackend, SystemBackend};
use tracing::{info, warn};

#[derive(Debug, Parser)]
#[command(name = "gesture-os-session", about = "Headless gesture OS control session")]
struct Args {
    /// Screen size WxH (absolute uinput range).
    #[arg(long, default_value = "1920x1080", env = "GESTURE_SCREEN")]
    screen: String,

    /// Dry-run: mock landmarks + mock input (no camera/uinput).
    #[arg(long, default_value_t = false)]
    dry_run: bool,

    /// Frames to process in dry-run before exit (0 = forever until signal).
    #[arg(long, default_value_t = 30)]
    dry_frames: u32,

    /// Arm the control gate immediately (Python headless does this after voice wake).
    #[arg(long, default_value_t = true)]
    arm: bool,
}

fn parse_screen(s: &str) -> Result<(i32, i32)> {
    let (w, h) = s
        .split_once('x')
        .or_else(|| s.split_once('X'))
        .context("screen must look like 1920x1080")?;
    Ok((w.parse()?, h.parse()?))
}

fn synth_open_right() -> HandObservation {
    let mut norm = [[0.0; 3]; NUM_LANDMARKS];
    let mut px = [[0.0; 2]; NUM_LANDMARKS];
    let cx = 900.0_f64;
    let cy = 360.0_f64;
    for i in 0..NUM_LANDMARKS {
        px[i] = [cx, cy];
        norm[i] = [cx / 1280.0, cy / 720.0, 0.0];
    }
    px[0] = [cx, cy + 80.0];
    px[9] = [cx, cy];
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
    HandObservation {
        label: HandLabel::Right,
        score: 0.95,
        landmarks_norm: norm,
        landmarks_px: px,
    }
}

fn run_dry(screen: (i32, i32), frames: u32, arm: bool) -> Result<()> {
    let mut gate = ControlGate::new();
    if arm {
        gate.handle_voice(VoiceCommand::VoiceActivate);
    }
    let mut roles = RoleAssigner::default();
    let mut engine = TwoHandGestureEngine::new(screen, None);
    engine.update_config_dual(0.28, 2.5);
    let mut input = MockInput::default();

    let t0 = Instant::now();
    let n = if frames == 0 { 30 } else { frames };
    for i in 0..n {
        let now = t0.elapsed().as_secs_f64();
        let obs = vec![synth_open_right()];
        let assigned = roles.assign(&obs, (1280, 720));
        let frame_out = engine.process(&assigned, now, (1280, 720), gate.state.volume_unlocked);
        let (mouse, system, state) = gate.route(&frame_out);
        input.adopt_volume_baseline(state.volume_baseline);
        input.execute_mouse(&mouse)?;
        input.execute_system(&system)?;
        if let Some(b) = input.volume_baseline() {
            gate.state.volume_baseline = Some(b);
        }
        if i == 0 {
            info!(
                armed = state.armed,
                mouse = mouse.len(),
                system = system.len(),
                "dry-run frame0"
            );
        }
        thread::sleep(Duration::from_millis(16));
    }
    let release = engine.release();
    input.execute_mouse(&release)?;
    input.release_all()?;
    input.release_held()?;
    info!(
        mouse_actions = input.mouse.len(),
        system_actions = input.system.len(),
        "dry-run complete"
    );
    Ok(())
}

fn run_live(screen: (i32, i32), arm: bool) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use gesture_input::{LinuxPointer, LinuxSystemRouter};

        let stop = Arc::new(AtomicBool::new(false));
        {
            let stop = Arc::clone(&stop);
            ctrlc_stub(stop);
        }

        let mut pointer = match LinuxPointer::open(screen) {
            Ok(p) => p,
            Err(e) => {
                warn!("uinput pointer unavailable ({e}); falling back to dry-run mock");
                return run_dry(screen, 30, arm);
            }
        };
        let mut keys = match LinuxSystemRouter::open() {
            Ok(k) => k,
            Err(e) => {
                warn!("uinput keys unavailable ({e}); continuing pointer-only");
                // Use mock for keys
                let mut gate = ControlGate::new();
                if arm {
                    gate.handle_voice(VoiceCommand::VoiceActivate);
                }
                info!("live pointer open; camera capture not wired in this milestone — use --dry-run or supply fixtures");
                let _ = AssignedHands::default();
                let _ = pointer;
                return Ok(());
            }
        };

        let mut gate = ControlGate::new();
        if arm {
            gate.handle_voice(VoiceCommand::VoiceActivate);
        }
        info!(
            "live session armed screen={}x{} (camera capture: see README; use --dry-run in cloud)",
            screen.0, screen.1
        );

        // Camera path deferred: nokhwa/v4l needs a real device. Keep process alive
        // so systemd + voice daemon lifecycle matches Python until capture lands.
        while !stop.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(200));
        }

        let _ = keys.release_held();
        let _ = pointer.release_all();
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (screen, arm);
        warn!("live mode requires Linux; running dry-run");
        run_dry(screen, 30, arm)
    }
}

fn ctrlc_stub(stop: Arc<AtomicBool>) {
    // Avoid extra dependency: rely on SIGTERM via simple signal on Linux later.
    // For now, daemon parent kills the child.
    let _ = stop;
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args = Args::parse();
    let screen = parse_screen(&args.screen)?;
    info!(?args, "gesture-os-session starting");
    if args.dry_run || std::env::var_os("GESTURE_DRY_RUN").is_some() {
        run_dry(screen, args.dry_frames, args.arm)
    } else {
        run_live(screen, args.arm)
    }
}
