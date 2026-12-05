//! Headless gesture session — Python `headless_session.py` parity.
//!
//! Live path (Linux desktop): V4L2 camera → MediaPipe Tasks landmarker →
//! gesture-engine → `/dev/uinput`. Use `--dry-run` for synthetic CI smoke.
//!
//! Voice wake/sleep stays with `gesture-os-daemon` and is **deferred** (mock /
//! `--arm` only) until Vosk/mic lands — this binary does not open a microphone.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Parser;
use gesture_engine::{
    topology::NUM_LANDMARKS, ControlGate, HandLabel, HandObservation, RoleAssigner,
    TwoHandGestureEngine, VoiceCommand,
};
use gesture_infer::{
    apply_selfie_labels, CameraCapture, HandLandmarker, MpProcessLandmarker, OrtHandLandmarker,
    V4lCamera,
};
use gesture_input::{MockInput, PointerBackend, SystemBackend};
use tracing::{info, warn};

#[derive(Debug, Parser)]
#[command(
    name = "gesture-os-session",
    about = "Headless gesture OS control session (camera + landmarker + uinput)"
)]
struct Args {
    /// Screen size WxH (absolute uinput range).
    #[arg(long, default_value = "1920x1080", env = "GESTURE_SCREEN")]
    screen: String,

    /// Dry-run: mock landmarks + mock input (no camera/uinput).
    #[arg(long, default_value_t = false)]
    dry_run: bool,

    /// Frames to process in dry-run before exit (0 = 30).
    #[arg(long, default_value_t = 30)]
    dry_frames: u32,

    /// Arm the control gate immediately (Python headless does this after voice wake).
    /// Default true because live mic/Vosk wake is deferred — start armed for desktop use.
    #[arg(long, default_value_t = true)]
    arm: bool,

    /// V4L2 camera index (`/dev/videoN`). Prefer the laptop webcam (index 0).
    #[arg(long, default_value_t = 0, env = "GESTURE_CAMERA")]
    camera: u32,

    /// Optional ONNX model path (`--features ort`). When unset, uses MediaPipe Tasks worker.
    #[arg(long, env = "GESTURE_MODEL")]
    model: Option<PathBuf>,

    /// Repo root for locating `scripts/mp_landmarker_worker.py` + `models/`.
    #[arg(long, env = "GESTURE_ROOT")]
    root: Option<PathBuf>,
}

fn parse_screen(s: &str) -> Result<(i32, i32)> {
    let (w, h) = s
        .split_once('x')
        .or_else(|| s.split_once('X'))
        .context("screen must look like 1920x1080")?;
    Ok((w.parse()?, h.parse()?))
}

fn repo_root(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    if let Ok(p) = std::env::var("CARGO_MANIFEST_DIR") {
        // crates/gesture-os-daemon → repo root
        let manifest = PathBuf::from(p);
        if let Some(root) = manifest.parent().and_then(|c| c.parent()) {
            return root.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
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

fn install_stop_flag() -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    if let Err(e) = ctrlc::set_handler(move || {
        flag.store(true, Ordering::SeqCst);
    }) {
        warn!("ctrlc handler not installed ({e}); rely on SIGTERM from parent");
    }
    stop
}

fn open_landmarker(
    root: &std::path::Path,
    onnx_model: Option<&PathBuf>,
) -> Result<Box<dyn HandLandmarker>> {
    if let Some(path) = onnx_model {
        match OrtHandLandmarker::load(path) {
            Ok(m) => {
                info!(model = %path.display(), "using ONNX Runtime landmarker");
                return Ok(Box::new(m));
            }
            Err(e) => {
                warn!("ONNX landmarker unavailable ({e}); falling back to MediaPipe Tasks worker");
            }
        }
    }
    let mp = MpProcessLandmarker::spawn_auto(root)
        .with_context(|| {
            format!(
                "MediaPipe landmarker worker failed (need mediapipe Python + {}). \
                 Set GESTURE_MP_PYTHON to a venv with mediapipe.",
                root.join("models/hand_landmarker.task").display()
            )
        })?;
    Ok(Box::new(mp))
}

fn run_live(screen: (i32, i32), arm: bool, camera_index: u32, args: &Args) -> Result<()> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (screen, arm, camera_index, args);
        warn!("live mode requires Linux; running dry-run");
        return run_dry(screen, 30, arm);
    }

    #[cfg(target_os = "linux")]
    {
        use gesture_input::{LinuxPointer, LinuxSystemRouter};

        let root = repo_root(args.root.clone());
        let stop = install_stop_flag();

        info!(
            "voice wake/sleep is deferred — session starts via --arm (default true); \
             no microphone is opened by gesture-os-session"
        );

        let mut pointer = LinuxPointer::open(screen).with_context(|| {
            "open /dev/uinput pointer (need write ACL or input group + udev rule)".to_string()
        })?;
        let mut keys = match LinuxSystemRouter::open() {
            Ok(k) => Some(k),
            Err(e) => {
                warn!("uinput keys unavailable ({e}); pointer-only mode");
                None
            }
        };

        let mut cam = V4lCamera::open(camera_index)
            .with_context(|| format!("open V4L2 camera index {camera_index} (/dev/video{camera_index})"))?;
        let mut landmarker = open_landmarker(&root, args.model.as_ref())?;

        let mut gate = ControlGate::new();
        if arm {
            gate.handle_voice(VoiceCommand::VoiceActivate);
        }
        let mut roles = RoleAssigner::default();
        let mut engine = TwoHandGestureEngine::new(screen, None);
        engine.update_config_dual(0.28, 2.5);

        let (cw, ch) = cam.frame_size();
        info!(
            armed = arm,
            screen = %format!("{}x{}", screen.0, screen.1),
            camera = camera_index,
            capture = %format!("{cw}x{ch}"),
            uinput_keys = keys.is_some(),
            "live session armed — camera + landmarker + uinput"
        );

        let t0 = Instant::now();
        let mut frames: u64 = 0;
        let mut last_log = Instant::now();
        let mut consecutive_misses = 0u32;

        while !stop.load(Ordering::SeqCst) {
            let mut owned = match cam.grab() {
                Ok(f) => f,
                Err(e) => {
                    consecutive_misses += 1;
                    if consecutive_misses == 1 || consecutive_misses % 30 == 0 {
                        warn!("camera grab failed ({e}); retrying");
                    }
                    thread::sleep(Duration::from_millis(30));
                    continue;
                }
            };
            consecutive_misses = 0;
            owned.flip_horizontal_inplace();
            let (fw, fh) = (owned.width as i32, owned.height as i32);
            let view = owned.as_view();

            let mut obs = match landmarker.detect(&view) {
                Ok(o) => o,
                Err(e) => {
                    warn!("landmarker detect failed: {e}");
                    thread::sleep(Duration::from_millis(20));
                    continue;
                }
            };
            apply_selfie_labels(&mut obs);

            let now = t0.elapsed().as_secs_f64();
            let assigned = roles.assign(&obs, (fw, fh));
            let frame_out =
                engine.process(&assigned, now, (fw, fh), gate.state.volume_unlocked);
            let (mouse, system, state) = gate.route(&frame_out);

            if let Err(e) = pointer.execute_mouse(&mouse) {
                warn!("pointer execute: {e}");
            }
            if let Some(k) = keys.as_mut() {
                k.adopt_volume_baseline(state.volume_baseline);
                if let Err(e) = k.execute_system(&system) {
                    warn!("keys execute: {e}");
                }
                if let Some(b) = k.volume_baseline() {
                    gate.state.volume_baseline = Some(b);
                }
            }

            frames += 1;
            if frames == 1 || last_log.elapsed() >= Duration::from_secs(5) {
                info!(
                    frames,
                    hands = obs.len(),
                    armed = state.armed,
                    mouse = mouse.len(),
                    system = system.len(),
                    "live tick"
                );
                last_log = Instant::now();
            }
        }

        let release = engine.release();
        let _ = pointer.execute_mouse(&release);
        let _ = pointer.release_all();
        if let Some(k) = keys.as_mut() {
            let _ = k.release_held();
        }
        info!(frames, "live session stopped");
        Ok(())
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
    let screen = parse_screen(&args.screen)?;
    info!(?args, "gesture-os-session starting");
    if args.dry_run || std::env::var_os("GESTURE_DRY_RUN").is_some() {
        run_dry(screen, args.dry_frames, args.arm)
    } else {
        if cfg!(not(feature = "camera")) {
            bail!("live path needs `--features camera` (default); or pass --dry-run");
        }
        run_live(screen, args.arm, args.camera, &args)
    }
}
