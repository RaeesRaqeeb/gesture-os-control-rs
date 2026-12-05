//! Headless gesture session — Python `headless_session.py` parity.
//!
//! Live path (Linux desktop): V4L2 camera → YOLO26/ORT landmarker (default) or
//! MediaPipe Tasks worker → gesture-engine → `/dev/uinput`. Use `--dry-run` for
//! synthetic CI smoke.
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
    topology::NUM_LANDMARKS, ActionType, ControlGate, HandLabel, HandObservation, RoleAssigner,
    TwoHandGestureEngine, VoiceCommand,
};
use gesture_infer::{
    apply_selfie_labels, CameraCapture, HandLandmarker, HybridLandmarker, InferBackend,
    MpProcessLandmarker, OrtHandLandmarker, V4lCamera,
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

    /// ONNX model path for `GESTURE_INFER=ort` (default: `models/yolo26_hand_pose_fp16.onnx`).
    #[arg(long, env = "GESTURE_MODEL")]
    model: Option<PathBuf>,

    /// Landmarker: `ort` (YOLO, default), `mediapipe`, or `hybrid` (YOLO cursor + MP left/OK).
    #[arg(long, env = "GESTURE_INFER", default_value = "ort")]
    infer: String,

    /// Repo root for locating `scripts/` + `models/`.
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

fn resolve_onnx_model(
    root: &std::path::Path,
    explicit: Option<&PathBuf>,
    backend: InferBackend,
) -> PathBuf {
    if let Some(p) = explicit {
        let candidates = [
            p.clone(),
            root.join(p),
            // Common typo: persona → personal
            PathBuf::from(p.to_string_lossy().replace("persona_", "personal_")),
            root.join(p.to_string_lossy().replace("persona_", "personal_")),
        ];
        for c in candidates {
            if c.is_file() {
                if c.as_path() != p.as_path() {
                    warn!(
                        requested = %p.display(),
                        using = %c.display(),
                        "GESTURE_MODEL path missing or typo-corrected; using existing file"
                    );
                }
                return c;
            }
        }
        warn!(
            requested = %p.display(),
            "GESTURE_MODEL not found — ignoring and picking a model under models/"
        );
    }
    // GESTURE_YOLO_IMGSZ=320|416|640 — hybrid defaults to 320 (MP covers left tips).
    let default_sz = if matches!(backend, InferBackend::Hybrid) {
        "320"
    } else {
        "416"
    };
    let prefer = std::env::var("GESTURE_YOLO_IMGSZ").unwrap_or_else(|_| default_sz.into());
    // Prefer personal / 4k+ fine-tunes when present; stock poptoz weights last.
    // Weight files are gitignored — download or fine-tune locally (models/README.md).
    let ordered: Vec<&str> = match prefer.trim() {
        "320" => vec![
            "models/yolo26_hand_pose_320_4k+_data.onnx",
            "models/yolo26_hand_pose_personal_320.onnx",
            "models/yolo26_hand_pose_320.onnx",
            "models/yolo26_hand_pose_416_4k+_data.onnx",
            "models/yolo26_hand_pose_personal_416.onnx",
            "models/best.onnx",
            "models/yolo26_hand_pose_416.onnx",
            "models/yolo26_hand_pose_fp16.onnx",
        ],
        "640" => vec![
            "models/yolo26_hand_pose_fp16.onnx",
            "models/yolo26_hand_pose_fp32.onnx",
            "models/best.onnx",
            "models/yolo26_hand_pose_416_4k+_data.onnx",
            "models/yolo26_hand_pose_416.onnx",
            "models/yolo26_hand_pose_320.onnx",
        ],
        _ => vec![
            // Default 416: personal 4k+ fine-tune → aliases → stock.
            "models/best.onnx",
            "models/best_4k+_data.onnx",
            "models/yolo26_hand_pose_416_4k+_data.onnx",
            "models/yolo26_hand_pose_personal_416.onnx",
            "models/yolo26_hand_pose_416.onnx",
            "models/yolo26_hand_pose_320_4k+_data.onnx",
            "models/yolo26_hand_pose_personal_320.onnx",
            "models/yolo26_hand_pose_320.onnx",
            "models/yolo26_hand_pose_fp16.onnx",
        ],
    };
    for name in ordered {
        let p = root.join(name);
        if p.is_file() {
            return p;
        }
    }
    root.join("models/yolo26_hand_pose_416.onnx")
}

fn parse_infer_backend(s: &str) -> InferBackend {
    match s.to_ascii_lowercase().as_str() {
        "mediapipe" | "mp" | "python" => InferBackend::MediaPipe,
        "hybrid" | "both" | "yolo+mp" | "yolo_mp" => InferBackend::Hybrid,
        _ => InferBackend::Ort,
    }
}

fn open_mediapipe(root: &std::path::Path) -> Result<MpProcessLandmarker> {
    MpProcessLandmarker::spawn_auto(root).with_context(|| {
        format!(
            "MediaPipe landmarker worker failed (need mediapipe Python + {}). \
             Set GESTURE_MP_PYTHON to a venv with mediapipe, or use GESTURE_INFER=ort.",
            root.join("models/hand_landmarker.task").display()
        )
    })
}

fn open_landmarker(
    root: &std::path::Path,
    onnx_model: Option<&PathBuf>,
    prefer: InferBackend,
) -> Result<Box<dyn HandLandmarker>> {
    match prefer {
        InferBackend::Ort => {
            let path = resolve_onnx_model(root, onnx_model, prefer);
            match OrtHandLandmarker::load(&path) {
                Ok(m) => {
                    info!(model = %path.display(), backend = "ort", "using YOLO26 ONNX Runtime landmarker");
                    Ok(Box::new(m))
                }
                Err(e) => {
                    warn!(
                        "ORT/YOLO landmarker unavailable ({e}); falling back to MediaPipe Tasks worker"
                    );
                    Ok(Box::new(open_mediapipe(root)?))
                }
            }
        }
        InferBackend::MediaPipe => {
            info!(backend = "mediapipe", "using MediaPipe Tasks Python worker");
            Ok(Box::new(open_mediapipe(root)?))
        }
        InferBackend::Hybrid => {
            let path = resolve_onnx_model(root, onnx_model, prefer);
            let ort = OrtHandLandmarker::load(&path).with_context(|| {
                format!(
                    "hybrid needs YOLO ONNX at {} (or set GESTURE_MODEL)",
                    path.display()
                )
            })?;
            let mp = open_mediapipe(root)?;
            info!(
                model = %path.display(),
                backend = "hybrid",
                "using YOLO palm (cursor) + MediaPipe landmarks (all gestures)"
            );
            Ok(Box::new(HybridLandmarker::new(ort, mp)))
        }
    }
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
        let backend = parse_infer_backend(&args.infer);
        let mut landmarker = open_landmarker(&root, args.model.as_ref(), backend)?;

        let mut gate = ControlGate::new();
        if arm {
            gate.handle_voice(VoiceCommand::VoiceActivate);
        }
        // YOLO box conf often sits ~0.3–0.6; MediaPipe-tuned 0.5 rejected many hands
        // (logs showed labels=["left"] with roles_left=false → no OK / system gestures).
        // ORT often invents a weak second hand (~0.25–0.35) when only one hand is up.
        // 0.25 let those ghosts become "left" and fire OK/launcher.
        let role_min = std::env::var("GESTURE_ROLE_MIN_SCORE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(if matches!(backend, InferBackend::MediaPipe) {
                0.5
            } else {
                0.45
            });
        // MediaPipe: keep a small inside margin. ORT/YOLO: 0 — any tip near the
        // bottom/side of 640×480 was rejected=1 (margin 0.5% ≈ 3px) and killed OK.
        let edge = if matches!(backend, InferBackend::MediaPipe) {
            0.02
        } else {
            0.0
        };
        let mut roles = RoleAssigner::new(role_min, edge, 3);
        let mut engine = TwoHandGestureEngine::new(screen, None);
        // Smaller ROI margin ⇒ less arm travel to reach screen edges.
        // Was 0.28 (only centre ~44% of frame); default 0.10 (~80% usable).
        // Pre-GPU Dual default was 0.28 (absolute palm→screen). Env can tighten.
        let roi_margin = std::env::var("GESTURE_ROI_MARGIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.28_f64)
            .clamp(0.0, 0.40);
        let hold_default = if matches!(backend, InferBackend::Ort) {
            0.35
        } else {
            2.5
        };
        engine.update_config_dual(roi_margin, hold_default);
        let pointer_gain = std::env::var("GESTURE_POINTER_GAIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1.0_f64) // linear mapping like pre-GPU (no pointer_gain yet)
            .clamp(0.5, 3.0);
        engine.config.pointer_gain = pointer_gain;
        info!(
            roi_margin,
            pointer_gain,
            "pointer mapping (lower margin / higher gain = less hand travel)"
        );
        if matches!(backend, InferBackend::Ort) {
            // Require thumb+index nearly touching. 0.40 fired mid-approach
            // (logs: click ~0.41 while true contact ~0.18–0.27). Override:
            //   GESTURE_PINCH_THRESHOLD=0.22  (stricter) or 0.35 (looser)
            let pinch = std::env::var("GESTURE_PINCH_THRESHOLD")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.28);
            engine.config.pinch_threshold = pinch;
            // 2.5s hold made drag-select feel broken; YOLO needs a short clutch.
            engine.config.hold_time = std::env::var("GESTURE_HOLD_TIME")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.35);
            engine.set_finger_hysteresis(1.12, 1.00, 1.00, 0.88);
            engine.config.frame_edge_margin = 0.002;
            engine.set_yolo_pinch_quirk(true);
            info!(
                pinch_threshold = pinch,
                hold_time = engine.config.hold_time,
                role_min_score = role_min,
                left_action_min_score = std::env::var("GESTURE_LEFT_ACTION_MIN_SCORE")
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.55),
                yolo_pinch_quirk = true,
                "YOLO/ORT pinch requires near tip-touch; weak ghost left hands are ignored for OK/launcher"
            );
        } else if matches!(backend, InferBackend::Hybrid) {
            // Hybrid: MediaPipe owns all gesture landmarks; YOLO only moves the palm.
            engine.config.frame_edge_margin = 0.002;
            info!(
                role_min_score = role_min,
                "hybrid: MediaPipe landmarks for ops, YOLO palm for cursor"
            );
        }

        let (cw, ch) = cam.frame_size();
        info!(
            armed = arm,
            screen = %format!("{}x{}", screen.0, screen.1),
            camera = camera_index,
            capture = %format!("{cw}x{ch}"),
            infer = %args.infer,
            uinput_keys = keys.is_some(),
            "live session armed — camera + landmarker + uinput"
        );

        let t0 = Instant::now();
        let mut frames: u64 = 0;
        let mut last_log = Instant::now();
        let mut frames_since_log: u64 = 0;
        let mut consecutive_misses = 0u32;
        // Stage timing accumulators (ms) for the window between live ticks.
        let mut sum_grab_ms = 0.0_f64;
        let mut sum_detect_ms = 0.0_f64;
        let mut sum_engine_ms = 0.0_f64;
        let mut sum_uinput_ms = 0.0_f64;
        let mut sum_clicks = 0_u32;
        let mut sum_right_clicks = 0_u32;
        let mut sum_sys = 0_u32;

        info!(
            "latency breakdown: watch live-tick fields ms_grab / ms_detect / ms_engine / ms_uinput \
             (averages over the last ~5s). Cursor lag ≈ 1000/fps ms; if ms_detect dominates, the \
             landmarker is the bottleneck (not camera quality or RAM by itself)."
        );

        while !stop.load(Ordering::SeqCst) {
            let t_grab = Instant::now();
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
            let grab_ms = t_grab.elapsed().as_secs_f64() * 1000.0;
            let (fw, fh) = (owned.width as i32, owned.height as i32);
            let view = owned.as_view();

            let t_detect = Instant::now();
            let mut obs = match landmarker.detect(&view) {
                Ok(o) => o,
                Err(e) => {
                    warn!("landmarker detect failed: {e}");
                    thread::sleep(Duration::from_millis(20));
                    continue;
                }
            };
            let infer_tag = landmarker.debug_tag();
            apply_selfie_labels(&mut obs);
            let detect_ms = t_detect.elapsed().as_secs_f64() * 1000.0;

            let t_engine = Instant::now();
            let now = t0.elapsed().as_secs_f64();
            let assigned = roles.assign(&obs, (fw, fh));
            let frame_out =
                engine.process(&assigned, now, (fw, fh), gate.state.volume_unlocked);
            let (left_pose, right_pose) = engine.pose_debug();
            let (mouse, system, state) = gate.route(&frame_out);
            let engine_ms = t_engine.elapsed().as_secs_f64() * 1000.0;

            let t_uinput = Instant::now();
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
            let uinput_ms = t_uinput.elapsed().as_secs_f64() * 1000.0;

            sum_grab_ms += grab_ms;
            sum_detect_ms += detect_ms;
            sum_engine_ms += engine_ms;
            sum_uinput_ms += uinput_ms;
            for a in &mouse {
                match a.type_ {
                    ActionType::Click | ActionType::DoubleClick => sum_clicks += 1,
                    ActionType::RightClick => sum_right_clicks += 1,
                    _ => {}
                }
            }
            sum_sys += system.len() as u32;

            frames += 1;
            frames_since_log += 1;
            if frames == 1 || last_log.elapsed() >= Duration::from_secs(5) {
                let elapsed = last_log.elapsed().as_secs_f64().max(1e-3);
                let n = frames_since_log.max(1) as f64;
                let fps = if frames == 1 {
                    0.0
                } else {
                    frames_since_log as f64 / elapsed
                };
                let labels: Vec<&str> = obs.iter().map(|h| h.label.as_str()).collect();
                let scores: Vec<String> = obs
                    .iter()
                    .map(|h| format!("{:.2}", h.score))
                    .collect();
                let rejected = assigned.rejected.len();
                let pinch_i = frame_out
                    .debug_state
                    .get("pinch_index")
                    .cloned()
                    .unwrap_or_else(|| "-".into());
                let pinch_m = frame_out
                    .debug_state
                    .get("pinch_middle")
                    .cloned()
                    .unwrap_or_else(|| "-".into());
                let fingers = frame_out
                    .debug_state
                    .get("fingers")
                    .or_else(|| frame_out.debug_state.get("left_fingers"))
                    .cloned()
                    .unwrap_or_else(|| "-".into());
                let left_pinch = frame_out
                    .debug_state
                    .get("left_pinch_index")
                    .cloned()
                    .unwrap_or_else(|| "-".into());
                info!(
                    frames,
                    hands = obs.len(),
                    ?labels,
                    ?scores,
                    roles_left = assigned.left.is_some(),
                    roles_right = assigned.right.is_some(),
                    rejected,
                    infer_tag = %infer_tag,
                    left_pose = %left_pose,
                    right_pose = %right_pose,
                    in_box = frame_out.in_box,
                    pinch_index = %pinch_i,
                    pinch_middle = %pinch_m,
                    left_pinch = %left_pinch,
                    fingers = %fingers,
                    armed = state.armed,
                    mouse = mouse.len(),
                    system = system.len(),
                    clicks_5s = sum_clicks,
                    right_clicks_5s = sum_right_clicks,
                    system_5s = sum_sys,
                    fps = format!("{fps:.1}"),
                    ms_grab = format!("{:.1}", sum_grab_ms / n),
                    ms_detect = format!("{:.1}", sum_detect_ms / n),
                    ms_engine = format!("{:.1}", sum_engine_ms / n),
                    ms_uinput = format!("{:.1}", sum_uinput_ms / n),
                    ms_frame = format!(
                        "{:.1}",
                        (sum_grab_ms + sum_detect_ms + sum_engine_ms + sum_uinput_ms) / n
                    ),
                    "live tick"
                );
                last_log = Instant::now();
                frames_since_log = 0;
                sum_grab_ms = 0.0;
                sum_detect_ms = 0.0;
                sum_engine_ms = 0.0;
                sum_uinput_ms = 0.0;
                sum_clicks = 0;
                sum_right_clicks = 0;
                sum_sys = 0;
            }
        }

        let release = engine.release();
        let _ = pointer.execute_mouse(&release);
        let _ = pointer.release_all();
        if let Some(k) = keys.as_mut() {
            let _ = k.release_held();
        }
        let total_s = t0.elapsed().as_secs_f64().max(1e-3);
        info!(
            frames,
            avg_fps = format!("{:.1}", frames as f64 / total_s),
            "live session stopped"
        );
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
