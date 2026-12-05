//! Layered debug probe: model landmarks → engine poses → optional uinput smoke.
//!
//! ```text
//! gesture-probe image IMG...     # A+B: detect + classify + overlay PNG + timings
//! gesture-probe smoke-uinput     # C: OS inject timings (no camera/model)
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use gesture_engine::{
    topology::NUM_LANDMARKS, Action, ControlGate, RoleAssigner, SystemAction, SystemActionType,
    TwoHandGestureEngine, VoiceCommand,
};
use gesture_infer::{apply_selfie_labels, HandLandmarker, OrtHandLandmarker, RgbFrame};
use gesture_input::{LinuxPointer, LinuxSystemRouter, MockInput, PointerBackend, SystemBackend};
use tracing::info;

/// MediaPipe-style skeleton edges (index pairs).
const HAND_EDGES: &[(usize, usize)] = &[
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
];

#[derive(Parser, Debug)]
#[command(name = "gesture-probe")]
#[command(about = "Isolate model / engine / OS timings for Gesture OS Control")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Layer A+B: still image(s) → YOLO landmarks → engine poses + overlay PNG.
    Image {
        /// Image paths (.jpg/.png) or a directory of images.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// ONNX model (default: GESTURE_MODEL or models/best.onnx).
        #[arg(long, env = "GESTURE_MODEL")]
        model: Option<PathBuf>,
        /// Write overlays + summary.json here (default: probe-out/).
        #[arg(long, default_value = "probe-out")]
        out_dir: PathBuf,
        /// Apply selfie handedness swap (match live session).
        #[arg(long, default_value_t = true)]
        selfie: bool,
        /// Screen size for engine mapping (WxH).
        #[arg(long, default_value = "1920x1080")]
        screen: String,
        /// Warmup detect runs before timing (ORT init).
        #[arg(long, default_value_t = 2)]
        warmup: u32,
    },
    /// Layer C: inject mouse/system actions via uinput and print timings.
    SmokeUinput {
        #[arg(long, default_value = "1920x1080")]
        screen: String,
        /// Also fire AppSwitch key combo (moves focus — use carefully).
        #[arg(long, default_value_t = false)]
        system: bool,
    },
    /// Layer B only: synthetic open right hand through engine (no model).
    EngineSynthetic {
        #[arg(long, default_value = "1920x1080")]
        screen: String,
        #[arg(long, default_value_t = 100)]
        frames: u32,
    },
}

fn parse_screen(s: &str) -> Result<(i32, i32)> {
    let (w, h) = s
        .split_once('x')
        .ok_or_else(|| anyhow::anyhow!("screen must be WxH"))?;
    Ok((w.parse()?, h.parse()?))
}

fn resolve_model(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p);
    }
    for cand in [
        "models/best.onnx",
        "models/yolo26_hand_pose_personal_416.onnx",
        "models/yolo26_hand_pose_416.onnx",
        "models/yolo26_hand_pose_fp16.onnx",
    ] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return Ok(p);
        }
    }
    bail!("no model found — pass --model or set GESTURE_MODEL");
}

fn collect_images(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for p in inputs {
        if p.is_dir() {
            let mut kids: Vec<_> = fs::read_dir(p)?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|q| {
                    matches!(
                        q.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
                        Some("jpg" | "jpeg" | "png" | "webp" | "bmp")
                    )
                })
                .collect();
            kids.sort();
            out.extend(kids);
        } else if p.is_file() {
            out.push(p.clone());
        } else {
            bail!("not found: {}", p.display());
        }
    }
    if out.is_empty() {
        bail!("no images found");
    }
    Ok(out)
}

fn load_rgb(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let img = image::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    Ok((w, h, img.into_raw()))
}

fn put_pixel(buf: &mut [u8], w: u32, h: u32, x: i32, y: i32, rgb: [u8; 3]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let i = ((y as u32 * w + x as u32) * 3) as usize;
    buf[i] = rgb[0];
    buf[i + 1] = rgb[1];
    buf[i + 2] = rgb[2];
}

fn draw_disk(buf: &mut [u8], w: u32, h: u32, cx: i32, cy: i32, r: i32, rgb: [u8; 3]) {
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                put_pixel(buf, w, h, cx + dx, cy + dy, rgb);
            }
        }
    }
}

fn draw_line(buf: &mut [u8], w: u32, h: u32, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;
    loop {
        put_pixel(buf, w, h, x, y, rgb);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn draw_hand(buf: &mut [u8], w: u32, h: u32, lm: &[[f64; 2]; NUM_LANDMARKS], left: bool) {
    let bone = if left {
        [80, 200, 255]
    } else {
        [255, 180, 60]
    };
    let tip = if left {
        [40, 255, 120]
    } else {
        [255, 80, 80]
    };
    for &(a, b) in HAND_EDGES {
        draw_line(
            buf,
            w,
            h,
            lm[a][0] as i32,
            lm[a][1] as i32,
            lm[b][0] as i32,
            lm[b][1] as i32,
            bone,
        );
    }
    for (i, p) in lm.iter().enumerate() {
        let r = if matches!(i, 4 | 8 | 12 | 16 | 20) {
            4
        } else {
            2
        };
        let c = if matches!(i, 4 | 8 | 12 | 16 | 20) {
            tip
        } else {
            bone
        };
        draw_disk(buf, w, h, p[0] as i32, p[1] as i32, r, c);
    }
}

fn run_image(args: Args) -> Result<()> {
    let Cmd::Image {
        inputs,
        model,
        out_dir,
        selfie,
        screen,
        warmup,
    } = args.cmd
    else {
        unreachable!()
    };
    let model = resolve_model(model)?;
    let screen = parse_screen(&screen)?;
    let images = collect_images(&inputs)?;
    fs::create_dir_all(&out_dir)?;

    info!(model = %model.display(), n = images.len(), "loading ORT landmarker");
    let mut landmarker = OrtHandLandmarker::load(&model)
        .map_err(|e| anyhow::anyhow!("ORT load: {e}"))?;

    let mut roles = RoleAssigner::new(0.25, 0.0, 3);
    let mut engine = TwoHandGestureEngine::new(screen, None);
    engine.update_config_dual(0.28, 2.5);
    engine.config.pinch_threshold = 0.40;
    engine.config.hold_time = 0.35;
    engine.set_yolo_pinch_quirk(true);
    engine.set_finger_hysteresis(1.12, 1.00, 1.00, 0.88);

    // Warmup on first image
    if let Some(first) = images.first() {
        let (w, h, rgb) = load_rgb(first)?;
        let frame = RgbFrame {
            width: w,
            height: h,
            data: &rgb,
        };
        for _ in 0..warmup {
            let _ = landmarker.detect(&frame);
        }
    }

    let mut summary = Vec::new();
    let mut t = 0.0_f64;

    for (idx, path) in images.iter().enumerate() {
        let (w, h, mut rgb) = load_rgb(path)?;
        let frame = RgbFrame {
            width: w,
            height: h,
            data: &rgb,
        };

        let t0 = Instant::now();
        let mut obs = landmarker
            .detect(&frame)
            .map_err(|e| anyhow::anyhow!("detect {}: {e}", path.display()))?;
        let ms_detect = t0.elapsed().as_secs_f64() * 1000.0;
        if selfie {
            apply_selfie_labels(&mut obs);
        }

        let t1 = Instant::now();
        let assigned = roles.assign(&obs, (w as i32, h as i32));
        let frame_out = engine.process(&assigned, t, (w as i32, h as i32), false);
        let ms_engine = t1.elapsed().as_secs_f64() * 1000.0;
        t += 0.05;

        for hand in &obs {
            draw_hand(
                &mut rgb,
                w,
                h,
                &hand.landmarks_px,
                matches!(hand.label, gesture_engine::HandLabel::Left),
            );
        }

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("frame");
        let out_png = out_dir.join(format!("{stem}_overlay.png"));
        image::save_buffer(
            &out_png,
            &rgb,
            w,
            h,
            image::ColorType::Rgb8,
        )
        .with_context(|| format!("write {}", out_png.display()))?;

        let left_pose = frame_out
            .debug_state
            .get("left_pose")
            .cloned()
            .unwrap_or_else(|| "-".into());
        let right_pose = frame_out
            .debug_state
            .get("right_pose")
            .cloned()
            .unwrap_or_else(|| "-".into());
        let pinch_i = frame_out
            .debug_state
            .get("pinch_index")
            .cloned()
            .unwrap_or_else(|| "-".into());
        let left_pinch = frame_out
            .debug_state
            .get("left_pinch_index")
            .cloned()
            .unwrap_or_else(|| "-".into());

        let labels: Vec<_> = obs.iter().map(|o| o.label.as_str().to_string()).collect();
        let scores: Vec<_> = obs
            .iter()
            .map(|o| format!("{:.2}", o.score))
            .collect();

        println!(
            "[{}/{}] {} hands={} labels={:?} scores={:?} rejected={} left_pose={} right_pose={} \
             left_pinch={} pinch_index={} ms_detect={:.1} ms_engine={:.2} → {}",
            idx + 1,
            images.len(),
            path.display(),
            obs.len(),
            labels,
            scores,
            assigned.rejected.len(),
            left_pose,
            right_pose,
            left_pinch,
            pinch_i,
            ms_detect,
            ms_engine,
            out_png.display()
        );

        summary.push(serde_json::json!({
            "image": path.display().to_string(),
            "overlay": out_png.display().to_string(),
            "hands": obs.len(),
            "labels": labels,
            "scores": scores,
            "rejected": assigned.rejected.len(),
            "left_pose": left_pose,
            "right_pose": right_pose,
            "left_pinch": left_pinch,
            "pinch_index": pinch_i,
            "ms_detect": (ms_detect * 10.0).round() / 10.0,
            "ms_engine": (ms_engine * 100.0).round() / 100.0,
            "mouse_actions": frame_out.mouse_actions.len(),
            "system_actions": frame_out.system_actions.len(),
        }));
    }

    let summary_path = out_dir.join("summary.json");
    fs::write(
        &summary_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "model": model.display().to_string(),
            "screen": format!("{}x{}", screen.0, screen.1),
            "selfie": selfie,
            "frames": summary,
        }))?,
    )?;
    println!("wrote {}", summary_path.display());
    Ok(())
}

fn run_smoke_uinput(screen: (i32, i32), do_system: bool) -> Result<()> {
    let mut pointer = LinuxPointer::open(screen).context("open pointer uinput")?;
    let mut system = if do_system {
        Some(LinuxSystemRouter::open().context("open system uinput")?)
    } else {
        None
    };

    let cx = screen.0 / 2;
    let cy = screen.1 / 2;
    let cases: Vec<(&str, Vec<Action>)> = vec![
        ("move", vec![Action::move_to(cx, cy)]),
        ("click", vec![Action::click(cx, cy)]),
        ("right_click", vec![Action::right_click(cx + 40, cy)]),
        (
            "drag_select_sim",
            vec![
                Action::mouse_down(cx - 80, cy),
                Action::move_to(cx + 80, cy),
                Action::mouse_up(cx + 80, cy),
            ],
        ),
    ];

    println!("uinput smoke (pointer) screen={}x{}", screen.0, screen.1);
    for (name, actions) in cases {
        let t0 = Instant::now();
        pointer.execute_mouse(&actions)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("  {name:16} ms_uinput={ms:.2} n_actions={}", actions.len());
        std::thread::sleep(std::time::Duration::from_millis(120));
    }
    pointer.release_all()?;

    if let Some(ref mut sys) = system {
        let sys_cases = [
            ("toggle_launcher", SystemActionType::ToggleLauncher),
            ("app_switch", SystemActionType::AppSwitch),
            ("app_switch_end", SystemActionType::AppSwitchEnd),
            ("tab_prev", SystemActionType::TabPrev),
        ];
        println!("uinput smoke (system keys)");
        for (name, ty) in sys_cases {
            let actions = [SystemAction::new(ty)];
            let t0 = Instant::now();
            sys.execute_system(&actions)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("  {name:16} ms_uinput={ms:.2}");
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        sys.release_held()?;
    } else {
        println!("(skip system keys — pass --system to enable)");
    }
    Ok(())
}

fn run_engine_synthetic(screen: (i32, i32), frames: u32) -> Result<()> {
    let mut roles = RoleAssigner::new(0.25, 0.0, 3);
    let mut engine = TwoHandGestureEngine::new(screen, None);
    engine.update_config_dual(0.28, 2.5);
    engine.config.hold_time = 0.35;
    engine.config.frame_edge_margin = 0.002;
    engine.set_yolo_pinch_quirk(true);
    let mut gate = ControlGate::new();
    gate.handle_voice(VoiceCommand::VoiceActivate);
    let mut input = MockInput::default();

    // Open right hand synthetic (same as session dry-run).
    let mut norm = [[0.0; 3]; NUM_LANDMARKS];
    let mut px = [[0.0; 2]; NUM_LANDMARKS];
    let cx = 900.0;
    let cy = 360.0;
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
    for i in 0..NUM_LANDMARKS {
        norm[i] = [px[i][0] / 1280.0, px[i][1] / 720.0, 1.0];
    }
    let obs = gesture_engine::HandObservation {
        label: gesture_engine::HandLabel::Right,
        score: 0.95,
        landmarks_norm: norm,
        landmarks_px: px,
    };

    let mut sum_ms = 0.0;
    let t0wall = Instant::now();
    for i in 0..frames {
        let now = i as f64 * 0.05;
        let t0 = Instant::now();
        let assigned = roles.assign(std::slice::from_ref(&obs), (1280, 720));
        let frame_out = engine.process(&assigned, now, (1280, 720), false);
        let (mouse, system, _) = gate.route(&frame_out);
        input.execute_mouse(&mouse)?;
        input.execute_system(&system)?;
        sum_ms += t0.elapsed().as_secs_f64() * 1000.0;
        if i == 0 {
            println!(
                "frame0 right_pose={} mouse={} system={} overlay={:?}",
                frame_out.debug_state.get("right_pose").unwrap_or(&"-".into()),
                mouse.len(),
                system.len(),
                frame_out.overlay_state
            );
        }
    }
    let wall = t0wall.elapsed().as_secs_f64() * 1000.0;
    println!(
        "engine_synthetic frames={frames} ms_engine_avg={:.3} wall_ms={:.1} (no model, mock input)",
        sum_ms / frames as f64,
        wall
    );
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let args = Args::parse();
    match args.cmd {
        Cmd::Image { .. } => run_image(args),
        Cmd::SmokeUinput { screen, system } => {
            run_smoke_uinput(parse_screen(&screen)?, system)
        }
        Cmd::EngineSynthetic { screen, frames } => {
            run_engine_synthetic(parse_screen(&screen)?, frames)
        }
    }
}
