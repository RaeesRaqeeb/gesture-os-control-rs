//! MediaPipe Tasks landmarker via a long-lived Python worker process.
//!
//! Uses `models/hand_landmarker.task` (same asset as the Python lab). Requires a
//! Python with `mediapipe` installed (`GESTURE_MP_PYTHON`).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

use gesture_engine::{topology::NUM_LANDMARKS, HandLabel, HandObservation};
use serde::Deserialize;
use tracing::{info, warn};

use crate::{HandLandmarker, InferError, RgbFrame};

#[derive(Debug, Deserialize)]
struct WorkerHand {
    label: String,
    score: f64,
    norm: Vec<[f64; 3]>,
    px: Vec<[f64; 2]>,
}

#[derive(Debug, Deserialize)]
struct WorkerMsg {
    #[serde(default)]
    hands: Vec<WorkerHand>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    ready: Option<bool>,
}

pub struct MpProcessLandmarker {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: ChildStdout,
}

impl MpProcessLandmarker {
    pub fn spawn(
        worker_script: impl AsRef<Path>,
        model_task: impl AsRef<Path>,
        python: impl AsRef<Path>,
    ) -> Result<Self, InferError> {
        let worker = worker_script.as_ref();
        let model = model_task.as_ref();
        let py = python.as_ref();
        if !worker.is_file() {
            return Err(InferError::Unavailable(format!(
                "worker script missing: {}",
                worker.display()
            )));
        }
        if !model.is_file() {
            return Err(InferError::Unavailable(format!(
                "MediaPipe .task model missing: {}",
                model.display()
            )));
        }
        if !py.exists() {
            return Err(InferError::Unavailable(format!(
                "Python interpreter missing: {} (set GESTURE_MP_PYTHON)",
                py.display()
            )));
        }

        let mut child = Command::new(py)
            .arg(worker)
            .env("GESTURE_MODEL_TASK", model)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| InferError::Unavailable(format!("spawn mp worker: {e}")))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| InferError::Unavailable("worker stdin missing".into()))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| InferError::Unavailable("worker stdout missing".into()))?;

        // Wait for ready banner (with a soft timeout via blocking read).
        let ready = read_msg(&mut stdout)?;
        if ready.error.is_some() {
            let _ = child.kill();
            return Err(InferError::Model(ready.error.unwrap_or_default()));
        }
        if ready.ready != Some(true) && ready.hands.is_empty() && ready.error.is_none() {
            warn!("mp worker ready banner unexpected; continuing");
        } else {
            info!(model = %model.display(), "MediaPipe Tasks landmarker worker ready");
        }

        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout,
        })
    }

    /// Resolve common local paths for the worker + model + Python.
    pub fn spawn_auto(repo_root: impl AsRef<Path>) -> Result<Self, InferError> {
        let root = repo_root.as_ref();
        let worker = root.join("scripts/mp_landmarker_worker.py");
        let model = std::env::var_os("GESTURE_MODEL_TASK")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("models/hand_landmarker.task"));
        let python = resolve_mp_python();
        Self::spawn(worker, model, python)
    }
}

fn resolve_mp_python() -> PathBuf {
    if let Some(p) = std::env::var_os("GESTURE_MP_PYTHON") {
        return PathBuf::from(p);
    }
    // Lab venv used for the Python Gesture OS Control app on this laptop.
    let lab = PathBuf::from("/home/raqeeb/Mouse controller/.venv/bin/python");
    if lab.is_file() {
        return lab;
    }
    PathBuf::from("python3")
}

fn read_exact(r: &mut impl Read, n: usize) -> Result<Vec<u8>, InferError> {
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)
        .map_err(|e| InferError::Model(format!("worker read: {e}")))?;
    Ok(buf)
}

fn read_msg(stdout: &mut ChildStdout) -> Result<WorkerMsg, InferError> {
    let magic = read_exact(stdout, 4)?;
    if magic != b"HAND" {
        return Err(InferError::Model(format!(
            "bad worker magic: {:?}",
            String::from_utf8_lossy(&magic)
        )));
    }
    let len_bytes = read_exact(stdout, 4)?;
    let len = u32::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
    if len > 8 * 1024 * 1024 {
        return Err(InferError::Model(format!("worker JSON too large: {len}")));
    }
    let payload = read_exact(stdout, len)?;
    serde_json::from_slice(&payload).map_err(|e| InferError::Model(format!("worker JSON: {e}")))
}

fn to_observation(h: &WorkerHand) -> Option<HandObservation> {
    let label = match h.label.to_ascii_lowercase().as_str() {
        "left" => HandLabel::Left,
        "right" => HandLabel::Right,
        _ => return None,
    };
    if h.norm.len() < NUM_LANDMARKS || h.px.len() < NUM_LANDMARKS {
        return None;
    }
    let mut norm = [[0.0; 3]; NUM_LANDMARKS];
    let mut px = [[0.0; 2]; NUM_LANDMARKS];
    for i in 0..NUM_LANDMARKS {
        norm[i] = h.norm[i];
        px[i] = h.px[i];
    }
    Some(HandObservation {
        label,
        score: h.score,
        landmarks_norm: norm,
        landmarks_px: px,
    })
}

impl HandLandmarker for MpProcessLandmarker {
    fn detect(&mut self, frame: &RgbFrame<'_>) -> Result<Vec<HandObservation>, InferError> {
        let w = frame.width;
        let h = frame.height;
        let nbytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| InferError::Model("frame size overflow".into()))?;
        if frame.data.len() < nbytes {
            return Err(InferError::Model("RGB buffer too small".into()));
        }

        let mut header = [0u8; 16];
        header[0..4].copy_from_slice(b"FRAM");
        header[4..8].copy_from_slice(&w.to_le_bytes());
        header[8..12].copy_from_slice(&h.to_le_bytes());
        header[12..16].copy_from_slice(&(nbytes as u32).to_le_bytes());
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| InferError::Unavailable("worker stdin closed".into()))?;
        stdin
            .write_all(&header)
            .and_then(|_| stdin.write_all(&frame.data[..nbytes]))
            .and_then(|_| stdin.flush())
            .map_err(|e| InferError::Model(format!("worker write: {e}")))?;

        let msg = read_msg(&mut self.stdout)?;
        if let Some(err) = msg.error {
            return Err(InferError::Model(err));
        }
        Ok(msg.hands.iter().filter_map(to_observation).collect())
    }
}

impl Drop for MpProcessLandmarker {
    fn drop(&mut self) {
        // Drop stdin first so the worker sees EOF, then reap.
        self.stdin.take();
        std::thread::sleep(Duration::from_millis(80));
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
