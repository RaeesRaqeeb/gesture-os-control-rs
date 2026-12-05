//! Live mic wake/sleep via a Python Vosk worker (`scripts/vosk_voice_worker.py`).

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::Duration;

use gesture_engine::VoiceCommand;
use serde::Deserialize;
use tracing::{info, warn};

use crate::{parse_voice_command, VoiceListener};

#[derive(Debug, Deserialize)]
struct WorkerMsg {
    #[serde(default)]
    ready: Option<bool>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    conf: Option<f64>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    capture: Option<String>,
}

pub struct VoskProcessVoiceListener {
    child: Child,
    rx: Receiver<WorkerMsg>,
    status: String,
    last_heard: String,
    pending: Vec<VoiceCommand>,
}

impl VoskProcessVoiceListener {
    pub fn spawn(
        worker_script: impl AsRef<Path>,
        python: impl AsRef<Path>,
        root: Option<&Path>,
    ) -> Result<Self, String> {
        let worker = worker_script.as_ref();
        let py = python.as_ref();
        if !worker.is_file() {
            return Err(format!("vosk worker missing: {}", worker.display()));
        }
        if !py.exists() {
            return Err(format!(
                "Python missing: {} (run ./scripts/setup_vosk_voice.sh)",
                py.display()
            ));
        }

        let mut cmd = Command::new(py);
        cmd.arg(worker)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if let Some(r) = root {
            cmd.env("GESTURE_ROOT", r);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn vosk worker: {e}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "vosk worker stdout missing".to_string())?;

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else { break };
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                match serde_json::from_str::<WorkerMsg>(line) {
                    Ok(msg) => {
                        if tx.send(msg).is_err() {
                            break;
                        }
                    }
                    Err(e) => warn!(%line, %e, "vosk worker bad json"),
                }
            }
        });

        // Wait briefly for ready / error.
        let deadline = std::time::Instant::now() + Duration::from_secs(90);
        let status;
        loop {
            if std::time::Instant::now() > deadline {
                let _ = child.kill();
                return Err("vosk worker ready timeout (model download / mic?)".into());
            }
            match rx.try_recv() {
                Ok(msg) => {
                    if let Some(err) = msg.error {
                        let _ = child.kill();
                        return Err(err);
                    }
                    if msg.ready == Some(true) {
                        status = format!(
                            "listening vosk model={} capture={}",
                            msg.model.unwrap_or_else(|| "?".into()),
                            msg.capture.unwrap_or_else(|| "?".into())
                        );
                        info!(%status, "vosk voice worker ready");
                        break;
                    }
                }
                Err(TryRecvError::Empty) => thread::sleep(Duration::from_millis(50)),
                Err(TryRecvError::Disconnected) => {
                    let _ = child.kill();
                    return Err("vosk worker exited before ready".into());
                }
            }
        }

        Ok(Self {
            child,
            rx,
            status,
            last_heard: String::new(),
            pending: Vec::new(),
        })
    }
}

impl VoiceListener for VoskProcessVoiceListener {
    fn poll(&mut self) -> Vec<VoiceCommand> {
        loop {
            match self.rx.try_recv() {
                Ok(msg) => {
                    if let Some(err) = msg.error {
                        self.status = format!("vosk error: {err}");
                        warn!(%err, "vosk worker error");
                        continue;
                    }
                    if let Some(text) = msg.text {
                        self.last_heard = text.clone();
                        let conf = msg.conf.unwrap_or(0.91);
                        if let Some(cmd) = parse_voice_command(&text, conf) {
                            self.status = format!("heard {cmd:?}");
                            self.pending.push(cmd);
                        } else {
                            self.status = format!("heard {text:?} (ignored)");
                        }
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.status = "vosk worker disconnected".into();
                    break;
                }
            }
        }
        std::mem::take(&mut self.pending)
    }

    fn status(&self) -> &str {
        &self.status
    }

    fn last_heard(&self) -> &str {
        &self.last_heard
    }
}

impl Drop for VoskProcessVoiceListener {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Resolve default worker + python paths under a repo root.
pub fn default_vosk_paths(root: &Path) -> (PathBuf, PathBuf) {
    let worker = root.join("scripts/vosk_voice_worker.py");
    let venv_py = root.join(".venv-vosk/bin/python");
    let py = if venv_py.exists() {
        venv_py
    } else {
        PathBuf::from(
            std::env::var_os("GESTURE_VOSK_PYTHON")
                .or_else(|| std::env::var_os("GESTURE_MP_PYTHON"))
                .unwrap_or_else(|| "python3".into()),
        )
    };
    let py = std::env::var_os("GESTURE_VOSK_PYTHON")
        .map(PathBuf::from)
        .unwrap_or(py);
    (worker, py)
}
