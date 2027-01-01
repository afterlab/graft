//! Public vocabulary of the supervisor: configuration, task events and outcomes, lifecycle, errors.

use crate::env::EnvId;
use graft_protocol::*;
use std::{
    fmt,
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Clone, Debug)]
pub struct WorkersConfig {
    pub idle_timeout: Duration,
    pub cancel_grace: Duration,
    pub ping_interval: Duration,
    pub unresponsive_after: Duration,
    /// Grace given to a cooperative `shutdown` before the worker is killed.
    pub shutdown_grace: Duration,
    /// `None` (default): start-up never times out. Slow first imports (antivirus scans, cold disks)
    /// are reported as start-up progress; the user can stop a start that looks stuck.
    pub startup_timeout: Option<Duration>,
    /// Read again at every worker start, so a change made while Graft runs reaches the next worker.
    pub settings: Arc<Mutex<WorkerSettings>>,
    pub dirs: WorkerDirs,
    /// `debug` | `info` | `warning` | `error`.
    pub log_level: String,
    /// Extra variables for every worker (after Graft's own; they cannot unset the offline flags).
    pub extra_env: Vec<(String, String)>,
    /// Variables read again at every worker start (the media programs), so a change made while Graft
    /// runs reaches the next worker without a restart.
    pub live_env: Arc<Mutex<Vec<(String, String)>>>,
    /// The step previews (the `[preview]` settings), read again at every task.
    pub preview: Arc<Mutex<PreviewSpec>>,
}

impl WorkersConfig {
    /// The contract's defaults: idle 10 min, cancel grace 5 s, ping 10 s, unresponsive after 60 s.
    pub fn new(dirs: WorkerDirs) -> Self {
        Self {
            idle_timeout: Duration::from_secs(600),
            cancel_grace: Duration::from_secs(5),
            ping_interval: Duration::from_secs(10),
            unresponsive_after: Duration::from_secs(60),
            shutdown_grace: Duration::from_secs(5),
            startup_timeout: None,
            settings: Arc::new(Mutex::new(WorkerSettings {
                device_index: 0,
                vram_budget_bytes: None,
                ram_budget_bytes: None,
                ram_keep_free_bytes: None,
                memory_mode: "auto".into(),
                attention: "sdpa".into(),
                deterministic: false,
                preview_method: "latent_rgb".into(),
            })),
            dirs,
            log_level: "info".into(),
            extra_env: Vec::new(),
            live_env: Arc::default(),
            preview: Arc::new(Mutex::new(PreviewSpec {
                enabled: true,
                max_side: 320,
                min_interval_ms: 250,
                method: String::new(),
            })),
        }
    }
}

/// Streamed while a task runs.
#[derive(Clone, Debug)]
pub enum TaskEvent {
    Started,
    Progress(Progress),
    Preview(Preview),
    AudioChunk(AudioChunk),
    TextChunk(TextChunk),
    ImageChunk(ImageChunk),
    Log(LogLine),
}

#[derive(Clone, Debug)]
pub enum TaskOutcome {
    Done {
        outputs: std::collections::BTreeMap<graft_types::PortName, ValueDesc>,
        stats: TaskStats,
    },
    /// The end of a `call`.
    Returned {
        result: serde_json::Value,
        stats: TaskStats,
    },
    /// Includes `worker_crashed` (exit code or signal and the last stderr lines in `detail`).
    Failed(ErrorInfo),
    Cancelled,
}

/// Where a starting worker is. Each step can be slow on a first start (a fresh environment, an
/// antivirus scan of thousands of files); none of them has a deadline by default.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartPhase {
    /// The process exists; Python has not printed anything yet.
    Launching,
    /// The worker runtime imports torch before saying hello.
    Runtime,
    /// Hello received, init sent.
    Handshake,
    /// Importing a plugin's node modules.
    Plugin(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartupProgress {
    pub phase: StartPhase,
    pub elapsed_ms: u64,
    /// The last stderr line, if any (what the worker is doing in its own words).
    pub last_line: Option<String>,
}

#[derive(Clone, Debug)]
pub enum WorkerLifecycle {
    /// Re-sent about once a second until `Ready`, so the UI can show a live elapsed time.
    Starting(StartupProgress),
    Ready,
    Busy {
        task: TaskId,
    },
    /// No pong for `unresponsive_after` while busy. Never killed automatically: model loads can block.
    Unresponsive,
    Stopping,
    Stopped,
    Crashed {
        exit: Option<i32>,
        last_stderr: Vec<String>,
    },
    Disabled,
}

impl fmt::Display for StartPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StartPhase::Launching => f.write_str("launching Python"),
            StartPhase::Runtime => f.write_str("importing the worker runtime"),
            StartPhase::Handshake => f.write_str("initialising"),
            StartPhase::Plugin(name) => write!(f, "importing plugin {name}"),
        }
    }
}

/// The one-line state the engine forwards as `worker_state`.
impl fmt::Display for WorkerLifecycle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorkerLifecycle::Starting(p) => write!(
                f,
                "starting: {} ({:.0} s)",
                p.phase,
                p.elapsed_ms as f64 / 1000.0
            ),
            WorkerLifecycle::Ready => f.write_str("ready"),
            WorkerLifecycle::Busy { task } => write!(f, "busy (task {task})"),
            WorkerLifecycle::Unresponsive => f.write_str("unresponsive"),
            WorkerLifecycle::Stopping => f.write_str("stopping"),
            WorkerLifecycle::Stopped => f.write_str("stopped"),
            WorkerLifecycle::Crashed { exit, .. } => match exit {
                Some(code) => write!(f, "crashed (exit {code})"),
                None => f.write_str("crashed"),
            },
            WorkerLifecycle::Disabled => f.write_str("disabled after repeated crashes"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct WorkerInfo {
    pub env: EnvId,
    pub pid: Option<u32>,
    pub state: WorkerLifecycle,
    pub hello: Option<Hello>,
    pub models: Option<ModelState>,
}

#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    #[error("environment: {0}")]
    Env(#[from] crate::env::EnvError),
    #[error("worker crashed{}: {last_stderr}", .exit.map(|code| format!(" (exit {code})")).unwrap_or_default())]
    Crashed {
        exit: Option<i32>,
        last_stderr: String,
    },
    #[error("protocol: {0}")]
    Protocol(String),
    #[error("worker kind {0:?} is declared but not supported in this build")]
    Unsupported(graft_types::WorkerKind),
    #[error("environment disabled after repeated crashes")]
    Disabled,
    #[error("cannot start the worker: {0}")]
    Spawn(String),
    #[error("worker refused its plugins: {}", .0.message)]
    Init(ErrorInfo),
    #[error("worker did not become ready within {0:?}")]
    StartupTimeout(std::time::Duration),
    #[error("the worker is stopping; ensure the environment again")]
    Stopped,
    #[error("worker answered with an error: {}", .0.message)]
    Request(ErrorInfo),
    #[error("transfer: {0}")]
    Transfer(String),
}

/// Launch description: a Python worker (`for_env` refuses the other declared worker kinds).
#[derive(Clone, Debug)]
pub(crate) enum WorkerLaunch {
    Python {
        python: std::path::PathBuf,
        env_dir: std::path::PathBuf,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crash_is_said_in_words() {
        let crash = |exit| {
            let last_stderr = "no numpy".into();
            WorkerError::Crashed { exit, last_stderr }.to_string()
        };
        assert_eq!(crash(Some(1)), "worker crashed (exit 1): no numpy");
        assert_eq!(crash(None), "worker crashed: no numpy");
    }
}
