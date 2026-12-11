//! Worker supervision: spawn on demand, handshake, framed IO, request routing, ping, cancel with
//! kill fallback, crash → fail tasks cleanly + lazy restart with backoff, idle shutdown.

use crate::env::{EnvId, EnvManager};
use leaxer_protocol::*;
use std::{sync::Arc, time::Duration};
use tokio::sync::mpsc;

#[derive(Clone, Debug)]
pub struct WorkersConfig {
    pub idle_timeout: Duration,
    pub cancel_grace: Duration,
    pub ping_interval: Duration,
    pub unresponsive_after: Duration,
    pub settings: WorkerSettings,
    pub dirs: WorkerDirs,
}

/// Streamed while a task runs.
#[derive(Clone, Debug)]
pub enum TaskEvent {
    Started,
    Progress(Progress),
    Preview(Preview),
    Log(LogLine),
}

#[derive(Clone, Debug)]
pub enum TaskOutcome {
    Done { outputs: std::collections::BTreeMap<leaxer_types::PortName, ValueDesc>, stats: TaskStats },
    Failed(ErrorInfo),
    Cancelled,
}

#[derive(Clone, Debug)]
pub enum WorkerLifecycle {
    Starting,
    Ready,
    Busy { task: TaskId },
    Unresponsive,
    Stopping,
    Stopped,
    Crashed { exit: Option<i32>, last_stderr: Vec<String> },
    Disabled,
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
    #[error("worker crashed (exit {exit:?}): {last_stderr}")]
    Crashed { exit: Option<i32>, last_stderr: String },
    #[error("protocol: {0}")]
    Protocol(String),
    #[error("worker kind {0:?} is declared but not supported in this build")]
    Unsupported(leaxer_types::WorkerKind),
    #[error("environment disabled after repeated crashes")]
    Disabled,
}

/// Launch description. Only `Python` is implemented; the others parse and are refused at launch.
#[derive(Clone, Debug)]
pub enum WorkerLaunch {
    Python { python: std::path::PathBuf, env_dir: std::path::PathBuf },
    Native { exe: std::path::PathBuf, args: Vec<String> },
    Wsl2 { distro: String, python: String, env_dir: String },
    ComfyCompat { python: std::path::PathBuf, comfy_root: std::path::PathBuf },
}

pub struct WorkerPool {
    pub config: WorkersConfig,
    pub envs: Arc<EnvManager>,
}

impl WorkerPool {
    pub fn new(config: WorkersConfig, envs: Arc<EnvManager>) -> Self {
        Self { config, envs }
    }
    /// Start (or reuse) the worker for an environment and wait for `Ready`.
    pub async fn ensure(&self, env: &EnvId) -> Result<WorkerHandle, WorkerError> {
        let _ = env;
        todo!("workers lane")
    }
    pub fn workers(&self) -> Vec<WorkerInfo> {
        todo!("workers lane")
    }
    /// Lifecycle changes for the UI and the scheduler.
    pub fn subscribe(&self) -> mpsc::UnboundedReceiver<(EnvId, WorkerLifecycle)> {
        todo!("workers lane")
    }
    /// Cooperative `Shutdown`, then kill after the grace period.
    pub async fn stop(&self, env: &EnvId) {
        let _ = env;
        todo!("workers lane")
    }
}

/// A live worker. Cheap to clone.
#[derive(Clone)]
pub struct WorkerHandle {
    pub env: EnvId,
}

impl WorkerHandle {
    pub async fn execute(&self, req: Execute, events: mpsc::UnboundedSender<TaskEvent>) -> Result<TaskOutcome, WorkerError> {
        let _ = (req, events);
        todo!("workers lane")
    }
    /// Sends `Cancel`; kills the worker if no reply within `cancel_grace` (task reports Cancelled).
    pub async fn cancel(&self, task: TaskId, reason: CancelReason) {
        let _ = (task, reason);
        todo!("workers lane")
    }
    pub async fn release(&self, values: Vec<ValueId>) {
        let _ = values;
        todo!("workers lane")
    }
    /// Materialise a value on the host (shm preferred; chunked/file where shm is unavailable).
    pub async fn export(&self, value: ValueId, mode: TransferMode) -> Result<HostValue, WorkerError> {
        let _ = (value, mode);
        todo!("workers lane")
    }
    pub async fn import(&self, value: &HostValue) -> Result<ValueId, WorkerError> {
        let _ = value;
        todo!("workers lane")
    }
    pub async fn model_cmd(&self, cmd: ModelCmd) -> Result<(), WorkerError> {
        let _ = cmd;
        todo!("workers lane")
    }
    pub fn model_state(&self) -> Option<ModelState> {
        todo!("workers lane")
    }
}

/// Tensor bundle bytes on the host side (read from shm/chunks/file), plus its descriptor.
pub struct HostValue {
    pub desc: ValueDesc,
    pub tensors: Vec<(TensorView, Vec<u8>)>,
}
