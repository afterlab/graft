//! The runtime: queue → compile at head → execute plan → cache → outputs.

use crate::jobs::*;
use leaxer_compile::Plan;
use leaxer_registry::{ModelRegistry, NodeRegistry};
use leaxer_workers::WorkerPool;
use std::{path::PathBuf, sync::Arc};
use tokio::sync::broadcast;

#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub outputs_dir: PathBuf,
    pub temp_dir: PathBuf,
    pub cache_dir: PathBuf,
    /// Disk cache bound (default 20 GiB).
    pub disk_cache_bytes: u64,
    pub wildcard_dirs: Vec<PathBuf>,
}

/// A queued unit of work. The core compiles it when it reaches the head of the queue so it sees
/// the latest seed state and model index.
pub struct JobSpec {
    pub job: JobId,
    pub title: String,
    pub compile: Box<dyn FnOnce() -> Result<Plan, leaxer_graph::Diagnostics> + Send>,
    pub priority: i32,
    pub cache: CacheMode,
    pub approve_effects: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CacheMode {
    #[default]
    Use,
    /// Recompute and overwrite.
    Refresh,
    Off,
}

pub struct Runtime {
    pub config: RuntimeConfig,
    pub nodes: Arc<NodeRegistry>,
    pub models: Arc<ModelRegistry>,
    pub workers: Arc<WorkerPool>,
    events: broadcast::Sender<RunEvent>,
}

impl Runtime {
    pub fn new(config: RuntimeConfig, nodes: Arc<NodeRegistry>, models: Arc<ModelRegistry>, workers: Arc<WorkerPool>) -> Self {
        let (events, _) = broadcast::channel(4096);
        Self { config, nodes, models, workers, events }
    }
    pub fn subscribe(&self) -> broadcast::Receiver<RunEvent> {
        self.events.subscribe()
    }
    pub fn enqueue(&self, job: JobSpec) -> JobId {
        let _ = job;
        todo!("core lane: queue + executor")
    }
    /// Queued tasks dropped; running worker tasks get `Cancel` (kill after grace); Rust tasks stop
    /// between items. Produced values stay cached.
    pub fn cancel(&self, job: &JobId) {
        let _ = job;
        todo!("core lane")
    }
    pub fn snapshot(&self, job: &JobId) -> Option<JobSnapshot> {
        let _ = job;
        todo!("core lane")
    }
    pub fn jobs(&self) -> Vec<JobSnapshot> {
        todo!("core lane")
    }
}
