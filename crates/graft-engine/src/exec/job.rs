//! Per-job state shared by the queue, the executor and `Runtime::snapshot`: status and node states
//! (mirrored into `RunEvent`s), cancellation (every worker task of the job waits on its flag), outputs
//! and statistics.

use super::Fail;
use crate::{jobs::*, manifest::*, runtime::Inner};
use graft_graph::Transaction;
use graft_protocol::CancelReason;
use graft_std::BankSource;
use graft_workers::{EnvId, WorkerHandle};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use tokio::sync::{Notify, watch};

pub(crate) struct Cancel {
    flag: AtomicBool,
    reason: Mutex<Option<CancelReason>>,
    notify: Notify,
}

impl Cancel {
    pub fn new() -> Self {
        Self {
            flag: AtomicBool::new(false),
            reason: Mutex::new(None),
            notify: Notify::new(),
        }
    }

    /// True the first time.
    pub fn cancel(&self, reason: CancelReason) -> bool {
        let first = !self.flag.swap(true, Ordering::SeqCst);
        if first {
            *crate::lock(&self.reason) = Some(reason);
        }
        self.notify.notify_waiters();
        first
    }

    pub fn is_set(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub fn reason(&self) -> Option<CancelReason> {
        *crate::lock(&self.reason)
    }

    pub async fn wait(&self) {
        loop {
            let n = self.notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.is_set() {
                return;
            }
            n.await;
        }
    }
}

/// A resident worker value: environment, worker id, value id.
pub(crate) type Resident = (EnvId, String, u64);

/// The resident values in these values that only their worker holds (no descriptor to rebuild them).
pub(crate) fn residents<'a>(
    values: impl IntoIterator<Item = &'a crate::value::Value>,
) -> Vec<Resident> {
    let mut res = Vec::new();
    values.into_iter().for_each(|v| v.residents(&mut res));
    res.into_iter()
        .filter(|r| !r.3)
        .map(|(env, worker, id, _)| (env, worker, id))
        .collect()
}

/// What the runtime keeps about a job from enqueue to forever (snapshots stay queryable).
pub(crate) struct JobState {
    pub id: JobId,
    pub priority: i32,
    pub snap: Mutex<JobSnapshot>,
    pub cancel: Cancel,
    /// One-click fix for the failure (out of memory: a more conservative memory mode); set before the
    /// failing node reports, copied into `ErrorSummary.fix`.
    pub fix: Mutex<Option<Transaction>>,
    started: Mutex<HashMap<String, Instant>>,
    pub status: watch::Sender<JobStatus>,
    /// The final run manifest (set when the job finishes after compiling).
    pub manifest: Mutex<Option<RunManifest>>,
}

impl JobState {
    pub fn new(id: JobId, title: String, priority: i32) -> Self {
        let snap = JobSnapshot {
            job: id.clone(),
            status: JobStatus::Queued,
            graph_title: title,
            nodes: BTreeMap::new(),
            current: None,
            eta_ms: None,
            error: None,
            outputs: Vec::new(),
            info: BTreeMap::new(),
        };
        Self {
            id,
            priority,
            snap: Mutex::new(snap),
            cancel: Cancel::new(),
            fix: Mutex::default(),
            started: Mutex::default(),
            status: watch::channel(JobStatus::Queued).0,
            manifest: Mutex::default(),
        }
    }

    pub fn snapshot(&self) -> JobSnapshot {
        crate::lock(&self.snap).clone()
    }
}

/// One running job: the runtime, its state, and what the executor needs on the way.
pub(crate) struct JobCtx {
    pub rt: Arc<Inner>,
    pub state: Arc<JobState>,
    pub cache: crate::CacheMode,
    pub banks: BankSource,
    pub input_dir: Option<PathBuf>,
    /// A project folder's outputs folder, when the workflow lives in one (else the configured outputs folder).
    pub outputs_dir: Option<PathBuf>,
    pub graph_json: String,
    pub manifest: Mutex<RunManifest>,
    pub outputs: Mutex<Vec<(OutputRecord, bool)>>,
    pub started: Instant,
    /// Resident worker values no cache holds (keyless nodes, cache off) of the root instance, and those
    /// region instances passed out: released when the job ends.
    pub unkept: Mutex<Vec<Resident>>,
    /// Resident values a cache holds (stored or hit in this job): never released by the job, also when
    /// a keyless node passes one through.
    pub kept: Mutex<HashSet<(String, u64)>>,
    /// Background work the job waits for before it finishes (disk-cache writes).
    pub background: Mutex<Vec<tokio::task::JoinHandle<()>>>,
}

impl JobCtx {
    pub fn id(&self) -> &JobId {
        &self.state.id
    }

    /// Where this job's saved files go.
    pub fn outputs_dir(&self) -> PathBuf {
        self.outputs_dir
            .clone()
            .unwrap_or_else(|| self.rt.config.outputs_dir.clone())
    }

    /// This job's preview folder, `<session temp>/<job>/` (removed with the session).
    pub fn temp_dir(&self) -> PathBuf {
        self.rt.config.temp_dir.join(&self.id().0)
    }

    /// A value imported into a worker for one task (a disk-cache hit, a value from another environment):
    /// nothing else holds it, so it is released when the job ends.
    pub fn imported(&self, env: &EnvId, h: &WorkerHandle, value: u64) {
        crate::lock(&self.unkept).push((env.clone(), h.worker_id().to_owned(), value));
    }

    /// Remembers the resident values of outputs a cache keeps.
    pub fn keep(&self, outs: &super::Outs) {
        crate::lock(&self.kept).extend(
            residents(outs.values())
                .into_iter()
                .map(|(_, worker, id)| (worker, id)),
        );
    }

    /// Releases the values `unkept` collected (the root instance's, and what region instances passed out).
    pub(crate) async fn release_unkept(&self) {
        let all = std::mem::take(&mut *crate::lock(&self.unkept));
        self.release(all, "the job ended").await;
    }

    /// Releases resident values in the workers still holding them, except values a cache keeps.
    pub async fn release(&self, values: Vec<Resident>, why: &str) {
        let mut by_env: BTreeMap<EnvId, BTreeSet<u64>> = BTreeMap::new();
        {
            let kept = crate::lock(&self.kept);
            for (env, worker, id) in values {
                if !kept.contains(&(worker.clone(), id))
                    && self
                        .rt
                        .live_handle(&env)
                        .is_some_and(|h| h.worker_id() == worker)
                {
                    by_env.entry(env).or_default().insert(id);
                }
            }
        }
        for (env, ids) in by_env {
            if let Some(h) = self.rt.live_handle(&env) {
                self.log(
                    "debug",
                    "release",
                    format!("released {} value(s) in env {env}: {why}", ids.len()),
                );
                h.release(ids.into_iter().collect()).await;
            }
        }
    }

    pub fn track(&self, task: tokio::task::JoinHandle<()>) {
        crate::lock(&self.background).push(task);
    }

    /// Records the environment of a worker this job used (manifest `workers`).
    pub(crate) fn note_worker(&self, env: &EnvId, h: &WorkerHandle) {
        if crate::lock(&self.manifest)
            .workers
            .iter()
            .any(|r| r.env == env.0)
        {
            return;
        }
        let info = self.rt.pool.envs.info(env);
        let hello = h.hello();
        let device = hello.as_ref().and_then(|h| h.devices.first()).map(|d| {
            if d.kind == "cpu" {
                "cpu".to_owned()
            } else {
                d.name.clone()
            }
        });
        let rec = WorkerRecord {
            env: env.0.clone(),
            python: hello
                .as_ref()
                .and_then(|h| h.runtime.python.clone())
                .or_else(|| info.as_ref().map(|i| i.python_version.clone())),
            torch: hello.as_ref().and_then(|h| h.runtime.torch.clone()),
            device: device.or_else(|| Some("cpu".into())),
            lock_hash: info.map(|i| i.lock_hash).unwrap_or_default(),
        };
        let mut m = crate::lock(&self.manifest);
        if !m.workers.iter().any(|r| r.env == rec.env) {
            m.workers.push(rec);
        }
    }

    pub fn emit(&self, ev: RunEvent) {
        self.rt.events.send(ev);
    }

    pub fn log(&self, level: &str, source: &str, message: impl Into<String>) {
        self.emit(RunEvent::Log {
            level: level.into(),
            source: source.into(),
            message: message.into(),
        });
    }

    pub(crate) fn set_node(&self, path: &str, state: NodeRunState) {
        {
            let mut s = crate::lock(&self.state.snap);
            match &state {
                NodeRunState::Running { .. } => {
                    crate::lock(&self.state.started)
                        .entry(path.to_owned())
                        .or_insert_with(Instant::now);
                    s.current = Some(path.to_owned());
                }
                _ if s.current.as_deref() == Some(path) => {
                    s.current = None;
                    s.eta_ms = None;
                }
                _ => {}
            }
            s.nodes.insert(path.to_owned(), state.clone());
        }
        self.emit(RunEvent::NodeState {
            job: self.id().clone(),
            node: path.to_owned(),
            state,
        });
    }

    pub fn progress(
        &self,
        path: &str,
        step: u32,
        total: u32,
        activity: String,
        message: Option<String>,
    ) {
        {
            let mut s = crate::lock(&self.state.snap);
            let started = *crate::lock(&self.state.started)
                .entry(path.to_owned())
                .or_insert_with(Instant::now);
            if step > 0 && total >= step {
                let ms = started.elapsed().as_millis() as u64;
                s.eta_ms = Some(ms * u64::from(total - step) / u64::from(step));
            }
            s.current = Some(path.to_owned());
            s.nodes.insert(
                path.to_owned(),
                NodeRunState::Running {
                    step,
                    total,
                    activity: activity.clone(),
                },
            );
        }
        self.emit(RunEvent::NodeProgress {
            job: self.id().clone(),
            node: path.to_owned(),
            step,
            total,
            activity,
            message,
        });
    }

    /// Milliseconds since the node reported running (its own run time, without waiting for inputs or
    /// for the worker).
    pub(crate) fn running_ms(&self, path: &str) -> Option<u64> {
        crate::lock(&self.state.started)
            .get(path)
            .map(|t| t.elapsed().as_millis() as u64)
    }

    /// Run info of a node beyond its state (Free VRAM: freed and remaining VRAM), for the node's hover
    /// card and `job_status`.
    pub(crate) fn node_info(&self, path: &str, info: serde_json::Value) {
        crate::lock(&self.state.snap)
            .info
            .insert(path.to_owned(), info);
    }

    pub fn timing(&self, path: &str, ms: u64) {
        crate::lock(&self.manifest)
            .timings
            .nodes
            .insert(path.to_owned(), ms);
    }

    pub fn count(&self, hit: bool) {
        let mut m = crate::lock(&self.manifest);
        if hit {
            m.cache.hits += 1;
        } else {
            m.cache.misses += 1;
        }
    }

    /// Records a node failure: the first error becomes the job's error, and the job's other tasks are
    /// cancelled (completed results stay cached).
    pub fn fail(&self, path: &str, f: &Fail) {
        match f {
            Fail::Error {
                node,
                kind,
                message,
                detail,
            } => {
                self.set_node(
                    path,
                    NodeRunState::Failed {
                        message: message.clone(),
                    },
                );
                let fix = crate::lock(&self.state.fix).clone();
                let mut s = crate::lock(&self.state.snap);
                if s.error.is_none() {
                    s.error = Some(ErrorSummary {
                        node: node.clone(),
                        kind: kind.clone(),
                        message: message.clone(),
                        detail: detail.clone(),
                        fix,
                    });
                }
                drop(s);
                // Every worker task of the job waits on this flag and sends its own `Cancel`.
                self.state.cancel.cancel(CancelReason::JobFailed);
            }
            Fail::Skipped => self.set_node(path, NodeRunState::Skipped),
            Fail::Cancelled => {
                if crate::lock(&self.state.started).contains_key(path) {
                    self.set_node(path, NodeRunState::Cancelled);
                }
            }
        }
    }
}
