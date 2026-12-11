//! Per-job state shared by the queue, the executor and `Runtime::snapshot`: status and node states
//! (mirrored into `RunEvent`s), cancellation, the worker tasks in flight, outputs and statistics.

use super::Fail;
use crate::{jobs::*, manifest::*, runtime::Inner};
use leaxer_graph::Transaction;
use leaxer_protocol::{CancelReason, TaskId};
use leaxer_std::BankSource;
use leaxer_workers::WorkerHandle;
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use tokio::sync::{watch, Notify};

pub(crate) struct Cancel {
    flag: AtomicBool,
    reason: Mutex<Option<CancelReason>>,
    notify: Notify,
}

impl Cancel {
    pub fn new() -> Self {
        Self { flag: AtomicBool::new(false), reason: Mutex::new(None), notify: Notify::new() }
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

/// What the runtime keeps about a job from enqueue to forever (snapshots stay queryable).
pub(crate) struct JobState {
    pub id: JobId,
    pub priority: i32,
    pub snap: Mutex<JobSnapshot>,
    pub cancel: Cancel,
    pub running: Mutex<HashMap<TaskId, WorkerHandle>>,
    /// One-click fix for the failure (out of memory: a more conservative memory mode).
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
        };
        Self {
            id,
            priority,
            snap: Mutex::new(snap),
            cancel: Cancel::new(),
            running: Mutex::default(),
            fix: Mutex::default(),
            started: Mutex::default(),
            status: watch::channel(JobStatus::Queued).0,
            manifest: Mutex::default(),
        }
    }

    pub fn snapshot(&self) -> JobSnapshot {
        crate::lock(&self.snap).clone()
    }

    /// Sends `Cancel` to every worker task of this job still running.
    pub fn abort_running(&self, reason: CancelReason) {
        let running: Vec<(TaskId, WorkerHandle)> = crate::lock(&self.running).iter().map(|(t, h)| (*t, h.clone())).collect();
        for (task, h) in running {
            tokio::spawn(async move { h.cancel(task, reason).await });
        }
    }
}

/// One running job: the runtime, its state, and what the executor needs on the way.
pub(crate) struct JobCtx {
    pub rt: Arc<Inner>,
    pub state: Arc<JobState>,
    pub cache: crate::CacheMode,
    pub approve_effects: bool,
    pub banks: BankSource,
    pub input_dir: Option<PathBuf>,
    pub graph_json: String,
    pub manifest: Mutex<RunManifest>,
    pub outputs: Mutex<Vec<(OutputRecord, bool)>>,
    pub started: Instant,
    /// Resident worker values no cache holds (keyless nodes, cache off): released when the job ends.
    pub unkept: Mutex<Vec<(leaxer_workers::EnvId, String, u64)>>,
    /// Background work the job waits for before it finishes (disk-cache writes).
    pub background: Mutex<Vec<tokio::task::JoinHandle<()>>>,
}

impl JobCtx {
    pub fn id(&self) -> &JobId {
        &self.state.id
    }

    /// Remembers the resident values of outputs no cache keeps, for release at the end of the job.
    pub fn unkept(&self, outs: &super::Outs) {
        let mut res = Vec::new();
        outs.values().for_each(|v| v.residents(&mut res));
        crate::lock(&self.unkept).extend(res.into_iter().filter(|r| !r.3).map(|(env, worker, id, _)| (env, worker, id)));
    }

    /// Releases the values `unkept` collected from workers that are still the ones holding them.
    pub async fn release_unkept(&self) {
        let all = std::mem::take(&mut *crate::lock(&self.unkept));
        let mut by_env: BTreeMap<leaxer_workers::EnvId, Vec<u64>> = BTreeMap::new();
        for (env, worker, id) in all {
            if self.rt.live_handle(&env).is_some_and(|h| h.worker_id() == worker) {
                by_env.entry(env).or_default().push(id);
            }
        }
        for (env, ids) in by_env {
            if let Some(h) = self.rt.live_handle(&env) {
                h.release(ids).await;
            }
        }
    }

    pub fn track(&self, task: tokio::task::JoinHandle<()>) {
        crate::lock(&self.background).push(task);
    }

    /// Records the environment of a worker this job used (manifest `workers`).
    pub fn note_worker(&self, env: &leaxer_workers::EnvId, h: &WorkerHandle) {
        if crate::lock(&self.manifest).workers.iter().any(|r| r.env == env.0) {
            return;
        }
        let info = self.rt.pool.envs.info(env);
        let hello = h.hello();
        let device = hello.as_ref().and_then(|h| h.devices.first()).map(|d| if d.kind == "cpu" { "cpu".to_owned() } else { d.name.clone() });
        let rec = WorkerRecord {
            env: env.0.clone(),
            python: hello.as_ref().and_then(|h| h.runtime.python.clone()).or_else(|| info.as_ref().map(|i| i.python_version.clone())),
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
        let _ = self.rt.events.send(ev);
    }

    pub fn log(&self, level: &str, source: &str, message: impl Into<String>) {
        self.emit(RunEvent::Log { level: level.into(), source: source.into(), message: message.into() });
    }

    pub fn set_node(&self, path: &str, state: NodeRunState) {
        {
            let mut s = crate::lock(&self.state.snap);
            match &state {
                NodeRunState::Running { .. } => {
                    crate::lock(&self.state.started).entry(path.to_owned()).or_insert_with(Instant::now);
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
        self.emit(RunEvent::NodeState { job: self.id().clone(), node: path.to_owned(), state });
    }

    pub fn progress(&self, path: &str, step: u32, total: u32, activity: String, message: Option<String>) {
        {
            let mut s = crate::lock(&self.state.snap);
            let started = *crate::lock(&self.state.started).entry(path.to_owned()).or_insert_with(Instant::now);
            if step > 0 && total >= step {
                let ms = started.elapsed().as_millis() as u64;
                s.eta_ms = Some(ms * u64::from(total - step) / u64::from(step));
            }
            s.current = Some(path.to_owned());
            s.nodes.insert(path.to_owned(), NodeRunState::Running { step, total, activity: activity.clone() });
        }
        self.emit(RunEvent::NodeProgress { job: self.id().clone(), node: path.to_owned(), step, total, activity, message });
    }

    /// Milliseconds since the node reported running (its own run time, without waiting for inputs or
    /// for the worker).
    pub fn running_ms(&self, path: &str) -> Option<u64> {
        crate::lock(&self.state.started).get(path).map(|t| t.elapsed().as_millis() as u64)
    }

    pub fn timing(&self, path: &str, ms: u64) {
        crate::lock(&self.manifest).timings.nodes.insert(path.to_owned(), ms);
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
            Fail::Error { node, kind, message, detail } => {
                self.set_node(path, NodeRunState::Failed { message: message.clone() });
                let mut s = crate::lock(&self.state.snap);
                if s.error.is_none() {
                    s.error = Some(ErrorSummary { node: node.clone(), kind: kind.clone(), message: message.clone(), detail: detail.clone() });
                }
                drop(s);
                if self.state.cancel.cancel(CancelReason::JobFailed) {
                    self.state.abort_running(CancelReason::JobFailed);
                }
            }
            Fail::Skipped => self.set_node(path, NodeRunState::Skipped),
            Fail::Cancelled => {
                if crate::lock(&self.state.started).contains_key(path) {
                    self.set_node(path, NodeRunState::Failed { message: "cancelled".into() });
                }
            }
        }
    }
}
