//! Per-job state shared by the queue, the executor and `Runtime::snapshot`: status and node states
//! (mirrored into `RunEvent`s), cancellation (every worker task of the job waits on its flag), outputs
//! and statistics.

use super::Fail;
use crate::{
    jobs::*,
    manifest::*,
    runtime::Inner,
    turns::{Ask, Lane, Slot},
    value::Value,
};
use graft_compile::{PlanNode, TakenSeeds};
use graft_graph::Transaction;
use graft_protocol::CancelReason;
use graft_std::BankSource;
use graft_types::{ConstValue, PortName, WidgetHint};
use graft_workers::{EnvId, WorkerHandle};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use tokio::sync::{Notify, watch};

/// The activity of a node that waits for its worker to start.
const START: &str = "start";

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

/// What the runtime keeps about a job from enqueue until it is an old one (`Inner::retire`).
pub(crate) struct JobState {
    pub id: JobId,
    pub priority: i32,
    /// The batch it is a run of, by its first job.
    pub batch: Option<JobId>,
    /// Its place in that batch.
    pub place: Option<JobBatch>,
    /// The agent that began it; none: the user.
    pub by: Option<String>,
    /// Since when it runs, and how long it ran once it has ended.
    pub ran: Mutex<(Option<Instant>, Option<u64>)>,
    pub log: Mutex<crate::runs::JobLog>,
    pub snap: Mutex<JobSnapshot>,
    /// What is known of its nodes before it is compiled.
    pub outline: Mutex<Option<Arc<crate::RunOutline>>>,
    /// The counted seeds it took, until it starts.
    pub seeds: Mutex<Option<TakenSeeds>>,
    /// Stopped to be made again later: its seeds are kept for that, not given back.
    pub stopped: std::sync::atomic::AtomicBool,
    pub cancel: Cancel,
    /// One-click fix for the failure (out of memory: a more conservative memory mode); set before the
    /// failing node reports, copied into `ErrorSummary.fix`.
    pub fix: Mutex<Option<Transaction>>,
    /// The worker that did not start for it.
    pub no_start: Mutex<Option<crate::fault::NoStart>>,
    pub started: Mutex<HashMap<String, Instant>>,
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
            paused: None,
            held: Vec::new(),
            not_run: Vec::new(),
            values: BTreeMap::new(),
            elapsed_ms: None,
        };
        Self {
            id,
            priority,
            batch: None,
            place: None,
            by: None,
            ran: Mutex::default(),
            log: Mutex::default(),
            snap: Mutex::new(snap),
            outline: Mutex::default(),
            seeds: Mutex::default(),
            stopped: Default::default(),
            cancel: Cancel::new(),
            fix: Mutex::default(),
            no_start: Mutex::default(),
            started: Mutex::default(),
            status: watch::channel(JobStatus::Queued).0,
            manifest: Mutex::default(),
        }
    }

    pub fn snapshot(&self) -> JobSnapshot {
        let mut snap = JobSnapshot {
            elapsed_ms: self.elapsed_ms(),
            ..crate::lock(&self.snap).clone()
        };
        let early = matches!(
            snap.status,
            JobStatus::Queued | JobStatus::Compiling | JobStatus::Cancelled
        );
        if early
            && snap.nodes.is_empty()
            && let Some(outline) = &*crate::lock(&self.outline)
        {
            snap.nodes = outline.queued();
        }
        snap
    }

    /// How long it has run, or ran; none before it starts.
    pub fn elapsed_ms(&self) -> Option<u64> {
        let (began, took) = *crate::lock(&self.ran);
        took.or_else(|| Some(began?.elapsed().as_millis() as u64))
    }
}

/// The input that names the folder an output node saves into (the one with the `folder` widget).
pub(crate) fn folder_input(n: &PlanNode) -> Option<&PortName> {
    let port = n
        .spec
        .inputs
        .iter()
        .find(|p| matches!(p.widget, Some(WidgetHint::Folder {})));
    port.map(|p| &p.name)
}

/// One running job: the runtime, its state, and what the executor needs on the way.
pub(crate) struct JobCtx {
    pub rt: Arc<Inner>,
    pub state: Arc<JobState>,
    pub cache: crate::CacheMode,
    pub banks: BankSource,
    pub input_dir: Option<PathBuf>,
    /// The files and folders it may read, when the workflow came from elsewhere (`Plan.reads`).
    pub reads: Option<Arc<graft_types::Reach>>,
    /// Where this job's saved files go: the outputs folder of the project the workflow lives in, else the
    /// outputs folder as it was when the job started. A save node's own folder input comes before it.
    pub outputs_dir: PathBuf,
    /// The open document it runs (`JobSpec.doc`).
    pub doc: Option<String>,
    /// What it must not do.
    pub holding: crate::Holding,
    /// The nodes that were added to preview a port, by their paths, and the node and port each stands for.
    pub shown: BTreeMap<String, (String, String)>,
    /// Write the manifest beside each output too (`[outputs] details_file` when it started).
    pub beside: bool,
    /// The workflow as it goes into what the run saves.
    pub shared: crate::shared::Shared,
    /// The names of assets the workflow uses, and where one that was written during the run is told already.
    pub names: graft_types::asset_names::KnownNames,
    pub said: Mutex<std::collections::BTreeSet<(String, String)>>,
    pub manifest: Mutex<RunManifest>,
    pub outputs: Mutex<Vec<(OutputRecord, bool)>>,
    pub started: Instant,
    /// Background work the job waits for before it finishes (disk-cache writes).
    pub background: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    /// Its place in the queue.
    pub seq: u64,
    /// Its turn, with the worker slot from the start or since `take_turn`.
    pub slot: tokio::sync::Mutex<Option<Slot>>,
}

impl JobCtx {
    pub fn id(&self) -> &JobId {
        &self.state.id
    }

    /// Where output node `n` saves: the folder its `folder` widget input names (a relative one is inside the
    /// job's outputs folder), else the job's outputs folder.
    pub fn save_folder(
        &self,
        n: &PlanNode,
        inputs: &BTreeMap<PortName, Value>,
    ) -> Result<PathBuf, String> {
        if self.holding.hold.files {
            return Ok(self.temp_dir());
        }
        let own = folder_input(n).and_then(|p| inputs.get(p)?.as_const());
        match own {
            Some(ConstValue::String(text)) => graft_types::folder::resolve(&self.outputs_dir, text),
            _ => Ok(self.outputs_dir.clone()),
        }
    }

    /// This job's preview folder, `<session temp>/<job>/` (removed with the session).
    pub fn temp_dir(&self) -> PathBuf {
        self.rt.config.temp_dir.join(&self.id().0)
    }

    /// The folder nodes are told the run's files go to: one of the session when the run holds files.
    pub fn outputs_root(&self) -> PathBuf {
        match self.holding.hold.files {
            true => self.temp_dir(),
            false => self.outputs_dir.clone(),
        }
    }

    /// The run does not perform this node.
    pub fn held(&self, entry: graft_graph::HeldNode) {
        let mut snap = crate::lock(&self.state.snap);
        // A node that runs once per element of a list has one path.
        if snap.held.contains(&entry) {
            return;
        }
        snap.held.push(entry.clone());
        drop(snap);
        let path = entry.node.clone();
        self.emit(RunEvent::NodeHeld {
            job: self.id().clone(),
            held: entry,
        });
        self.set_node(&path, NodeRunState::Skipped);
    }

    /// This node does not run, and why. It is no failure.
    pub fn not_run(&self, path: &str, why: String) {
        let entry = graft_graph::NotRun {
            node: path.to_owned(),
            why,
        };
        let mut snap = crate::lock(&self.state.snap);
        if !snap.not_run.contains(&entry) {
            snap.not_run.push(entry);
        }
        drop(snap);
        self.set_node(path, NodeRunState::Skipped);
    }

    /// The first node this run held that is one of these or inside of one.
    pub fn held_in(&self, nodes: &[String]) -> Option<String> {
        let snap = crate::lock(&self.state.snap);
        let inside = |node: &str| {
            let mut rests = nodes.iter().filter_map(|n| node.strip_prefix(n.as_str()));
            rests.any(|rest| rest.is_empty() || rest.starts_with(['/', '[']))
        };
        let held = snap.held.iter().find(|h| inside(&h.node));
        held.map(|h| h.node.clone())
    }

    /// The nodes that still wait at the end of a run that held something and that no cached result made unnecessary:
    /// only a node that did not run would have read them.
    pub fn unread(&self, body: &super::BodyData) -> Vec<String> {
        let snap = crate::lock(&self.state.snap);
        if snap.held.is_empty() {
            return Vec::new();
        }
        let state = |i: usize| snap.nodes.get(&body.nodes[i].path.0);
        let mut behind = vec![false; body.nodes.len()];
        for (i, n) in body.nodes.iter().enumerate().rev() {
            if behind[i] || state(i) == Some(&NodeRunState::Cached) {
                let links = n.inputs.values().filter_map(super::body::link_of);
                links.for_each(|j| behind[j] = true);
            }
        }
        // A lifted region is not among the states until it ran; its members wait from the start.
        let open = (0..behind.len())
            .filter(|i| !behind[*i] && matches!(state(*i), None | Some(NodeRunState::Queued)));
        let names = open.flat_map(|i| {
            crate::holding::shown(&body.nodes[i], |r| Some(&body.regions.get(r)?.body.nodes))
        });
        names
            .filter(|name| snap.nodes.get(name) == Some(&NodeRunState::Queued))
            .collect()
    }

    /// Waits for the worker slot when the job started without it: every result it needs was cached, and one has gone since.
    pub async fn take_turn(&self) {
        let mut slot = self.slot.lock().await;
        if slot.as_ref().is_some_and(Slot::has_worker) {
            return;
        }
        let turn = self.rt.turns.join(Ask {
            job: self.id().clone(),
            priority: self.state.priority,
            seq: self.seq,
            lane: Lane::default(),
            worker: true,
            begun: true,
        });
        let worker = tokio::select! {
            worker = turn => worker.ok(),
            () = self.state.cancel.wait() => {
                self.rt.turns.leave(&BTreeSet::from([self.id()]));
                None
            }
        };
        match (slot.as_mut(), worker) {
            (Some(slot), Some(worker)) => slot.take_worker(worker),
            (None, worker) => *slot = worker,
            (_, None) => {}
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
        let message = message.into();
        crate::lock(&self.state.log).add(source, &message);
        self.emit(RunEvent::Log {
            level: level.into(),
            source: source.into(),
            message,
        });
    }

    /// `asset.written_in_run`: a text that was made during the run is not searched for names of assets. One that has some
    /// says so, once for each name and node.
    pub(crate) fn written_names(&self, n: &PlanNode, port: &PortName, v: &Value) {
        // A text node hands its text on; what reads it says it.
        if self.names.is_empty() || n.spec.pure || !n.spec.takes_names(port) {
            return;
        }
        let Some(ConstValue::String(text)) = v.as_const() else {
            return;
        };
        for m in graft_types::asset_names::find_names(text, &self.names) {
            if m.escaped || m.quoted {
                continue;
            }
            let message = format!(
                "@{} was written during the run and stays text. Wire an Asset node",
                m.name
            );
            if crate::lock(&self.said).insert((n.path.0.clone(), m.name)) {
                self.warn(&n.path.0, message);
            }
        }
    }

    /// Shows `message` on the node.
    pub(crate) fn warn(&self, path: &str, message: String) {
        crate::lock(&self.state.log).warn(path, &message);
        self.emit(RunEvent::NodeWarning {
            job: self.id().clone(),
            node: path.to_owned(),
            message,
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

    /// The node's task began in its worker. What the node was doing until then, a start of the worker said on it, is
    /// not its own run time: that counts from here.
    pub(crate) fn worker_started(&self, path: &str) {
        let waited = matches!(
            crate::lock(&self.state.snap).nodes.get(path),
            Some(NodeRunState::Running { activity, .. }) if activity == START
        );
        if waited {
            crate::lock(&self.state.started).remove(path);
        }
        self.set_node(
            path,
            NodeRunState::Running {
                step: 0,
                total: 0,
                activity: String::new(),
            },
        );
    }

    /// Says on the node that its worker is not up yet.
    pub(crate) fn starting_worker(&self, path: &str) {
        self.set_node(
            path,
            NodeRunState::Running {
                step: 0,
                total: 0,
                activity: START.into(),
            },
        );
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

    /// `hit`: the node whose result was there already; none: one that had to be made.
    pub fn count(&self, hit: Option<&str>) {
        let mut m = crate::lock(&self.manifest);
        match hit {
            Some(path) => {
                m.cache.hits += 1;
                m.cache.nodes.push(path.to_owned());
            }
            None => m.cache.misses += 1,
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
                crate::lock(&self.state.log).error();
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
            Fail::Held { node } => self.not_run(path, crate::holding::needs(node)),
            Fail::Cancelled => {
                if crate::lock(&self.state.started).contains_key(path) {
                    self.set_node(path, NodeRunState::Cancelled);
                }
            }
        }
    }
}
