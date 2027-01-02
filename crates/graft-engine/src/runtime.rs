//! The runtime: queue → compile at head → execute plan → cache → outputs (`docs/contracts/core-api.md` §8).
//! `Runtime::new` must be called inside a tokio runtime: it starts the queue dispatcher and the tasks
//! that forward worker states and worker logs as `RunEvent`s.

use crate::{
    cache::{DiskCache, MemoryCache, Usage},
    exec::{JobState, Outs},
    hold::Gone,
    jobs::*,
    ledger::{EffectsLedger, LedgerEntry},
    limits::ResultLimits,
    sched::{LogFn, RunOrder, Scheduler},
    storage::{Storage, StorageLimits},
    turns::{Ask, Lane},
};
use graft_compile::{CacheKey, JsonSeedState, Plan};
use graft_graph::Transaction;
use graft_protocol::{CancelReason, TaskId};
use graft_registry::{ModelRegistry, NodeRegistry, SharedRegistry};
use graft_std::RustNode;
use graft_types::{PluginManifest, PluginName, fs_util::memory_label};
use graft_workers::fanout::Fanout;
use graft_workers::{EnvId, WorkerError, WorkerHandle, WorkerLifecycle, WorkerPool};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Notify, Semaphore, broadcast, mpsc};

/// Ended jobs whose run manifest (with its whole graph) stays in memory. Jobs that never ran have none and do
/// not count: cancelling a long queue does not push out the runs that did.
const KEEP_MANIFESTS: usize = 200;
/// Ended jobs whose snapshot can still be asked for. Of those that never started as many are kept besides.
const KEEP_JOBS: usize = 1000;
/// How often the memory left to the system is looked at while results are cached.
const WATCH_EVERY: Duration = Duration::from_secs(2);

#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub outputs_dir: PathBuf,
    /// Previews and other session files; removed when the runtime is dropped.
    pub temp_dir: PathBuf,
    pub cache_dir: PathBuf,
    /// Disk cache bound (default 20 GB).
    pub disk_cache_bytes: u64,
    /// Bound of the session's temporary files (default 5 GB).
    pub temp_bytes: u64,
    /// Free space that stays on the disk (default 0: not looked at; the core sets its `[storage]` value).
    pub keep_free_bytes: u64,
    /// The queue pauses only below this much free space when `keep_free_bytes` is more.
    pub pause_below: Option<u64>,
    pub wildcard_dirs: Vec<PathBuf>,
    /// Bounds of the in-memory result cache (default: shares of this machine's RAM).
    pub results: ResultLimits,
    /// The effects ledger (JSON lines).
    pub ledger_path: PathBuf,
    /// What made each output (`records`), and whether that is also written beside each output.
    pub records_dir: PathBuf,
    pub details_file: bool,
    pub run_order: RunOrder,
    /// How long a step of the assistant that waited for a job has the worker before the next job.
    pub step_share: Duration,
}

impl RuntimeConfig {
    /// Defaults under a data folder: `<data>/cache`, `<data>/tmp/session-<pid>`, `<data>/effects-ledger.jsonl`.
    pub fn new(data_dir: &Path, outputs_dir: PathBuf) -> Self {
        Self {
            outputs_dir,
            temp_dir: data_dir
                .join("tmp")
                .join(format!("session-{}", std::process::id())),
            cache_dir: data_dir.join("cache"),
            disk_cache_bytes: StorageLimits::default().cache,
            temp_bytes: StorageLimits::default().temp,
            keep_free_bytes: 0,
            pause_below: None,
            wildcard_dirs: Vec::new(),
            results: ResultLimits::for_ram(crate::limits::machine_ram()),
            ledger_path: data_dir.join("effects-ledger.jsonl"),
            records_dir: data_dir.join("output-records"),
            details_file: false,
            run_order: RunOrder::Scored,
            step_share: Duration::from_secs(20),
        }
    }
}

/// A queued unit of work. It is compiled when it comes near the head of the queue (`queue`), so it sees the seed state,
/// the model index and the input files of then.
pub struct JobSpec {
    pub job: JobId,
    pub title: String,
    pub compile: Box<dyn FnOnce() -> Result<Plan, graft_graph::Diagnostics> + Send>,
    pub priority: i32,
    pub cache: CacheMode,
    /// The document's input folder: relative `File` constants and `bank_file`s resolve against it.
    pub input_dir: Option<PathBuf>,
    /// The outputs folder of the project the document lives in (none: the configured outputs folder).
    pub outputs_dir: Option<PathBuf>,
    /// The job's place in its request's batch (none for a single run).
    pub batch: Option<crate::JobBatch>,
    /// The open document it runs: what its nodes show stays while the document is open.
    pub doc: Option<String>,
    /// Temporary files its graph names, which stay until it has ended.
    pub files: Vec<PathBuf>,
    /// What it must not do.
    pub holding: crate::Holding,
    /// The agent that began it; none: the user.
    pub by: Option<String>,
    /// The values it was given in place of those of the workflow; its plan has them in it.
    pub values: BTreeMap<String, serde_json::Value>,
    /// Nodes that were added to preview a port, by their paths: what they make is recorded for that node and port.
    pub shown: BTreeMap<String, (String, String)>,
}

#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CacheMode {
    #[default]
    Use,
    /// Recompute and overwrite.
    Refresh,
    Off,
}

type RustNodes = Arc<dyn Fn(&str) -> Option<&'static RustNode> + Send + Sync>;
type Mender = Arc<dyn Fn() -> futures::future::BoxFuture<'static, bool> + Send + Sync>;

pub(crate) struct Queued {
    pub spec: JobSpec,
    pub state: Arc<JobState>,
}

/// Everything the queue and the executor share.
pub(crate) struct Inner {
    pub config: RuntimeConfig,
    pub nodes: Arc<SharedRegistry>,
    pub models: Arc<ModelRegistry>,
    pub pool: Arc<WorkerPool>,
    /// Unbounded: a job's terminal events must reach every subscriber, however far behind it is.
    pub events: Fanout<RunEvent>,
    /// The memory picture after every change (`Runtime::subscribe_memory`).
    pub mem_tx: broadcast::Sender<crate::memory::MemoryState>,
    pub memory: Arc<MemoryCache>,
    /// Where values nothing holds any more are sent to be released.
    pub gone: mpsc::UnboundedSender<Gone>,
    /// When results were last dropped because the system ran low on memory.
    relieved: Mutex<Option<Instant>>,
    pub disk: DiskCache,
    /// Hashes of input files that pictures name.
    pub hashes: graft_compile::InputDir,
    /// The session's temporary files, the space left on the disk and whether the queue waits for it.
    pub storage: Storage,
    /// The pause somebody made (`pause`), or one for a fault (`fault`).
    pub asked_pause: Mutex<Option<crate::QueuePause>>,
    /// How the last run failed, until one ends well.
    pub last_failure: Mutex<Option<crate::fault::Failure>>,
    pub ledger: EffectsLedger,
    pub records: Arc<crate::Records>,
    /// Files identical earlier runs saved (`<cache>/saved-outputs.jsonl`).
    pub saved: crate::exec::saved::SavedOutputs,
    pub gpu: Arc<Semaphore>,
    /// One job with worker nodes runs at a time: whose turn it is.
    pub turns: Arc<crate::turns::Turns>,
    /// Where the assistant's model may be.
    pub assistant: tokio::sync::Mutex<crate::step::Assistant>,
    pub jobs: Mutex<BTreeMap<JobId, Arc<JobState>>>,
    /// Jobs that ran and ended, oldest first (see `retire`).
    ended: Mutex<VecDeque<JobId>>,
    /// Jobs that ended before they started, oldest first.
    unstarted: Mutex<VecDeque<JobId>>,
    /// Those of them that have a manifest, oldest first.
    with_manifest: Mutex<VecDeque<JobId>>,
    /// Those of them whose log is kept, oldest first.
    pub with_log: Mutex<VecDeque<JobId>>,
    pub batches: crate::runs::Batches,
    /// What nodes warned about when they made a result this session: said again when it comes from the cache.
    pub warned: Mutex<HashMap<graft_compile::CacheKey, Vec<String>>>,
    /// The jobs that are not compiled. Each has its place in `turns` too: this lock is held while that changes.
    pub queue: Mutex<Vec<Queued>>,
    pub queue_wake: Notify,
    pub seeds: Mutex<Option<Arc<JsonSeedState>>>,
    /// The seeds of stopped runs that wait to be made again.
    pub held_seeds: Mutex<HashMap<JobId, graft_compile::TakenSeeds>>,
    scheds: Mutex<HashMap<EnvId, Arc<Scheduler>>>,
    live: Mutex<HashMap<EnvId, WorkerHandle>>,
    rust_nodes: Mutex<Option<RustNodes>>,
    mender: Mutex<Option<Mender>>,
    task_seq: AtomicU64,
    pub job_seq: AtomicU64,
    /// The outputs folder of jobs outside a project (`config.outputs_dir` until it is changed).
    outputs_dir: Mutex<PathBuf>,
    /// Held while this runtime uses its session folder (`session::claim`).
    _session_lock: Option<std::fs::File>,
}

impl Inner {
    pub fn outputs_dir(&self) -> PathBuf {
        crate::lock(&self.outputs_dir).clone()
    }

    pub fn log(&self, level: &str, source: &str, message: String) {
        self.log_of_worker(source, &message);
        self.events.send(RunEvent::Log {
            level: level.into(),
            source: source.into(),
            message,
        });
    }

    pub fn scheduler(self: &Arc<Self>, env: &EnvId) -> Arc<Scheduler> {
        let mut s = crate::lock(&self.scheds);
        s.entry(env.clone())
            .or_insert_with(|| {
                let me = Arc::downgrade(self);
                let log: LogFn = Arc::new(move |level, msg| {
                    if let Some(me) = me.upgrade() {
                        me.log(level, "scheduler", msg);
                    }
                });
                Scheduler::new(
                    env.clone(),
                    self.config.run_order,
                    self.pool.config.settings.clone(),
                    self.gpu.clone(),
                    log,
                )
            })
            .clone()
    }

    /// The live worker of an environment, started on demand.
    pub async fn handle(self: &Arc<Self>, env: &EnvId) -> Result<WorkerHandle, WorkerError> {
        let h = match self.pool.ensure(env).await {
            Err(e) => {
                let mender = crate::lock(&self.mender).clone();
                match mender {
                    Some(mend) if mend().await => self.pool.ensure(env).await?,
                    _ => return Err(e),
                }
            }
            started => started?,
        };
        crate::lock(&self.live).insert(env.clone(), h.clone());
        self.scheduler(env).set_handle(Some(h.clone()));
        Ok(h)
    }

    pub(crate) fn live_handle(&self, env: &EnvId) -> Option<WorkerHandle> {
        crate::lock(&self.live).get(env).cloned()
    }

    fn worker_gone(&self, env: &EnvId) {
        crate::lock(&self.live).remove(env);
        if let Some(s) = crate::lock(&self.scheds).get(env) {
            s.set_handle(None);
        }
        // Its results went with it; model handles are rebuilt from their descriptors.
        let running = self.pool.live(env);
        let now = running.as_ref().map(WorkerHandle::worker_id);
        self.memory.forget(|outs| {
            let mut res = Vec::new();
            outs.values().for_each(|v| v.residents(&mut res));
            res.iter().any(|(e, worker, _, rebuildable)| {
                !rebuildable && e == env && Some(worker.as_str()) != now
            })
        });
    }

    /// A job ended. Its snapshot stays for `jobs` and `snapshot` until a thousand more have ended, its
    /// manifest until two hundred have. Jobs that never started push out only each other.
    pub(crate) fn retire(&self, state: &JobState) {
        crate::lock(&state.started).clear();
        self.keep_log(state);
        let mut ended = crate::lock(match state.elapsed_ms() {
            Some(_) => &self.ended,
            None => &self.unstarted,
        });
        ended.push_back(state.id.clone());
        let mut jobs = crate::lock(&self.jobs);
        if crate::lock(&state.manifest).is_some() {
            let mut kept = crate::lock(&self.with_manifest);
            kept.push_back(state.id.clone());
            if kept.len() > KEEP_MANIFESTS
                && let Some(job) = kept.pop_front().and_then(|old| jobs.get(&old))
            {
                *crate::lock(&job.manifest) = None;
            }
        }
        while ended.len() > KEEP_JOBS {
            if let Some(id) = ended.pop_front() {
                jobs.remove(&id);
            }
        }
    }

    /// Every folder searched for models now (Preferences, downloads, Graft's own, `GRAFT_MODEL_DIRS`). Sent with each
    /// task, so a folder added while Graft runs counts from the next one.
    pub(crate) fn model_roots(&self) -> Vec<String> {
        self.models
            .roots()
            .iter()
            .map(|r| r.path.to_string_lossy().into_owned())
            .collect()
    }

    pub(crate) fn next_task(&self) -> TaskId {
        self.task_seq.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(crate) fn rust_node(&self, entry: &str) -> Option<&'static RustNode> {
        let ext = crate::lock(&self.rust_nodes).clone();
        ext.and_then(|f| f(entry))
            .or_else(|| graft_std::node(entry))
    }

    /// Every worker value of these outputs can still be read.
    pub fn readable(&self, outs: &Outs) -> bool {
        if !outs.values().all(|v| v.files_present()) {
            return false;
        }
        let mut res = Vec::new();
        outs.values().for_each(|v| v.residents(&mut res));
        let live = crate::lock(&self.live);
        res.iter().all(|(env, worker, _, rebuildable)| {
            *rebuildable || live.get(env).is_some_and(|h| h.worker_id() == worker)
        })
    }

    /// Takes back what a node warned about when it made the disk cache entry of `key` in an earlier session, so that
    /// the hit says it again, as a hit of this session does.
    pub fn restore_warnings(&self, key: &CacheKey) {
        let said = self.disk.warnings(key);
        if !said.is_empty() {
            crate::lock(&self.warned).entry(*key).or_insert(said);
        }
    }

    /// Stores outputs in the memory cache; what that pushes out is released in its worker.
    pub fn remember(&self, key: &CacheKey, outs: Arc<Outs>) {
        self.memory.put(key, outs);
        self.relieve();
    }

    /// Drops the oldest results while the system has less memory available than it should keep, before it
    /// has to swap. Looks again only after the workers had time to give the memory back.
    pub(crate) fn relieve(&self) -> Usage {
        let mut last = crate::lock(&self.relieved);
        if last.is_some_and(|at| at.elapsed() < WATCH_EVERY) || self.memory.usage().ram == 0 {
            return Usage::default();
        }
        let Some((used, total)) = graft_workers::host::ram() else {
            return Usage::default();
        };
        let free = total.saturating_sub(used);
        let wanted = self.config.results.keep_free.saturating_sub(free);
        if wanted == 0 {
            return Usage::default();
        }
        let gone = self.memory.relieve(wanted);
        if gone.entries > 0 {
            *last = Some(Instant::now());
            self.log(
                "info",
                "cache",
                format!(
                    "the system has {} of memory left: dropped the {} oldest cached result(s) ({})",
                    memory_label(free),
                    gone.entries,
                    memory_label(gone.ram)
                ),
            );
        }
        gone
    }

    /// The cached results changed: tells who shows the memory picture.
    pub(crate) fn results_changed(&self) {
        let _ = self.mem_tx.send(self.memory_state());
    }
}

/// Watches the memory other programs leave, also while no job runs.
async fn watch_memory(inner: std::sync::Weak<Inner>) {
    let mut tick = tokio::time::interval(WATCH_EVERY);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        let Some(inner) = inner.upgrade() else { break };
        if inner.relieve().entries > 0 {
            inner.results_changed();
        }
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.config.temp_dir);
    }
}

pub struct Runtime {
    pub config: RuntimeConfig,
    /// The installed plugins; replaced as a whole by a plugin reload.
    pub nodes: Arc<SharedRegistry>,
    pub models: Arc<ModelRegistry>,
    pub workers: Arc<WorkerPool>,
    pub(crate) inner: Arc<Inner>,
}

impl Runtime {
    pub fn new(
        config: RuntimeConfig,
        nodes: Arc<NodeRegistry>,
        models: Arc<ModelRegistry>,
        workers: Arc<WorkerPool>,
    ) -> Self {
        let nodes = Arc::new(SharedRegistry::new((*nodes).clone()));
        Self::with_registry(config, nodes, models, workers)
    }

    /// A runtime over a registry the caller keeps a handle to (the engine swaps it on a plugin reload).
    pub fn with_registry(
        config: RuntimeConfig,
        nodes: Arc<SharedRegistry>,
        models: Arc<ModelRegistry>,
        workers: Arc<WorkerPool>,
    ) -> Self {
        let events = Fanout::default();
        let (memory, _) = broadcast::channel(64);
        for dir in [&config.outputs_dir, &config.temp_dir, &config.cache_dir] {
            let _ = std::fs::create_dir_all(dir);
        }
        let session_lock = crate::session::claim(&config.temp_dir);
        let disk = DiskCache::new(config.cache_dir.clone(), config.disk_cache_bytes);
        disk.clean_unfinished(|pid| {
            let other = config.temp_dir.with_file_name(format!("session-{pid}"));
            pid != std::process::id() && crate::session::held(&other)
        });
        let limits = StorageLimits {
            temp: config.temp_bytes,
            cache: config.disk_cache_bytes,
            keep_free: config.keep_free_bytes,
        };
        let (gone, released) = mpsc::unbounded_channel();
        let inner = Arc::new(Inner {
            memory: Arc::new(MemoryCache::new(config.results)),
            gone,
            relieved: Mutex::default(),
            disk,
            storage: Storage::new(config.temp_dir.clone(), limits, config.pause_below),
            asked_pause: Mutex::default(),
            last_failure: Mutex::default(),
            ledger: EffectsLedger::open(config.ledger_path.clone()),
            hashes: graft_compile::InputDir::new(PathBuf::new()),
            records: Arc::new(crate::Records::open(
                config.records_dir.clone(),
                config.details_file,
            )),
            saved: crate::exec::saved::SavedOutputs::open(
                config.cache_dir.join("saved-outputs.jsonl"),
            ),
            config: config.clone(),
            nodes: nodes.clone(),
            models: models.clone(),
            pool: workers.clone(),
            events,
            mem_tx: memory,
            gpu: Arc::new(Semaphore::new(1)),
            turns: Arc::default(),
            assistant: Default::default(),
            jobs: Mutex::default(),
            ended: Mutex::default(),
            unstarted: Mutex::default(),
            with_manifest: Mutex::default(),
            with_log: Mutex::default(),
            batches: Default::default(),
            warned: Mutex::default(),
            queue: Mutex::default(),
            queue_wake: Notify::new(),
            seeds: Mutex::default(),
            held_seeds: Mutex::default(),
            scheds: Mutex::default(),
            live: Mutex::default(),
            rust_nodes: Mutex::default(),
            mender: Mutex::default(),
            task_seq: AtomicU64::new(0),
            job_seq: AtomicU64::new(0),
            outputs_dir: Mutex::new(config.outputs_dir.clone()),
            _session_lock: session_lock,
        });
        let rt = Self {
            config,
            nodes,
            models,
            workers,
            inner,
        };
        rt.plan_environments();
        rt.forward_worker_events();
        crate::memory::forward(&rt.inner);
        tokio::spawn(crate::queue::dispatch(rt.inner.clone()));
        tokio::spawn(crate::hold::release(Arc::downgrade(&rt.inner), released));
        tokio::spawn(watch_memory(Arc::downgrade(&rt.inner)));
        tokio::spawn(crate::storage::watch(Arc::downgrade(&rt.inner)));
        rt
    }

    /// Where jobs outside a project save their files.
    pub fn outputs_dir(&self) -> PathBuf {
        self.inner.outputs_dir()
    }

    /// The folder of this session: its previews, and the files nodes hand on.
    pub fn session_dir(&self) -> &std::path::Path {
        &self.inner.config.temp_dir
    }

    /// Jobs that start from now on save there.
    pub fn set_outputs_dir(&self, dir: PathBuf) {
        *crate::lock(&self.inner.outputs_dir) = dir;
    }

    /// Plans the worker environments of the registry's plugins (again after plugin changes). A plugin that cannot run
    /// beside those it requires leaves the registry, with the reason.
    pub fn plan_environments(&self) {
        let nodes = self.nodes.get();
        let plugins: Vec<(PluginManifest, PathBuf)> = nodes
            .plugins()
            .filter_map(|p| Some(((*p.manifest).clone(), p.root.clone()?)))
            .collect();
        self.workers.envs.plan(&plugins);
        let off: Vec<(PluginName, String)> = self
            .workers
            .envs
            .turned_off()
            .into_iter()
            .map(|(name, reason)| (PluginName::new(&name), reason))
            .collect();
        if !off.is_empty() {
            self.nodes.update(|nodes| nodes.without(&off));
        }
    }

    /// The worker environment of each Python plugin (`CompileOptions.environments`).
    pub fn environments(&self) -> BTreeMap<PluginName, String> {
        self.nodes
            .get()
            .plugins()
            .filter_map(|p| {
                Some((
                    p.manifest.name.clone(),
                    self.workers.envs.env_of(p.manifest.name.as_str())?.0,
                ))
            })
            .collect()
    }

    /// The implementation hash of each plugin (`CompileOptions.impl_hashes`).
    pub fn impl_hashes(&self) -> BTreeMap<PluginName, String> {
        self.nodes
            .get()
            .plugins()
            .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
            .collect()
    }

    fn forward_worker_events(&self) {
        let mut life = self.workers.subscribe();
        let me = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            while let Some((env, state)) = life.recv().await {
                let Some(inner) = me.upgrade() else { break };
                if matches!(
                    state,
                    WorkerLifecycle::Crashed { .. }
                        | WorkerLifecycle::Stopped
                        | WorkerLifecycle::Disabled
                ) {
                    inner.worker_gone(&env);
                    // Its models are gone with it.
                    let _ = inner.mem_tx.send(inner.memory_state());
                }
                inner.events.send(RunEvent::WorkerState {
                    env: env.0.clone(),
                    state: state.to_string(),
                });
            }
        });
        let mut logs = self.workers.subscribe_logs();
        let me = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            while let Some((env, line)) = logs.recv().await {
                let Some(inner) = me.upgrade() else { break };
                inner.log("info", &format!("worker:{env}"), line);
            }
        });
    }

    /// Increment seeds are committed to this store when a job is compiled, and given back when it never starts.
    pub fn set_seed_state(&self, seeds: Arc<JsonSeedState>) {
        *crate::lock(&self.inner.seeds) = Some(seeds);
    }

    /// Extra Rust node implementations, looked up before `graft.std` (built-in plugins of the app).
    pub fn set_rust_nodes(
        &self,
        f: impl Fn(&str) -> Option<&'static RustNode> + Send + Sync + 'static,
    ) {
        *crate::lock(&self.inner.rust_nodes) = Some(Arc::new(f));
    }

    /// Asked when a worker did not start: whether something was put right, so that it is worth one more try.
    pub fn set_mender(
        &self,
        f: impl Fn() -> futures::future::BoxFuture<'static, bool> + Send + Sync + 'static,
    ) {
        *crate::lock(&self.inner.mender) = Some(Arc::new(f));
    }

    pub fn subscribe(&self) -> mpsc::UnboundedReceiver<RunEvent> {
        self.inner.events.subscribe()
    }

    /// Queues a job whose workflow nobody looked at: what its runs need is known once the first is compiled.
    pub fn enqueue(&self, job: JobSpec) -> JobId {
        self.enqueue_as(job, None)
    }

    /// Queues a job. `outline`: what the check before it showed; the runs of a request share it.
    pub fn enqueue_as(&self, job: JobSpec, outline: Option<Arc<crate::RunOutline>>) -> JobId {
        let id = job.job.clone();
        let job_batch = job.batch.clone();
        let mut state = JobState::new(id.clone(), job.title.clone(), job.priority);
        state.batch = job.batch.as_ref().map(|b| b.first.clone());
        state.place.clone_from(&job.batch);
        state.by.clone_from(&job.by);
        crate::lock(&state.snap).values.clone_from(&job.values);
        self.inner.batches.joined(&state);
        let state = Arc::new(state);
        crate::lock(&self.inner.jobs).insert(id.clone(), state.clone());
        let files = job.files.iter().map(PathBuf::as_path);
        self.inner.storage.reads(&id, files);
        let ask = Ask {
            job: id.clone(),
            priority: state.priority,
            seq: self.inner.job_seq.fetch_add(1, Ordering::Relaxed),
            lane: Lane {
                batch: state.batch.clone(),
                doc: job.doc.clone(),
            },
            worker: true,
            begun: false,
        };
        {
            let mut queue = crate::lock(&self.inner.queue);
            let outline = outline.or_else(|| self.inner.batches.outline(state.batch.as_ref()?));
            let worker = outline.as_ref().map(|o| o.needs_worker());
            *crate::lock(&state.outline) = outline;
            queue.push(Queued { spec: job, state });
            self.inner.turns.place(ask, worker);
        }
        self.inner.events.send(RunEvent::JobQueued {
            job: id.clone(),
            batch: job_batch,
        });
        self.inner.queue_wake.notify_one();
        id
    }

    /// Runs one step of the assistant in the core's worker, behind every job (`step`).
    pub fn run_step(&self, req: crate::StepRequest) -> crate::StepRun {
        let (out, run) = crate::StepRun::scripted();
        tokio::spawn(crate::step::drive(self.inner.clone(), req, out));
        run
    }

    /// Queued tasks dropped; running worker tasks get `Cancel` (kill after grace); Rust tasks stop
    /// between items. Produced values stay cached.
    pub fn cancel(&self, job: &JobId) {
        self.cancel_all(std::slice::from_ref(job));
    }

    /// As [`Self::cancel_all`], for runs that are made again later: the seeds of those that had not started stay
    /// theirs, and the runs after them count past them.
    pub fn stop_all(&self, jobs: &[JobId]) {
        {
            let known = crate::lock(&self.inner.jobs);
            for state in jobs.iter().filter_map(|j| known.get(j)) {
                state.stopped.store(true, Ordering::SeqCst);
            }
        }
        self.cancel_all(jobs);
    }

    /// The run `new` is the stopped run `old` made again: its seeds are its own again, and it gives them back when it is
    /// cancelled before it starts.
    pub fn take_over_seeds(&self, old: &JobId, new: &JobId) {
        let Some(taken) = crate::lock(&self.inner.held_seeds).remove(old) else {
            return;
        };
        if let Some(state) = crate::lock(&self.inner.jobs).get(new) {
            *crate::lock(&state.seeds) = Some(taken);
        }
    }

    /// These stopped runs are not made again: their seeds are free, unless a later run counted on already.
    pub fn give_up_seeds(&self, jobs: &[JobId]) {
        let Some(seeds) = crate::lock(&self.inner.seeds).clone() else {
            return;
        };
        let mut held = crate::lock(&self.inner.held_seeds);
        for taken in jobs.iter().filter_map(|j| held.remove(j)) {
            seeds.give_back(&taken);
        }
    }

    /// Cancels these jobs at once: none of them starts because one before it was cancelled first.
    pub fn cancel_all(&self, jobs: &[JobId]) {
        let states: Vec<Arc<JobState>> = {
            let known = crate::lock(&self.inner.jobs);
            jobs.iter().filter_map(|j| known.get(j).cloned()).collect()
        };
        let gone: BTreeSet<&JobId> = states.iter().map(|s| &s.id).collect();
        let mut waited = Vec::new();
        {
            // No other job is compiled before all of them are gone and their seeds are back.
            let mut queue = crate::lock(&self.inner.queue);
            for state in &states {
                state.cancel.cancel(CancelReason::User);
            }
            queue.retain(|j| {
                let stays = !gone.contains(&j.state.id);
                if !stays {
                    waited.push(j.state.clone());
                }
                stays
            });
            let left: BTreeSet<JobId> = self.inner.turns.leave(&gone).into_iter().collect();
            for state in states.iter().filter(|s| left.contains(&s.id)) {
                self.inner.give_back_seeds(state);
            }
        }
        for state in waited {
            crate::queue::finish_unstarted(&self.inner, &state, JobStatus::Cancelled, None);
        }
        self.inner.queue_wake.notify_one();
        self.inner.forget_fault();
    }

    pub fn snapshot(&self, job: &JobId) -> Option<JobSnapshot> {
        let snap = crate::lock(&self.inner.jobs).get(job)?.snapshot();
        let mut snap = self.told(snap);
        crate::storage::mark_removed(&mut snap.outputs);
        Some(snap)
    }

    pub fn jobs(&self) -> Vec<JobSnapshot> {
        let jobs: Vec<Arc<JobState>> = crate::lock(&self.inner.jobs).values().cloned().collect();
        jobs.iter().map(|s| self.told(s.snapshot())).collect()
    }

    /// With why it waits.
    fn told(&self, mut snap: JobSnapshot) -> JobSnapshot {
        if snap.status == JobStatus::Queued {
            snap.paused = self.queue_pause().map(|p| p.message);
        }
        snap
    }

    /// Waits until the job has finished and returns its final snapshot.
    pub async fn wait(&self, job: &JobId) -> Option<JobSnapshot> {
        let state = crate::lock(&self.inner.jobs).get(job).cloned()?;
        let mut rx = state.status.subscribe();
        let _ = rx
            .wait_for(|s| {
                matches!(
                    s,
                    JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled
                )
            })
            .await;
        Some(state.snapshot())
    }

    /// The one-click fix offered for a failed job (out of memory: a more conservative memory mode).
    pub fn failure_fix(&self, job: &JobId) -> Option<Transaction> {
        crate::lock(&self.inner.jobs)
            .get(job)
            .and_then(|s| crate::lock(&s.fix).clone())
    }

    /// The run manifest of a finished job.
    pub fn manifest(&self, job: &JobId) -> Option<crate::RunManifest> {
        crate::lock(&self.inner.jobs)
            .get(job)
            .and_then(|s| crate::lock(&s.manifest).clone())
    }

    /// Whether a job of this session can still be named.
    pub fn knows(&self, job: &JobId) -> bool {
        crate::lock(&self.inner.jobs).contains_key(job)
    }

    /// What made each output (`crate::records::details`).
    pub fn records(&self) -> &Arc<crate::Records> {
        &self.inner.records
    }

    /// Manifests that lay beside outputs are in the records now: the finished jobs name those.
    pub fn details_taken_in(&self) {
        let jobs: Vec<_> = crate::lock(&self.inner.jobs).values().cloned().collect();
        for job in jobs {
            for o in &mut crate::lock(&job.snap).outputs {
                if !o.manifest.exists()
                    && let Some(plain) = self.inner.records.plain_of(&o.path)
                {
                    o.manifest = crate::records::present(&plain);
                }
            }
        }
    }

    pub fn ledger(&self) -> Vec<LedgerEntry> {
        self.inner.ledger.entries()
    }

    /// (entries, bytes) of the disk cache and the number of memory-cache entries.
    pub fn cache_usage(&self) -> ((usize, u64), usize) {
        (self.inner.disk.usage(), self.inner.memory.usage().entries)
    }

    /// VRAM and RAM used / total and every resident model, from the live workers' last reports.
    pub fn memory_state(&self) -> crate::memory::MemoryState {
        self.inner.memory_state()
    }

    /// New bounds of the results kept in memory hold at once: what is over them goes, except what a job needs.
    pub fn set_result_limits(&self, limits: ResultLimits) {
        self.inner.memory.set_limits(limits);
        let _ = self.inner.mem_tx.send(self.inner.memory_state());
    }

    /// The memory picture after every worker report and worker stop (status bar, resident-model card).
    pub fn subscribe_memory(&self) -> broadcast::Receiver<crate::memory::MemoryState> {
        self.inner.mem_tx.subscribe()
    }

    /// Free VRAM in every live worker (`offload` | `unload` | `trim` to `target_free` bytes free).
    pub async fn free_vram(
        &self,
        mode: graft_protocol::FreeMode,
        target_free: Option<u64>,
    ) -> Result<crate::memory::FreeReport, String> {
        let report = self.inner.free_vram(mode, target_free).await;
        let _ = self.inner.mem_tx.send(self.inner.memory_state());
        report
    }

    /// Unload every model not in use from every live worker (kept-loaded ones too); says what went and what
    /// still takes memory.
    pub async fn unload_all(&self) -> Result<crate::memory::UnloadReport, String> {
        let report = self.inner.unload_all().await;
        self.inner.results_changed();
        report
    }

    /// Drop every cached result no running job needs; the next run computes those steps again.
    pub async fn clear_results(&self) -> crate::memory::ClearReport {
        self.inner.clear_results().await
    }

    /// Unload one resident model (`ResidentModel.env` and `.key`); `false` when its worker is not running.
    pub async fn unload_model(&self, env: &str, key: &str) -> Result<bool, String> {
        self.inner.unload_model(&EnvId(env.to_owned()), key).await
    }

    /// Stop every worker (application exit) and remove the session folder (previews).
    pub async fn shutdown(&self) {
        self.workers.shutdown().await;
        // Retried on Windows: a worker that just exited releases its temp files a moment later.
        let _ = graft_types::fs_util::remove_dir_all(&self.config.temp_dir);
    }
}

#[cfg(test)]
#[path = "runtime_tests.rs"]
mod tests;
