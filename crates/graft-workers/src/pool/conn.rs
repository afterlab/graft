//! One live worker connection: routing of worker frames to tasks and requests, lifecycle, ping and
//! idle supervision, cancel with kill fallback, and the clean failure of everything in flight when
//! the process ends.

use super::types::*;
use crate::{
    env::{EnvId, EnvManager},
    fanout::Fanout,
    lock,
    transfer::TransferState,
};
use graft_protocol::*;
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        mpsc as std_mpsc,
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot, watch};

/// Lines kept for crash reports (contract: last 200).
pub(crate) const STDERR_RING: usize = 200;
/// Lines attached to a failed task and to `Crashed`.
pub(crate) const STDERR_DETAIL: usize = 20;

/// Pool-wide parts every connection uses.
pub(crate) struct Shared {
    pub config: WorkersConfig,
    /// Told when repeated crashes disable an environment (`EnvState::Disabled`).
    pub envs: Arc<EnvManager>,
    pub lifecycle: Fanout<(EnvId, WorkerLifecycle)>,
    pub logs: Fanout<(EnvId, String)>,
    /// Every `model_state` a worker reports (status bar, resident-model card).
    pub models: Fanout<(EnvId, ModelState)>,
}

/// Crash history of one environment: backoff 1 s → 2 s → 5 s, three crashes in 60 s disable it.
#[derive(Default)]
pub(crate) struct CrashStats {
    pub recent: VecDeque<Instant>,
    pub consecutive: u32,
    pub last: Option<Instant>,
    pub disabled: bool,
}

impl CrashStats {
    pub(crate) const WINDOW: Duration = Duration::from_secs(60);
    pub(crate) const LIMIT: usize = 3;

    /// Remaining wait before the next start.
    pub(crate) fn backoff(&self) -> Duration {
        let delay = match self.consecutive {
            0 => return Duration::ZERO,
            1 => Duration::from_secs(1),
            2 => Duration::from_secs(2),
            _ => Duration::from_secs(5),
        };
        self.last
            .map_or(Duration::ZERO, |t| delay.saturating_sub(t.elapsed()))
    }

    /// Record a crash; true when this one disables the environment.
    fn record(&mut self) -> bool {
        let now = Instant::now();
        self.recent.push_back(now);
        while self
            .recent
            .front()
            .is_some_and(|t| now.duration_since(*t) > Self::WINDOW)
        {
            self.recent.pop_front();
        }
        self.consecutive += 1;
        self.last = Some(now);
        if self.recent.len() >= Self::LIMIT && !self.disabled {
            self.disabled = true;
            return true;
        }
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Intent {
    /// Any exit is a crash.
    Run,
    /// Shutdown or idle stop requested by the host.
    Stop,
    /// Killed because this task ignored its cancel for the whole grace period.
    CancelKill(TaskId),
}

struct TaskSlot {
    events: mpsc::UnboundedSender<TaskEvent>,
    done: Option<oneshot::Sender<TaskOutcome>>,
    cancel_requested: bool,
}

type ReqReply = oneshot::Sender<Result<WorkerMsg, ErrorInfo>>;

struct State {
    lifecycle: WorkerLifecycle,
    phase: StartPhase,
    last_line: Option<String>,
    tasks: BTreeMap<TaskId, TaskSlot>,
    reqs: HashMap<ReqId, ReqReply>,
    handshake: Option<mpsc::UnboundedSender<WorkerMsg>>,
    hello: Option<Hello>,
    models: Option<ModelState>,
    last_pong: Instant,
    last_ping: Instant,
    last_activity: Instant,
    intent: Intent,
    exit: Option<(Option<i32>, String)>,
    next_req: ReqId,
    next_nonce: u64,
}

pub(crate) struct Conn {
    pub env: EnvId,
    pub worker_id: String,
    pub pid: u32,
    shared: Arc<Shared>,
    stats: Arc<Mutex<CrashStats>>,
    st: Mutex<State>,
    frames: std_mpsc::Sender<Vec<u8>>,
    kill: Arc<AtomicBool>,
    max_frame: AtomicU32,
    host_values: AtomicU64,
    /// Chunk streams, the host's shared-memory segments and their pool (see `transfer`).
    pub(crate) xfer: TransferState,
    stderr: Mutex<VecDeque<String>>,
    dead: watch::Sender<bool>,
    started: Instant,
}

impl Conn {
    pub(crate) fn new(
        env: EnvId,
        worker_id: String,
        shm_prefix: &str,
        pid: u32,
        shared: Arc<Shared>,
        stats: Arc<Mutex<CrashStats>>,
        handshake: mpsc::UnboundedSender<WorkerMsg>,
        frames: std_mpsc::Sender<Vec<u8>>,
        kill: Arc<AtomicBool>,
    ) -> Self {
        let now = Instant::now();
        let st = State {
            lifecycle: WorkerLifecycle::Starting(StartupProgress {
                phase: StartPhase::Launching,
                elapsed_ms: 0,
                last_line: None,
            }),
            phase: StartPhase::Launching,
            last_line: None,
            tasks: BTreeMap::new(),
            reqs: HashMap::new(),
            handshake: Some(handshake),
            hello: None,
            models: None,
            last_pong: now,
            last_ping: now,
            last_activity: now,
            intent: Intent::Run,
            exit: None,
            next_req: 0,
            next_nonce: 0,
        };
        Self {
            env,
            xfer: TransferState::new(shm_prefix, &worker_id),
            worker_id,
            pid,
            shared,
            stats,
            st: Mutex::new(st),
            frames,
            kill,
            max_frame: AtomicU32::new(DEFAULT_MAX_FRAME),
            host_values: AtomicU64::new(1),
            stderr: Mutex::new(VecDeque::with_capacity(STDERR_RING)),
            dead: watch::channel(false).0,
            started: now,
        }
    }

    fn set_lifecycle(&self, st: &mut State, next: WorkerLifecycle) {
        st.lifecycle = next.clone();
        self.shared.lifecycle.send((self.env.clone(), next));
    }

    pub(crate) fn lifecycle(&self) -> WorkerLifecycle {
        lock(&self.st).lifecycle.clone()
    }

    pub(crate) fn config(&self) -> &WorkersConfig {
        &self.shared.config
    }

    pub(crate) fn hello(&self) -> Option<Hello> {
        lock(&self.st).hello.clone()
    }

    pub(crate) fn models(&self) -> Option<ModelState> {
        lock(&self.st).models.clone()
    }

    pub(crate) fn is_dead(&self) -> bool {
        *self.dead.borrow()
    }

    /// Mark the worker used now; false when it no longer takes work (stopping or gone).
    pub(crate) fn touch(&self) -> bool {
        let mut st = lock(&self.st);
        let accepting = st.intent == Intent::Run && st.exit.is_none();
        if accepting {
            st.last_activity = Instant::now();
        }
        accepting
    }

    /// A host-side line for the log console (`worker:<env>`), e.g. why a worker was killed.
    pub(crate) fn note(&self, text: &str) {
        tracing::info!(target: "graft::worker", env = %self.env, "{text}");
        self.shared
            .logs
            .send((self.env.clone(), format!("host: {text}")));
    }

    pub(crate) fn stderr_tail(&self, n: usize) -> Vec<String> {
        let ring = lock(&self.stderr);
        ring.iter()
            .skip(ring.len().saturating_sub(n))
            .cloned()
            .collect()
    }

    // ---- writing ----

    pub(crate) fn send(&self, msg: &HostMsg) -> Result<(), WorkerError> {
        let bytes = encode(msg).map_err(|e| WorkerError::Protocol(e.to_string()))?;
        let max = self.max_frame.load(Ordering::Relaxed) as usize;
        if bytes.len() - 4 > max {
            return Err(WorkerError::Protocol(format!(
                "a {} byte frame exceeds the worker's limit of {max}",
                bytes.len() - 4
            )));
        }
        self.frames.send(bytes).map_err(|_| self.crash_error())
    }

    /// Ids for values the host imports. The top bit keeps them apart from worker-allocated ids.
    pub(crate) fn host_value_id(&self) -> ValueId {
        (1 << 63) | self.host_values.fetch_add(1, Ordering::Relaxed)
    }

    pub(crate) fn request_kill(&self) {
        self.kill.store(true, Ordering::SeqCst);
    }

    pub(crate) fn crash_error(&self) -> WorkerError {
        let exit = lock(&self.st).exit.as_ref().and_then(|e| e.0);
        WorkerError::Crashed {
            exit,
            last_stderr: self.stderr_tail(STDERR_DETAIL).join("\n"),
        }
    }

    // ---- start-up ----

    pub(crate) fn startup_tick(&self) {
        let mut st = lock(&self.st);
        if matches!(st.lifecycle, WorkerLifecycle::Starting(_)) {
            let progress = StartupProgress {
                phase: st.phase.clone(),
                elapsed_ms: self.started.elapsed().as_millis() as u64,
                last_line: st.last_line.clone(),
            };
            self.set_lifecycle(&mut st, WorkerLifecycle::Starting(progress));
        }
    }

    pub(crate) fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub(crate) fn on_hello(&self, hello: &Hello) {
        self.max_frame
            .store(hello.max_frame.min(DEFAULT_MAX_FRAME), Ordering::Relaxed);
        let mut st = lock(&self.st);
        st.hello = Some(hello.clone());
        st.phase = StartPhase::Handshake;
        drop(st);
        self.startup_tick();
    }

    pub(crate) fn on_ready(&self) {
        let mut st = lock(&self.st);
        st.handshake = None;
        st.last_activity = Instant::now();
        if st.intent == Intent::Run {
            self.set_lifecycle(&mut st, WorkerLifecycle::Ready);
        }
    }

    // ---- routing (reader thread) ----

    pub(crate) fn on_stderr(&self, line: &str) {
        {
            let mut ring = lock(&self.stderr);
            if ring.len() == STDERR_RING {
                ring.pop_front();
            }
            ring.push_back(line.to_string());
        }
        let phase = if line.contains("graft_worker: starting") {
            Some(StartPhase::Runtime)
        } else {
            line.split_once("graft_worker: importing plugin ")
                .map(|(_, name)| StartPhase::Plugin(name.trim().to_string()))
        };
        let changed = {
            let mut st = lock(&self.st);
            if matches!(st.lifecycle, WorkerLifecycle::Starting(_)) {
                st.last_line = Some(line.chars().take(200).collect());
                phase.is_some_and(|p| {
                    st.phase = p;
                    true
                })
            } else {
                false
            }
        };
        if changed {
            self.startup_tick();
        }
        if !self.shared.logs.is_empty() {
            self.shared.logs.send((self.env.clone(), line.to_string()));
        }
    }

    pub(crate) fn on_msg(&self, msg: WorkerMsg) {
        let mut st = lock(&self.st);
        match msg {
            WorkerMsg::Hello(_) | WorkerMsg::Ready(_) | WorkerMsg::InitFailed { .. } => {
                match &st.handshake {
                    Some(tx) => {
                        let _ = tx.send(msg);
                    }
                    None => {
                        drop(st);
                        self.note("ignoring a handshake frame after start-up");
                    }
                }
            }
            WorkerMsg::Started { task } => Self::emit(&st, task, TaskEvent::Started),
            WorkerMsg::Progress(p) => Self::emit(&st, p.task, TaskEvent::Progress(p)),
            WorkerMsg::Preview(p) => Self::emit(&st, p.task, TaskEvent::Preview(p)),
            WorkerMsg::Log(line) => {
                if let Some(task) = line.task {
                    Self::emit(&st, task, TaskEvent::Log(line.clone()));
                }
                drop(st);
                let logger = line.logger.as_deref().unwrap_or("worker");
                self.shared.logs.send((
                    self.env.clone(),
                    format!("[{}] {logger}: {}", line.level, line.message),
                ));
            }
            WorkerMsg::Result {
                task,
                outputs,
                stats,
            } => {
                lock(&self.stats).consecutive = 0;
                self.finish(&mut st, task, TaskOutcome::Done { outputs, stats });
            }
            WorkerMsg::Failed { task, error } => {
                self.finish(&mut st, task, TaskOutcome::Failed(error))
            }
            WorkerMsg::Cancelled { task } => self.finish(&mut st, task, TaskOutcome::Cancelled),
            WorkerMsg::Exported { req, .. } | WorkerMsg::Imported { req, .. } => {
                if let Some(tx) = st.reqs.remove(&req) {
                    let _ = tx.send(Ok(msg));
                }
            }
            WorkerMsg::ReqError { req, error } => {
                self.xfer.drop_stream(req);
                if let Some(tx) = st.reqs.remove(&req) {
                    let _ = tx.send(Err(error));
                }
            }
            WorkerMsg::ModelState(state) => {
                if let Some(tx) = state.reply_to.and_then(|r| st.reqs.remove(&r)) {
                    let _ = tx.send(Ok(WorkerMsg::ModelState(state.clone())));
                }
                st.models = Some(state.clone());
                drop(st);
                self.shared.models.send((self.env.clone(), state));
            }
            WorkerMsg::Pong { .. } => {
                st.last_pong = Instant::now();
                if matches!(st.lifecycle, WorkerLifecycle::Unresponsive) {
                    let next = Self::busy_state(&st);
                    self.set_lifecycle(&mut st, next);
                }
            }
            WorkerMsg::Chunk(chunk) => {
                drop(st);
                if let Err(why) = self.xfer.on_chunk(chunk) {
                    self.note(&format!("dropped a chunk: {why}"));
                }
            }
            WorkerMsg::TransferDone { segment } => {
                drop(st);
                if !self.xfer.on_worker_done(&segment) {
                    self.note(&format!(
                        "transfer_done for a segment that is not in flight: {segment}"
                    ));
                }
            }
            WorkerMsg::Bye => {}
        }
    }

    fn emit(st: &State, task: TaskId, event: TaskEvent) {
        if let Some(slot) = st.tasks.get(&task) {
            let _ = slot.events.send(event);
        }
    }

    fn busy_state(st: &State) -> WorkerLifecycle {
        match st.tasks.keys().next() {
            Some(&task) => WorkerLifecycle::Busy { task },
            None => WorkerLifecycle::Ready,
        }
    }

    fn finish(&self, st: &mut State, task: TaskId, outcome: TaskOutcome) {
        let Some(mut slot) = st.tasks.remove(&task) else {
            return;
        };
        if let Some(done) = slot.done.take() {
            let _ = done.send(outcome);
        }
        st.last_activity = Instant::now();
        if matches!(
            st.lifecycle,
            WorkerLifecycle::Busy { .. } | WorkerLifecycle::Unresponsive
        ) {
            let next = Self::busy_state(st);
            self.set_lifecycle(st, next);
        }
    }

    // ---- work ----

    pub(crate) async fn execute(
        &self,
        req: Execute,
        events: mpsc::UnboundedSender<TaskEvent>,
    ) -> Result<TaskOutcome, WorkerError> {
        let task = req.task;
        let (tx, rx) = oneshot::channel();
        {
            let mut st = lock(&self.st);
            if st.intent != Intent::Run || st.exit.is_some() {
                return Err(WorkerError::Stopped);
            }
            if st.tasks.contains_key(&task) {
                return Err(WorkerError::Protocol(format!(
                    "task {task} is already running on this worker"
                )));
            }
            let now = Instant::now();
            st.last_activity = now;
            if st.tasks.is_empty() {
                st.last_pong = now;
                st.last_ping = now;
            }
            st.tasks.insert(
                task,
                TaskSlot {
                    events,
                    done: Some(tx),
                    cancel_requested: false,
                },
            );
            if matches!(st.lifecycle, WorkerLifecycle::Ready) {
                self.set_lifecycle(&mut st, WorkerLifecycle::Busy { task });
            }
        }
        if let Err(e) = self.send(&HostMsg::Execute(req)) {
            let info = ErrorInfo {
                kind: ErrorKind::Protocol,
                message: e.to_string(),
                detail: None,
                hint: None,
            };
            self.finish(&mut lock(&self.st), task, TaskOutcome::Failed(info));
        }
        rx.await.map_err(|_| self.crash_error())
    }

    /// Send `cancel`; if the task is still running after `cancel_grace`, kill the worker. The task
    /// then reports `Cancelled` (not a crash) and the next task starts a fresh worker.
    pub(crate) fn cancel(self: &Arc<Self>, task: TaskId, reason: CancelReason) {
        {
            let mut st = lock(&self.st);
            match st.tasks.get_mut(&task) {
                Some(slot) if !slot.cancel_requested => slot.cancel_requested = true,
                _ => return,
            }
        }
        let _ = self.send(&HostMsg::Cancel { task, reason });
        let me = Arc::clone(self);
        let grace = self.shared.config.cancel_grace;
        tokio::spawn(async move {
            if me.wait_dead(grace).await || !lock(&me.st).tasks.contains_key(&task) {
                return;
            }
            me.note(&format!(
                "task {task} did not stop within the {:.1} s cancel grace; killing the worker",
                grace.as_secs_f64()
            ));
            {
                let mut st = lock(&me.st);
                if st.intent == Intent::Run {
                    st.intent = Intent::CancelKill(task);
                }
                me.set_lifecycle(&mut st, WorkerLifecycle::Stopping);
            }
            me.request_kill();
        });
    }

    pub(crate) async fn request(
        &self,
        make: impl FnOnce(ReqId) -> HostMsg,
    ) -> Result<WorkerMsg, WorkerError> {
        self.request_with(|req, _| Ok(make(req))).await
    }

    /// Like `request`, but `make` may send frames first (chunks that precede an `import`) and
    /// returns the request message itself.
    pub(crate) async fn request_with(
        &self,
        make: impl FnOnce(ReqId, &Self) -> Result<HostMsg, WorkerError>,
    ) -> Result<WorkerMsg, WorkerError> {
        let (tx, rx) = oneshot::channel();
        let req = {
            let mut st = lock(&self.st);
            if st.exit.is_some() {
                return Err(WorkerError::Stopped);
            }
            st.next_req += 1;
            let req = st.next_req;
            st.reqs.insert(req, tx);
            req
        };
        if let Err(e) = make(req, self).and_then(|msg| self.send(&msg)) {
            lock(&self.st).reqs.remove(&req);
            self.xfer.drop_stream(req);
            return Err(e);
        }
        match rx.await {
            Ok(Ok(msg)) => Ok(msg),
            Ok(Err(info)) => Err(WorkerError::Request(info)),
            Err(_) => Err(self.crash_error()),
        }
    }

    // ---- stopping ----

    /// True once the process has ended (or `limit` passed: false).
    pub(crate) async fn wait_dead(&self, limit: Duration) -> bool {
        let mut rx = self.dead.subscribe();
        tokio::time::timeout(limit, rx.wait_for(|d| *d))
            .await
            .is_ok()
    }

    /// Cooperative `shutdown`, then kill after the grace period.
    pub(crate) async fn stop(&self) {
        let grace = self.shared.config.shutdown_grace;
        {
            let mut st = lock(&self.st);
            if st.exit.is_some() {
                return;
            }
            if st.intent == Intent::Run {
                st.intent = Intent::Stop;
            }
            self.set_lifecycle(&mut st, WorkerLifecycle::Stopping);
        }
        let _ = self.send(&HostMsg::Shutdown {
            grace_ms: grace.as_millis().min(u32::MAX as u128) as u32,
        });
        if !self.wait_dead(grace + Duration::from_secs(1)).await {
            self.note("no exit after the shutdown grace; killing the worker");
            self.request_kill();
            self.wait_dead(Duration::from_secs(10)).await;
        }
    }

    /// Pings while busy, `Unresponsive` after a silent stretch, idle shutdown. Ends with the process.
    pub(crate) async fn supervise(self: Arc<Self>) {
        let cfg = &self.shared.config;
        let tick = cfg
            .ping_interval
            .min(cfg.idle_timeout)
            .min(Duration::from_secs(1))
            .max(Duration::from_millis(50));
        let mut dead = self.dead.subscribe();
        loop {
            tokio::select! {
                _ = tokio::time::sleep(tick) => {}
                _ = dead.wait_for(|d| *d) => return,
            }
            let (ping, idle) = {
                let mut st = lock(&self.st);
                let now = Instant::now();
                if st.exit.is_some() || st.intent != Intent::Run {
                    return;
                }
                let mut ping = None;
                if !st.tasks.is_empty() {
                    if now.duration_since(st.last_ping) >= cfg.ping_interval {
                        st.last_ping = now;
                        st.next_nonce += 1;
                        ping = Some(st.next_nonce);
                    }
                    if now.duration_since(st.last_pong) > cfg.unresponsive_after
                        && matches!(st.lifecycle, WorkerLifecycle::Busy { .. })
                    {
                        self.set_lifecycle(&mut st, WorkerLifecycle::Unresponsive);
                    }
                }
                // A model the user keeps loaded holds the worker: its idle shutdown would drop it.
                let kept = st.models.as_ref().is_some_and(|m| {
                    m.entries
                        .iter()
                        .any(|e| e.residency == Residency::KeepLoaded)
                });
                let idle = !kept
                    && st.tasks.is_empty()
                    && st.reqs.is_empty()
                    && now.duration_since(st.last_activity) >= cfg.idle_timeout;
                (ping, idle)
            };
            if let Some(nonce) = ping {
                let _ = self.send(&HostMsg::Ping { nonce });
            }
            if idle {
                self.note(&format!(
                    "idle for {:.0} s; shutting the worker down",
                    cfg.idle_timeout.as_secs_f64()
                ));
                self.stop().await;
                return;
            }
        }
    }

    /// The process ended (waiter thread): fail everything in flight cleanly, record a crash.
    pub(crate) fn finalize(&self, status: Option<std::process::ExitStatus>) {
        let (code, how) = status
            .map(crate::platform::describe_exit)
            .unwrap_or((None, "unknown exit status".into()));
        let tail = self.stderr_tail(STDERR_DETAIL);
        let mut st = lock(&self.st);
        st.exit = Some((code, how.clone()));
        st.handshake = None;
        let intent = st.intent;
        let tasks = std::mem::take(&mut st.tasks);
        let reqs = std::mem::take(&mut st.reqs);
        let env = &self.env;
        let message = match intent {
            Intent::Run => {
                format!("The worker for environment {env} died ({how}) while running this task.")
            }
            Intent::CancelKill(t) => format!(
                "The worker was killed because task {t} did not stop within the cancel grace."
            ),
            Intent::Stop => "The worker was stopped before this task finished.".to_string(),
        };
        let crashed = |kind| ErrorInfo {
            kind,
            message: message.clone(),
            detail: Some(tail.join("\n")),
            hint: Some("The next run starts a new worker.".into()),
        };
        for (_, mut slot) in tasks {
            let outcome = if slot.cancel_requested {
                TaskOutcome::Cancelled
            } else {
                TaskOutcome::Failed(crashed(ErrorKind::WorkerCrashed))
            };
            if let Some(done) = slot.done.take() {
                let _ = done.send(outcome);
            }
        }
        for (_, tx) in reqs {
            let _ = tx.send(Err(crashed(ErrorKind::WorkerCrashed)));
        }
        let is_crash = intent == Intent::Run;
        let next = if is_crash {
            WorkerLifecycle::Crashed {
                exit: code,
                last_stderr: tail,
            }
        } else {
            WorkerLifecycle::Stopped
        };
        self.set_lifecycle(&mut st, next);
        drop(st);
        self.note(&format!("worker pid {} exited ({how})", self.pid));
        let swept = self.xfer.close();
        if swept > 0 {
            self.note(&format!(
                "removed {swept} shared-memory segment(s) the worker left behind"
            ));
        }
        if is_crash && lock(&self.stats).record() {
            self.note(&format!(
                "{} crashes within {} s: environment stopped until the next run",
                CrashStats::LIMIT,
                CrashStats::WINDOW.as_secs()
            ));
            self.shared.envs.set_disabled(&self.env, true);
            self.shared
                .lifecycle
                .send((self.env.clone(), WorkerLifecycle::Disabled));
        }
        self.dead.send_replace(true);
    }
}
