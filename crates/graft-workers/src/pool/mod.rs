//! Worker supervision: spawn on demand, handshake, framed IO, request routing, ping, cancel with
//! kill fallback, crash → fail tasks cleanly + lazy restart with backoff, idle shutdown.

pub(crate) mod conn;
#[cfg(feature = "fake")]
pub mod fake;
mod process;
mod startup;
mod types;

pub use types::*;

use crate::{
    env::{EnvId, EnvInfo, EnvManager, EnvState},
    fanout::Fanout,
    lock,
};
use conn::{Conn, CrashStats, Shared};
use graft_protocol::*;
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::sync::mpsc;

/// One environment's place in the pool: at most one live worker, its crash history, and a gate
/// so concurrent `ensure` calls start one worker, not several.
#[derive(Default)]
struct Slot {
    gate: tokio::sync::Mutex<()>,
    current: Mutex<Option<Arc<Conn>>>,
    stats: Arc<Mutex<CrashStats>>,
}

impl Slot {
    fn live(&self) -> Option<Arc<Conn>> {
        lock(&self.current).clone().filter(|c| !c.is_dead())
    }
}

pub struct WorkerPool {
    pub config: WorkersConfig,
    pub envs: Arc<EnvManager>,
    shared: Arc<Shared>,
    slots: Mutex<BTreeMap<EnvId, Arc<Slot>>>,
    shm_prefix: String,
    seq: AtomicU64,
    /// Stands in for every worker process (tests).
    #[cfg(feature = "fake")]
    pub fake: std::sync::OnceLock<fake::Script>,
    #[cfg(feature = "fake")]
    pub fake_features: std::sync::OnceLock<Vec<&'static str>>,
}

impl WorkerPool {
    pub fn new(config: WorkersConfig, envs: Arc<EnvManager>) -> Self {
        static STALE: std::sync::Once = std::sync::Once::new();
        STALE.call_once(|| {
            let swept = crate::shm::sweep_stale_hosts();
            if swept > 0 {
                tracing::info!(target: "graft::worker", "removed {swept} shared-memory segment(s) left by hosts that no longer run");
            }
        });
        let shared = Arc::new(Shared {
            config: config.clone(),
            envs: envs.clone(),
            lifecycle: Fanout::default(),
            logs: Fanout::default(),
            models: Fanout::default(),
            failed_plugins: Fanout::default(),
        });
        Self {
            config,
            envs,
            shared,
            slots: Mutex::default(),
            shm_prefix: format!("{}{}", crate::shm::HOST_PREFIX, std::process::id()),
            seq: AtomicU64::new(0),
            #[cfg(feature = "fake")]
            fake: std::sync::OnceLock::new(),
            #[cfg(feature = "fake")]
            fake_features: std::sync::OnceLock::new(),
        }
    }

    fn slot(&self, env: &EnvId) -> Arc<Slot> {
        lock(&self.slots).entry(env.clone()).or_default().clone()
    }

    /// Start (or reuse) the worker for an environment and wait for `Ready`. Before a new worker
    /// starts, the environment is checked against the current plugin inputs and built or rebuilt
    /// if it is missing or outdated; waits out the crash backoff; refuses a disabled environment.
    /// A worker already running keeps its environment: after a re-plan reports `Outdated`, use
    /// `sync_env` (stops the worker, then rebuilds).
    pub async fn ensure(&self, env: &EnvId) -> Result<WorkerHandle, WorkerError> {
        let slot = self.slot(env);
        let _gate = slot.gate.lock().await;
        if let Some(conn) = slot.live().filter(|c| c.touch()) {
            return Ok(WorkerHandle {
                env: env.clone(),
                conn,
            });
        }
        let backoff = {
            let stats = lock(&slot.stats);
            if stats.disabled
                || self
                    .envs
                    .info(env)
                    .is_some_and(|i| i.state == EnvState::Disabled)
            {
                return Err(WorkerError::Disabled);
            }
            stats.backoff()
        };
        if !backoff.is_zero() {
            tracing::info!(target: "graft::worker", env = %env, "restart backoff {backoff:?}");
            self.shared.logs.send((
                env.clone(),
                format!(
                    "host: restarting after a crash in {:.1} s",
                    backoff.as_secs_f64()
                ),
            ));
            tokio::time::sleep(backoff).await;
        }
        let worker_id = format!(
            "{}-{}",
            crate::shm::sanitize(&env.0),
            self.seq.fetch_add(1, Ordering::Relaxed) + 1
        );
        #[cfg(feature = "fake")]
        if let Some(script) = self.fake.get() {
            let conn = fake::launch(
                script.clone(),
                self.fake_features.get(),
                env,
                worker_id,
                &self.shm_prefix,
                &self.shared,
                &slot.stats,
            );
            *lock(&slot.current) = Some(conn.clone());
            return Ok(WorkerHandle {
                env: env.clone(),
                conn,
            });
        }
        let info = self.env_ready(env).await?;
        let (conn, failed) = startup::launch(startup::LaunchArgs {
            shared: &self.shared,
            stats: &slot.stats,
            info: &info,
            worker_id,
            shm_prefix: &self.shm_prefix,
        })
        .await?;
        *lock(&slot.current) = Some(conn.clone());
        if !failed.is_empty() {
            self.shared.failed_plugins.send((env.clone(), failed));
        }
        Ok(WorkerHandle {
            env: env.clone(),
            conn,
        })
    }

    /// The environment as the next worker uses it. `EnvManager::ensure` runs every time: it is a
    /// hash comparison when nothing changed and a rebuild when the plugins' inputs did, so a worker
    /// never starts in a stale environment and never records an old lock hash.
    async fn env_ready(&self, env: &EnvId) -> Result<EnvInfo, WorkerError> {
        match self.envs.info(env) {
            Some(info) if info.kind != graft_types::WorkerKind::Python => {
                Err(WorkerError::Unsupported(info.kind))
            }
            Some(_) => Ok(self.envs.ensure(env).await?),
            None => Err(crate::env::EnvError::Unknown(env.clone()).into()),
        }
    }

    pub fn workers(&self) -> Vec<WorkerInfo> {
        let slots = lock(&self.slots);
        slots
            .iter()
            .filter_map(|(env, slot)| {
                let conn = lock(&slot.current).clone();
                let disabled = lock(&slot.stats).disabled;
                match conn {
                    Some(c) => {
                        let state = if disabled {
                            WorkerLifecycle::Disabled
                        } else {
                            c.lifecycle()
                        };
                        Some(WorkerInfo {
                            env: env.clone(),
                            pid: Some(c.pid),
                            state,
                            hello: c.hello(),
                            models: c.models(),
                        })
                    }
                    None if disabled => Some(WorkerInfo {
                        env: env.clone(),
                        pid: None,
                        state: WorkerLifecycle::Disabled,
                        hello: None,
                        models: None,
                    }),
                    None => None,
                }
            })
            .collect()
    }

    /// Lifecycle changes for the UI and the scheduler.
    pub fn subscribe(&self) -> mpsc::UnboundedReceiver<(EnvId, WorkerLifecycle)> {
        self.shared.lifecycle.subscribe()
    }

    /// Worker stderr lines, worker log frames and host notes, for the log console (`worker:<env>`).
    pub fn subscribe_logs(&self) -> mpsc::UnboundedReceiver<(EnvId, String)> {
        self.shared.logs.subscribe()
    }

    /// Every `model_state` a worker reports, with its environment (after each task, on residency changes
    /// and in answer to model commands).
    pub fn subscribe_models(&self) -> mpsc::UnboundedReceiver<(EnvId, ModelState)> {
        self.shared.models.subscribe()
    }

    /// The plugins a worker could not load at its start, with the reason. The worker runs without them.
    pub fn subscribe_failed_plugins(&self) -> mpsc::UnboundedReceiver<(EnvId, Vec<PluginFailure>)> {
        self.shared.failed_plugins.subscribe()
    }

    /// The live worker of an environment, when one is running (never starts one).
    pub fn live(&self, env: &EnvId) -> Option<WorkerHandle> {
        let slot = lock(&self.slots).get(env).cloned()?;
        slot.live().map(|conn| WorkerHandle {
            env: env.clone(),
            conn,
        })
    }

    /// Every environment with a live worker.
    pub fn live_envs(&self) -> Vec<EnvId> {
        lock(&self.slots)
            .iter()
            .filter(|(_, s)| s.live().is_some())
            .map(|(e, _)| e.clone())
            .collect()
    }

    /// The last stderr lines of the environment's current (or last) worker; up to 200.
    pub fn stderr_tail(&self, env: &EnvId) -> Vec<String> {
        let slot = lock(&self.slots).get(env).cloned();
        slot.and_then(|s| lock(&s.current).clone())
            .map(|c| c.stderr_tail(conn::STDERR_RING))
            .unwrap_or_default()
    }

    /// Cooperative `Shutdown`, then kill after the grace period.
    pub async fn stop(&self, env: &EnvId) {
        let slot = self.slot(env);
        let _gate = slot.gate.lock().await;
        let conn = lock(&slot.current).clone();
        if let Some(conn) = conn {
            conn.stop().await;
        }
    }

    /// Re-enable an environment disabled after repeated crashes (the user's next run does this).
    pub fn enable(&self, env: &EnvId) {
        let slot = self.slot(env);
        *lock(&slot.stats) = CrashStats::default();
        self.envs.set_disabled(env, false);
        self.shared
            .lifecycle
            .send((env.clone(), WorkerLifecycle::Stopped));
    }

    /// Update an environment: stop its worker first (Windows keeps loaded files locked), then build.
    pub async fn sync_env(&self, env: &EnvId) -> Result<EnvInfo, WorkerError> {
        let slot = self.slot(env);
        let _gate = slot.gate.lock().await;
        let conn = lock(&slot.current).clone();
        if let Some(conn) = conn {
            conn.stop().await;
        }
        Ok(self.envs.ensure(env).await?)
    }

    /// Stop every worker (application exit).
    pub async fn shutdown(&self) {
        let envs: Vec<EnvId> = lock(&self.slots).keys().cloned().collect();
        for env in envs {
            self.stop(&env).await;
        }
    }
}

impl Drop for WorkerPool {
    /// Without an orderly `shutdown`, kill what is still running rather than leave it to the OS.
    fn drop(&mut self) {
        for slot in lock(&self.slots).values() {
            if let Some(conn) = lock(&slot.current).as_ref() {
                conn.request_kill();
            }
        }
    }
}

/// A live worker. Cheap to clone.
#[derive(Clone)]
pub struct WorkerHandle {
    pub env: EnvId,
    pub(crate) conn: Arc<Conn>,
}

impl WorkerHandle {
    pub fn pid(&self) -> u32 {
        self.conn.pid
    }

    pub fn worker_id(&self) -> &str {
        &self.conn.worker_id
    }

    pub fn hello(&self) -> Option<Hello> {
        self.conn.hello()
    }

    pub fn state(&self) -> WorkerLifecycle {
        self.conn.lifecycle()
    }

    /// Runs one task to its end. A worker that dies meanwhile yields `Failed` with kind
    /// `worker_crashed` (exit and last stderr lines), or `Cancelled` if a cancel was pending.
    pub async fn execute(
        &self,
        req: Execute,
        events: mpsc::UnboundedSender<TaskEvent>,
    ) -> Result<TaskOutcome, WorkerError> {
        self.conn
            .run(req.task, &HostMsg::Execute(req), events)
            .await
    }

    /// Runs a function of a plugin that no node is behind, to its end (`TaskOutcome::Returned`).
    pub async fn call(
        &self,
        req: Call,
        events: mpsc::UnboundedSender<TaskEvent>,
    ) -> Result<TaskOutcome, WorkerError> {
        self.conn.run(req.task, &HostMsg::Call(req), events).await
    }

    /// Sends `Cancel`; kills the worker if no reply within `cancel_grace` (task reports Cancelled).
    pub async fn cancel(&self, task: TaskId, reason: CancelReason) {
        let grace = self.conn.config().cancel_grace;
        self.conn.cancel(task, reason, grace);
    }

    /// `cancel` with another grace.
    pub fn cancel_within(&self, task: TaskId, reason: CancelReason, grace: Duration) {
        self.conn.cancel(task, reason, grace);
    }

    /// Whether it takes `live`.
    pub fn takes_live(&self) -> bool {
        self.conn.takes_live()
    }

    /// Tells a running task what changed. An error when it does not run (any more) or the worker takes no changes.
    pub fn live(&self, msg: Live) -> Result<(), WorkerError> {
        self.conn.live(msg)
    }

    /// Whether its process has ended.
    pub fn is_dead(&self) -> bool {
        self.conn.is_dead()
    }

    pub async fn release(&self, values: Vec<ValueId>) {
        let _ = self.conn.send(&HostMsg::Release { values });
    }

    /// Resolves when the worker answers with a fresh `model_state` (or fails with its `req_error`).
    pub async fn model_cmd(&self, cmd: ModelCmd) -> Result<(), WorkerError> {
        self.conn
            .request(|req| HostMsg::ModelCmd { req, cmd })
            .await
            .map(|_| ())
    }

    /// The latest `model_state` the worker reported.
    pub fn model_state(&self) -> Option<ModelState> {
        self.conn.models()
    }

    /// Ask for a fresh `model_state` (`query model_state`).
    pub async fn query_model_state(&self) -> Result<ModelState, WorkerError> {
        match self
            .conn
            .request(|req| HostMsg::Query {
                req,
                what: QueryKind::ModelState,
            })
            .await?
        {
            WorkerMsg::ModelState(state) => Ok(state),
            other => Err(WorkerError::Protocol(format!(
                "unexpected reply to query: {other:?}"
            ))),
        }
    }

    /// The last stderr lines of this worker (up to 200).
    pub fn stderr_tail(&self) -> Vec<String> {
        self.conn.stderr_tail(conn::STDERR_RING)
    }
}
