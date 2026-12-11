//! The per-worker run queue (`docs/contracts/core-api.md` §8): worker tasks of every running job wait
//! here and the worker takes them one at a time, best first: (1) the continuation of the GPU chain the
//! last task belonged to; (2) all required models already resident per the worker's last
//! `model_state`; (3) the same model set as the current one; (4) deeper in the graph (depth-first toward
//! an output); (5) job priority, then FIFO. While a task runs, the next distinct model set is warmed
//! with `prefetch {tier: cpu}`. GPU tasks also hold the single GPU lease and send `trim_vram` first when
//! their estimate exceeds free VRAM.

use leaxer_protocol::{Descriptor, ModelCmd, ModelState, Tier};
use leaxer_workers::{EnvId, WorkerHandle};
use std::{
    cmp::Reverse,
    collections::BTreeSet,
    sync::{Arc, Mutex},
};
use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore};

/// How the run queue orders tasks. `Fifo` exists to show what the scoring saves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunOrder {
    #[default]
    Scored,
    Fifo,
}

pub(crate) type LogFn = Arc<dyn Fn(&str, String) + Send + Sync>;

#[derive(Clone, Debug, Default)]
pub(crate) struct TaskInfo {
    pub path: String,
    pub priority: i32,
    /// Topological position in its body: higher is closer to an output.
    pub depth: u32,
    /// Model set: file hashes and descriptor keys of the models the task needs.
    pub models: Vec<String>,
    pub descriptors: Vec<Descriptor>,
    /// Display paths of the nodes feeding it.
    pub producers: Vec<String>,
    pub chain: bool,
    pub gpu: bool,
    pub model_bytes: u64,
    pub vram_hint_mb: Option<u32>,
}

struct Waiting {
    info: TaskInfo,
    seq: u64,
    tx: oneshot::Sender<()>,
}

#[derive(Default)]
struct State {
    busy: bool,
    kick_pending: bool,
    queue: Vec<Waiting>,
    seq: u64,
    current: Vec<String>,
    last_done: Option<String>,
    swaps: u64,
    prefetched: BTreeSet<String>,
}

pub(crate) struct Scheduler {
    env: EnvId,
    order: RunOrder,
    gpu: Arc<Semaphore>,
    log: LogFn,
    handle: Mutex<Option<WorkerHandle>>,
    state: Mutex<State>,
}

/// The right to run one task on the worker (and the GPU lease for GPU tasks). Dropping it lets the
/// next task in.
pub(crate) struct Lease {
    sched: Arc<Scheduler>,
    path: String,
    _gpu: Option<OwnedSemaphorePermit>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        {
            let mut st = crate::lock(&self.sched.state);
            st.busy = false;
            st.last_done = Some(std::mem::take(&mut self.path));
        }
        self.sched.kick();
    }
}

fn resident(state: Option<&ModelState>, model: &str) -> bool {
    state.is_some_and(|s| s.entries.iter().any(|e| (e.key == model || e.key.contains(model)) && matches!(e.tier, Tier::Gpu | Tier::Cpu)))
}

fn set_text(models: &[String]) -> String {
    format!("{{{}}}", models.join(", "))
}

impl Scheduler {
    pub fn new(env: EnvId, order: RunOrder, gpu: Arc<Semaphore>, log: LogFn) -> Arc<Self> {
        Arc::new(Self { env, order, gpu, log, handle: Mutex::default(), state: Mutex::default() })
    }

    /// The worker currently serving this environment (for residency, prefetch and trim).
    pub fn set_handle(&self, h: Option<WorkerHandle>) {
        *crate::lock(&self.handle) = h;
    }

    fn model_state(&self) -> Option<ModelState> {
        crate::lock(&self.handle).as_ref().and_then(WorkerHandle::model_state)
    }

    /// Waits for this task's turn. Dropping the future (cancel) removes it from the queue.
    pub async fn acquire(self: &Arc<Self>, info: TaskInfo) -> Lease {
        let (tx, rx) = oneshot::channel();
        let gpu = info.gpu;
        let path = info.path.clone();
        let trim = (info.model_bytes, info.vram_hint_mb, info.models.clone());
        let seq = {
            let mut st = crate::lock(&self.state);
            st.seq += 1;
            let seq = st.seq;
            st.queue.push(Waiting { info, seq, tx });
            seq
        };
        self.kick();
        let mut guard = Unqueue { sched: self.clone(), seq, done: false };
        let _ = rx.await;
        let permit = if gpu { self.gpu.clone().acquire_owned().await.ok() } else { None };
        let lease = Lease { sched: self.clone(), path, _gpu: permit };
        guard.done = true;
        if gpu {
            self.trim_vram(trim).await;
        }
        lease
    }

    fn kick(self: &Arc<Self>) {
        {
            let mut st = crate::lock(&self.state);
            if st.busy || st.kick_pending {
                return;
            }
            st.kick_pending = true;
        }
        let me = self.clone();
        tokio::spawn(async move {
            // Let tasks submitted in the same burst (every element of a map) join the queue first.
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            me.pick();
        });
    }

    fn score(&self, st: &State, w: &Waiting, ms: Option<&ModelState>) -> (bool, bool, bool, u32, i32, Reverse<u64>) {
        if self.order == RunOrder::Fifo {
            return (false, false, false, 0, w.info.priority, Reverse(w.seq));
        }
        let i = &w.info;
        let chain = i.chain && st.last_done.as_ref().is_some_and(|d| i.producers.contains(d));
        let all_resident = !i.models.is_empty() && i.models.iter().all(|m| resident(ms, m));
        let same = !i.models.is_empty() && i.models == st.current;
        (chain, all_resident, same, i.depth, i.priority, Reverse(w.seq))
    }

    fn pick(self: &Arc<Self>) {
        let ms = self.model_state();
        let mut prefetch: Vec<Descriptor> = Vec::new();
        let granted = {
            let mut st = crate::lock(&self.state);
            st.kick_pending = false;
            if st.busy {
                return;
            }
            st.queue.retain(|w| !w.tx.is_closed());
            let Some(best) = (0..st.queue.len()).max_by_key(|&k| self.score(&st, &st.queue[k], ms.as_ref())) else { return };
            let w = st.queue.swap_remove(best);
            st.busy = true;
            let models = w.info.models.clone();
            if !models.is_empty() && models != st.current {
                if !st.current.is_empty() {
                    st.swaps += 1;
                    st.prefetched.clear();
                    (self.log)("info", format!("env {}: model set swap #{}: {} -> {} (for {})", self.env, st.swaps, set_text(&st.current), set_text(&models), w.info.path));
                }
                st.current = models.clone();
            }
            (self.log)("debug", format!("env {}: run {} models {}", self.env, w.info.path, set_text(&w.info.models)));
            // The next distinct model set the queue will want: warm it into CPU RAM.
            let next = st
                .queue
                .iter()
                .filter(|o| !o.info.models.is_empty() && o.info.models != models)
                .max_by_key(|o| self.score(&st, o, ms.as_ref()));
            let wanted: Vec<Descriptor> = next.map(|n| n.info.descriptors.clone()).unwrap_or_default();
            for d in wanted {
                let key = d.0.get("key").and_then(|k| k.as_str()).unwrap_or_default().to_owned();
                if !key.is_empty() && !resident(ms.as_ref(), &key) && st.prefetched.insert(key.clone()) {
                    (self.log)("info", format!("env {}: prefetch {key} to cpu while {} runs", self.env, w.info.path));
                    prefetch.push(d);
                }
            }
            w.tx.send(()).is_ok()
        };
        if !granted {
            crate::lock(&self.state).busy = false;
            self.kick();
            return;
        }
        if !prefetch.is_empty()
            && let Some(h) = crate::lock(&self.handle).clone()
        {
            let log = self.log.clone();
            tokio::spawn(async move {
                for d in prefetch {
                    if let Err(e) = h.model_cmd(ModelCmd::Prefetch { descriptor: d, tier: Tier::Cpu }).await {
                        log("warning", format!("prefetch failed: {e}"));
                    }
                }
            });
        }
    }

    /// Before a GPU task: free VRAM when the estimate (models not resident + activation hint) does not fit.
    async fn trim_vram(&self, (model_bytes, hint_mb, models): (u64, Option<u32>, Vec<String>)) {
        let Some(h) = crate::lock(&self.handle).clone() else { return };
        let Some(ms) = h.model_state() else { return };
        let Some(vram) = &ms.vram else { return };
        let missing = if models.iter().all(|m| resident(Some(&ms), m)) { 0 } else { model_bytes };
        let need = missing + u64::from(hint_mb.unwrap_or(0)) * (1 << 20);
        if need > vram.free {
            (self.log)("info", format!("env {}: trim_vram to {} MiB free (estimate exceeds {} MiB free)", self.env, need >> 20, vram.free >> 20));
            if let Err(e) = h.model_cmd(ModelCmd::TrimVram { target_free: need }).await {
                (self.log)("warning", format!("trim_vram failed: {e}"));
            }
        }
    }
}

/// An acquire dropped before its lease exists (the job was cancelled): leave the queue, or, when the
/// worker was already granted to it, give the worker back.
struct Unqueue {
    sched: Arc<Scheduler>,
    seq: u64,
    done: bool,
}

impl Drop for Unqueue {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        {
            let mut st = crate::lock(&self.sched.state);
            match st.queue.iter().position(|w| w.seq == self.seq) {
                Some(pos) => {
                    st.queue.swap_remove(pos);
                }
                None => st.busy = false,
            }
        }
        self.sched.kick();
    }
}
