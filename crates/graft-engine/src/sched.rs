//! The per-worker run queue (`docs/contracts/core-api.md` §8): worker tasks of every running job wait
//! here and the worker takes them one at a time, best first: (1) the continuation of the GPU chain the
//! last task belonged to; (2) all required models already resident per the worker's last
//! `model_state`; (3) the same model set as the current one; (4) deeper in the graph (depth-first toward
//! an output); (5) job priority, then FIFO. While a task runs, the next distinct model set is warmed
//! with `prefetch {tier: cpu}` when it fits into the room the cpu tier has free (a prefetch never evicts,
//! so it cannot push out the set the running task uses). GPU tasks also hold the single GPU lease and
//! send `trim_vram` first when their estimate exceeds free VRAM.

use graft_protocol::{Descriptor, ModelCmd, ModelState, Tier, WorkerSettings};
use graft_types::fs_util::memory_label;
use graft_workers::{EnvId, WorkerHandle};
use std::{
    cmp::Reverse,
    collections::BTreeSet,
    sync::{Arc, Mutex},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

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
    /// The task that runs now has the model set of the one before it.
    same_models: bool,
    last_done: Option<String>,
    swaps: u64,
    prefetched: BTreeSet<String>,
    /// Model sets a prefetch was declined for (logged once per set).
    declined: BTreeSet<Vec<String>>,
}

pub(crate) struct Scheduler {
    env: EnvId,
    order: RunOrder,
    /// Its `ram_budget_bytes` is the cpu tier's cap (the worker's free RAM bounds it too).
    settings: Arc<Mutex<WorkerSettings>>,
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

/// A `model_state` entry with exactly this key in the `gpu` or `cpu` tier.
fn resident(state: Option<&ModelState>, key: &str) -> bool {
    state.is_some_and(|s| {
        s.entries
            .iter()
            .any(|e| e.key == key && matches!(e.tier, Tier::Gpu | Tier::Cpu))
    })
}

fn key_of(d: &Descriptor) -> Option<&str> {
    d.0.get("key")
        .and_then(|k| k.as_str())
        .filter(|k| !k.is_empty())
}

/// Whether every model a task reads through a handle is resident. Model file hashes are not compared:
/// `model_state` names models by their loader key, never by file hash.
fn all_resident(info: &TaskInfo, ms: Option<&ModelState>) -> bool {
    let mut keys = info.descriptors.iter().filter_map(key_of).peekable();
    keys.peek().is_some() && keys.all(|k| resident(ms, k))
}

/// How much of a task's models still has to be loaded. Models a node reads from files itself have no key to look
/// up: the task before loaded them when it had the `same` set (one node over many images).
fn missing_bytes(ms: &ModelState, keys: &[String], same: bool, model_bytes: u64) -> u64 {
    let loaded = if keys.is_empty() {
        same
    } else {
        keys.iter().all(|k| resident(Some(ms), k))
    };
    if loaded { 0 } else { model_bytes }
}

fn set_text(models: &[String]) -> String {
    format!("{{{}}}", models.join(", "))
}

impl Scheduler {
    pub fn new(
        env: EnvId,
        order: RunOrder,
        settings: Arc<Mutex<WorkerSettings>>,
        gpu: Arc<Semaphore>,
        log: LogFn,
    ) -> Arc<Self> {
        Arc::new(Self {
            env,
            order,
            settings,
            gpu,
            log,
            handle: Mutex::default(),
            state: Mutex::default(),
        })
    }

    /// The worker currently serving this environment (for residency, prefetch and trim).
    pub(crate) fn set_handle(&self, h: Option<WorkerHandle>) {
        *crate::lock(&self.handle) = h;
    }

    pub(crate) fn env(&self) -> &EnvId {
        &self.env
    }

    /// How much of the task's models its worker still has to load.
    pub(crate) fn missing(&self, info: &TaskInfo) -> u64 {
        let Some(ms) = self.model_state() else {
            return info.model_bytes;
        };
        let keys: Vec<String> = info
            .descriptors
            .iter()
            .filter_map(key_of)
            .map(str::to_owned)
            .collect();
        let same = !info.models.is_empty() && info.models == crate::lock(&self.state).current;
        missing_bytes(&ms, &keys, same, info.model_bytes)
    }

    fn model_state(&self) -> Option<ModelState> {
        crate::lock(&self.handle)
            .as_ref()
            .and_then(WorkerHandle::model_state)
    }

    /// Waits for this task's turn. Dropping the future (cancel) removes it from the queue.
    pub async fn acquire(self: &Arc<Self>, info: TaskInfo) -> Lease {
        let (tx, rx) = oneshot::channel();
        let gpu = info.gpu;
        let path = info.path.clone();
        let trim = (
            info.model_bytes,
            info.vram_hint_mb,
            info.descriptors
                .iter()
                .filter_map(key_of)
                .map(str::to_owned)
                .collect(),
        );
        let seq = {
            let mut st = crate::lock(&self.state);
            st.seq += 1;
            let seq = st.seq;
            st.queue.push(Waiting { info, seq, tx });
            seq
        };
        self.kick();
        let mut guard = Unqueue {
            sched: self.clone(),
            seq,
            done: false,
        };
        let _ = rx.await;
        let permit = if gpu {
            self.gpu.clone().acquire_owned().await.ok()
        } else {
            None
        };
        let lease = Lease {
            sched: self.clone(),
            path,
            _gpu: permit,
        };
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

    fn score(
        &self,
        st: &State,
        w: &Waiting,
        ms: Option<&ModelState>,
    ) -> (bool, bool, bool, u32, i32, Reverse<u64>) {
        if self.order == RunOrder::Fifo {
            return (false, false, false, 0, w.info.priority, Reverse(w.seq));
        }
        let i = &w.info;
        let chain = i.chain
            && st
                .last_done
                .as_ref()
                .is_some_and(|d| i.producers.contains(d));
        let same = !i.models.is_empty() && i.models == st.current;
        (
            chain,
            all_resident(i, ms),
            same,
            i.depth,
            i.priority,
            Reverse(w.seq),
        )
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
            let Some(best) =
                (0..st.queue.len()).max_by_key(|&k| self.score(&st, &st.queue[k], ms.as_ref()))
            else {
                return;
            };
            let w = st.queue.swap_remove(best);
            st.busy = true;
            let models = w.info.models.clone();
            st.same_models = !models.is_empty() && models == st.current;
            if !models.is_empty() && models != st.current {
                if !st.current.is_empty() {
                    st.swaps += 1;
                    st.prefetched.clear();
                    st.declined.clear();
                    (self.log)(
                        "debug",
                        format!(
                            "env {}: model set swap #{}: {} -> {} (for {})",
                            self.env,
                            st.swaps,
                            set_text(&st.current),
                            set_text(&models),
                            w.info.path
                        ),
                    );
                }
                st.current = models.clone();
            }
            (self.log)(
                "debug",
                format!(
                    "env {}: run {} models {}",
                    self.env,
                    w.info.path,
                    set_text(&w.info.models)
                ),
            );
            // The next distinct model set the queue will want: warm it into CPU RAM.
            let next = st
                .queue
                .iter()
                .filter(|o| !o.info.models.is_empty() && o.info.models != models)
                .max_by_key(|o| self.score(&st, o, ms.as_ref()));
            if let Some(next) = next {
                let (set, wanted) = (next.info.models.clone(), next.info.descriptors.clone());
                match self.prefetch_room(ms.as_ref(), &wanted) {
                    Ok(missing) => {
                        for d in missing {
                            let key = key_of(&d).unwrap_or_default().to_owned();
                            if st.prefetched.insert(key.clone()) {
                                (self.log)(
                                    "info",
                                    format!(
                                        "env {}: prefetch {key} to cpu while {} runs",
                                        self.env, w.info.path
                                    ),
                                );
                                prefetch.push(d);
                            }
                        }
                    }
                    Err(why) => {
                        if st.declined.insert(set.clone()) {
                            (self.log)(
                                "info",
                                format!(
                                    "env {}: no prefetch of {} while {} runs: {why}",
                                    self.env,
                                    set_text(&set),
                                    w.info.path
                                ),
                            );
                        }
                    }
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
                    if let Err(e) = h
                        .model_cmd(ModelCmd::Prefetch {
                            descriptor: d,
                            tier: Tier::Cpu,
                        })
                        .await
                    {
                        log("warning", format!("prefetch failed: {e}"));
                    }
                }
            });
        }
    }

    /// The models of the next set that are not resident, when they all fit into the room the cpu tier
    /// has free right now; otherwise why not. A prefetch never makes room by evicting: the worker's LRU
    /// could push out the set the running task is about to use (and the swap it saves comes back as two
    /// reloads). Sizes come from `model_state` (an entry in the `mmap` tier still has its bytes), else
    /// from the descriptor's `bytes`; an unknown size declines.
    fn prefetch_room(
        &self,
        ms: Option<&ModelState>,
        wanted: &[Descriptor],
    ) -> Result<Vec<Descriptor>, String> {
        let ms = ms.ok_or("the worker has not reported model_state yet")?;
        let missing: Vec<Descriptor> = wanted
            .iter()
            .filter(|d| key_of(d).is_some_and(|k| !resident(Some(ms), k)))
            .cloned()
            .collect();
        let mut need = 0;
        for d in &missing {
            let key = key_of(d).unwrap_or_default();
            let known = ms.entries.iter().find(|e| e.key == key).map(|e| e.bytes);
            need += known
                .or_else(|| d.0.get("bytes").and_then(|b| b.as_u64()))
                .ok_or_else(|| format!("the size of {key} is unknown"))?;
        }
        let used: u64 = ms
            .entries
            .iter()
            .filter(|e| e.tier == Tier::Cpu)
            .map(|e| e.bytes)
            .sum();
        let room = crate::lock(&self.settings)
            .ram_budget_bytes
            .map(|b| (b.saturating_sub(used), b));
        let (free, cap) = match room {
            Some((room, budget)) if room <= ms.ram.free => {
                (room, format!("its {} budget", memory_label(budget)))
            }
            _ => (ms.ram.free, "free RAM".to_owned()),
        };
        if need > free {
            return Err(format!(
                "it needs {} and the cpu tier has {} free ({} in use, {cap}); a prefetch never evicts",
                memory_label(need),
                memory_label(free),
                memory_label(used)
            ));
        }
        Ok(missing)
    }

    /// Before a GPU task: free VRAM when the estimate (models not resident + activation hint) does not fit.
    async fn trim_vram(&self, (model_bytes, hint_mb, keys): (u64, Option<u32>, Vec<String>)) {
        let Some(h) = crate::lock(&self.handle).clone() else {
            return;
        };
        let Some(ms) = h.model_state() else { return };
        let Some(vram) = &ms.vram else { return };
        let same = crate::lock(&self.state).same_models;
        let need = missing_bytes(&ms, &keys, same, model_bytes)
            + u64::from(hint_mb.unwrap_or(0)) * (1 << 20);
        if need > vram.free {
            (self.log)(
                "info",
                format!(
                    "env {}: trim_vram to {} free (estimate exceeds {} free)",
                    self.env,
                    memory_label(need),
                    memory_label(vram.free)
                ),
            );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_over_a_model_file_makes_room_for_it_once() {
        let mut ms = ModelState::default();
        // No loader key: only the set of the task before tells that the file's model is loaded.
        assert_eq!(missing_bytes(&ms, &[], false, 7), 7);
        assert_eq!(missing_bytes(&ms, &[], true, 7), 0);
        // A model read through a handle counts by what the worker holds, whatever ran before.
        let keys = ["sha:fp16".to_owned()];
        assert_eq!(missing_bytes(&ms, &keys, true, 7), 7);
        ms.entries.push(
            serde_json::from_value(serde_json::json!({
                "key": "sha:fp16", "label": "", "bytes": 7, "tier": "cpu", "pinned": false, "last_used_ms": 0
            }))
            .expect("an entry"),
        );
        assert_eq!(missing_bytes(&ms, &keys, false, 7), 0);
    }
}
