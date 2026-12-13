//! Memory control: the VRAM and RAM picture across workers (status bar, resident-model card), the
//! explicit actions (Free VRAM, Unload All Models, unload one model) and the stream of changes. The
//! scheduler still swaps models automatically (`sched`); these are overrides.

use crate::runtime::Inner;
use graft_protocol::{FreeMode, MemInfo, ModelCmd, ModelState, Residency, Tier};
use graft_types::fs_util::size_label;
use graft_workers::{EnvId, WorkerHandle};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Used and total bytes of one memory.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct MemUse {
    pub used: u64,
    pub total: u64,
}

impl MemUse {
    fn of(m: &MemInfo) -> Self {
        Self {
            used: m.total.saturating_sub(m.free),
            total: m.total,
        }
    }

    pub fn free(&self) -> u64 {
        self.total.saturating_sub(self.used)
    }
}

/// One model a worker holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResidentModel {
    /// The worker environment that holds it (with `key`, what `unload_model` takes).
    pub env: String,
    pub key: String,
    pub label: String,
    #[serde(default)]
    pub arch: Option<String>,
    /// `gpu`, `cpu` or `mmap` (weights dropped from RAM, rebuilt from the file on use).
    pub tier: Tier,
    pub bytes: u64,
    /// In use by the running node: it cannot move right now.
    pub in_use: bool,
    /// The loader's residency; `keep_loaded` is the pin across runs.
    pub residency: Residency,
}

/// The memory picture: VRAM and RAM used / total and every resident model. VRAM is `None` while no
/// worker with an accelerator is running.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemoryState {
    pub vram: Option<MemUse>,
    pub ram: Option<MemUse>,
    pub models: Vec<ResidentModel>,
    /// Host memory the workers hold pinned for accelerator transfers (group offloading's copies).
    #[serde(default)]
    pub pinned_host_bytes: u64,
}

/// What a Free VRAM request did.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FreeReport {
    pub mode: FreeMode,
    pub before: Option<MemUse>,
    pub after: Option<MemUse>,
    /// Bytes of the models that left the accelerator (or the worker, for `unload`): what Graft moved,
    /// not the change in free VRAM, which other processes also move.
    pub freed_bytes: u64,
    /// Labels of the models that left the accelerator (or the worker, for `unload`).
    pub moved: Vec<String>,
}

/// The host's own RAM numbers (no worker running yet).
fn host_ram() -> Option<MemUse> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |name: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(name))?;
        line.split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()
            .map(|kb| kb * 1024)
    };
    let (total, avail) = (field("MemTotal:")?, field("MemAvailable:")?);
    Some(MemUse {
        used: total.saturating_sub(avail),
        total,
    })
}

/// The accelerator's own memory numbers, for when no worker has reported yet (the status bar shows the
/// card from the first moment): the driver's tool asked at most every few seconds. `None` without an
/// NVIDIA card, or when the process is meant to see none (`CUDA_VISIBLE_DEVICES` empty).
fn host_vram() -> Option<MemUse> {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    static CACHE: Mutex<Option<(Instant, Option<MemUse>)>> = Mutex::new(None);
    if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|v| v.trim().is_empty()) {
        return None;
    }
    let mut cache = CACHE.lock().ok()?;
    if let Some((at, value)) = *cache
        && at.elapsed() < Duration::from_secs(4)
    {
        return value;
    }
    let first = std::env::var("CUDA_VISIBLE_DEVICES")
        .ok()
        .and_then(|v| v.split(',').next().map(|s| s.trim().to_owned()))
        .filter(|s| s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty());
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]);
    if let Some(i) = first {
        cmd.args(["-i", &i]);
    }
    let value = cmd
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            let text = String::from_utf8_lossy(&o.stdout).into_owned();
            let mut it = text
                .lines()
                .next()?
                .split(',')
                .map(|x| x.trim().parse::<u64>().ok());
            let (used, total) = (it.next()??, it.next()??);
            Some(MemUse {
                used: used << 20,
                total: total << 20,
            })
        });
    *cache = Some((Instant::now(), value));
    value
}

/// Folds the latest `model_state` of every live worker into one picture. Every worker reports the same
/// device, so VRAM takes the least free memory reported (the most recent pressure).
pub(crate) fn combine(states: &[(EnvId, ModelState)]) -> MemoryState {
    let mut out = MemoryState::default();
    for (env, s) in states {
        if let Some(v) = &s.vram {
            let v = MemUse::of(v);
            out.vram = Some(match out.vram {
                Some(prev) if prev.free() <= v.free() => prev,
                _ => v,
            });
        }
        out.ram = Some(MemUse::of(&s.ram));
        out.pinned_host_bytes += s.pinned_host_bytes.unwrap_or(0);
        out.models.extend(s.entries.iter().map(|e| ResidentModel {
            env: env.0.clone(),
            key: e.key.clone(),
            label: e.label.clone(),
            arch: e.arch.clone(),
            tier: e.tier,
            bytes: e.bytes,
            in_use: e.pinned,
            residency: e.residency,
        }));
    }
    if out.ram.is_none() {
        out.ram = host_ram();
    }
    if out.vram.is_none() {
        out.vram = host_vram();
    }
    out
}

impl Inner {
    fn live_workers(&self) -> Vec<WorkerHandle> {
        self.pool
            .live_envs()
            .iter()
            .filter_map(|e| self.pool.live(e))
            .collect()
    }

    /// The memory picture from the last reports of the live workers.
    pub(crate) fn memory_state(&self) -> MemoryState {
        let states: Vec<(EnvId, ModelState)> = self
            .live_workers()
            .into_iter()
            .filter_map(|h| Some((h.env.clone(), h.model_state()?)))
            .collect();
        combine(&states)
    }

    /// Fresh reports (`query model_state`) from every live worker.
    async fn fresh_state(&self) -> MemoryState {
        let mut states = Vec::new();
        for h in self.live_workers() {
            match h.query_model_state().await {
                Ok(s) => states.push((h.env.clone(), s)),
                Err(_) => states.extend(h.model_state().map(|s| (h.env.clone(), s))),
            }
        }
        combine(&states)
    }

    /// Frees VRAM in every live worker: `offload` moves models not in use (and not kept loaded) to RAM,
    /// `unload` drops them, `trim` offloads until `target_free` bytes are free; each worker then empties
    /// its accelerator cache and its pinned host cache.
    pub(crate) async fn free_vram(
        &self,
        mode: FreeMode,
        target_free: Option<u64>,
    ) -> Result<FreeReport, String> {
        let before = self.fresh_state().await;
        let mut errors = Vec::new();
        for h in self.live_workers() {
            if let Err(e) = h.model_cmd(ModelCmd::FreeVram { mode, target_free }).await {
                errors.push(format!("{}: {e}", h.env));
            }
        }
        let after = self.memory_state();
        let gone: Vec<&ResidentModel> = before
            .models
            .iter()
            .filter(|b| {
                let now = after
                    .models
                    .iter()
                    .find(|a| a.env == b.env && a.key == b.key);
                match mode {
                    FreeMode::Unload => now.is_none(),
                    _ => b.tier == Tier::Gpu && now.is_none_or(|a| a.tier != Tier::Gpu),
                }
            })
            .collect();
        let freed = gone.iter().map(|m| m.bytes).sum();
        let moved = gone
            .iter()
            .map(|m| format!("{} ({})", m.label, size_label(m.bytes)))
            .collect();
        let report = FreeReport {
            mode,
            before: before.vram,
            after: after.vram,
            freed_bytes: freed,
            moved,
        };
        if errors.is_empty() {
            Ok(report)
        } else {
            Err(errors.join("; "))
        }
    }

    /// Unloads every model not in use from every live worker, kept-loaded ones included.
    pub(crate) async fn unload_all(&self) -> Result<(), String> {
        let mut errors = Vec::new();
        for h in self.live_workers() {
            if let Err(e) = h.model_cmd(ModelCmd::UnloadAll).await {
                errors.push(format!("{}: {e}", h.env));
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        }
    }

    /// Unloads one model (by its environment and key) when its worker is running.
    pub(crate) async fn unload_model(&self, env: &EnvId, key: &str) -> Result<bool, String> {
        let Some(h) = self.pool.live(env) else {
            return Ok(false);
        };
        h.model_cmd(ModelCmd::Unload {
            key: key.to_owned(),
        })
        .await
        .map_err(|e| e.to_string())?;
        Ok(true)
    }
}

/// Recomputes the memory picture after every worker report and lifecycle change, for subscribers.
pub(crate) fn forward(inner: &Arc<Inner>) {
    let mut reports = inner.pool.subscribe_models();
    let me = Arc::downgrade(inner);
    tokio::spawn(async move {
        while reports.recv().await.is_some() {
            let Some(inner) = me.upgrade() else { break };
            let _ = inner.mem_tx.send(inner.memory_state());
        }
    });
}

/// One line for the log: "VRAM 14.20 GB free of 25.76 GB".
pub(crate) fn describe(m: Option<MemUse>) -> String {
    match m {
        Some(m) => format!("{} free of {}", size_label(m.free()), size_label(m.total)),
        None => "no accelerator worker is running".to_owned(),
    }
}
