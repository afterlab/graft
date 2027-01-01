//! What memory and disks hold, and freeing some of it (`memory`).

use super::LocalEngine;
use crate::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, CardUse, CoreError, DiskHolds, DiskUse, Freed,
    KeptResults, LoadedModel, MemoryAsk, MemoryReport, Result, RunConsent, RunsQuestion,
    util::{lock, other, short_id},
};
use graft_engine::{JobStatus, MemUse, MemoryState, ResidentModel};
use graft_graph::Origin;
use graft_protocol::Tier;
use graft_workers::host;
use std::{collections::BTreeSet, path::PathBuf};

/// What `free` means with the models as they are now.
#[derive(Default)]
struct Asked {
    /// The models to unload.
    models: Vec<ResidentModel>,
    /// Named models a run uses: they stay.
    in_use: BTreeSet<String>,
    all: bool,
    results: bool,
}

impl Asked {
    /// A name that is no loaded model's refuses all of them.
    fn of(free: &[String], state: &MemoryState) -> Result<Self> {
        let mut asked = Self::default();
        let mut names = Vec::new();
        for word in free {
            match word.as_str() {
                "all" => asked.all = true,
                "results" => asked.results = true,
                _ => names.push(word.to_lowercase()),
            }
        }
        let named = |m: &ResidentModel| names.contains(&m.label.to_lowercase());
        let unknown: Vec<&String> = free
            .iter()
            .filter(|w| !matches!(w.as_str(), "all" | "results"))
            .filter(|w| {
                let w = w.to_lowercase();
                !state.models.iter().any(|m| m.label.to_lowercase() == w)
            })
            .collect();
        if !unknown.is_empty() {
            let loaded: BTreeSet<&str> = state.models.iter().map(|m| m.label.as_str()).collect();
            let loaded = match loaded.is_empty() {
                true => "none".to_owned(),
                false => loaded.into_iter().collect::<Vec<_>>().join(", "),
            };
            let unknown: Vec<&str> = unknown.iter().map(|w| w.as_str()).collect();
            return Err(other(format!(
                "no loaded model is called {}; nothing was freed. Loaded: {loaded}. Give these names, all or results",
                unknown.join(", ")
            )));
        }
        for m in state.models.iter().filter(|m| asked.all || named(m)) {
            match m.in_use {
                true => drop(asked.in_use.insert(m.label.clone())),
                false => asked.models.push(m.clone()),
            }
        }
        Ok(asked)
    }

    fn frees_something(&self, state: &MemoryState) -> bool {
        !self.models.is_empty() || (self.results && state.results.entries > 0)
    }
}

impl LocalEngine {
    pub(super) async fn numbers(&self, req: MemoryAsk) -> Result<MemoryReport> {
        let freed = self.free_memory(&req).await?;
        let outputs = (DiskHolds::Outputs, self.outputs_folder());
        let models = (DiskHolds::Models, self.download_folder());
        // Asked after the freeing, off the runtime's threads: nvidia-smi and the disks can take a while.
        let (card, disks) =
            tokio::task::spawn_blocking(|| (host::card_now(), disks([outputs, models])))
                .await
                .map_err(|e| other(e.to_string()))?;
        let state = self.runtime.memory_state();
        let card = card
            .map(|c| CardUse {
                name: c.name,
                vram: MemUse {
                    used: c.used,
                    total: c.total,
                },
                busy: c.busy,
                celsius: c.celsius,
            })
            // Another make of card: what its worker says, and no more.
            .or_else(|| {
                let vram = state.vram.filter(|v| v.total > 0)?;
                Some(CardUse {
                    vram,
                    ..Default::default()
                })
            });
        Ok(MemoryReport {
            card,
            ram: host::ram().map(|(used, total)| MemUse { used, total }),
            disks,
            models: loaded(&state),
            more_models: 0,
            results: KeptResults {
                count: state.results.entries,
                ram_bytes: state.results.ram_bytes,
                vram_bytes: state.results.vram_bytes,
            },
            freed,
        })
    }

    /// Frees what is asked for; none when nothing was. An agent asks the user first when runs of theirs have not ended,
    /// since these may need what goes.
    async fn free_memory(&self, req: &MemoryAsk) -> Result<Option<Freed>> {
        if req.free.is_empty() {
            return Ok(None);
        }
        let state = self.runtime.memory_state();
        let asked = Asked::of(&req.free, &state)?;
        if asked.frees_something(&state) && matches!(req.origin, Origin::Mcp { .. }) {
            self.ask_to_free(&req.origin).await?;
        }
        // The question may have waited a while: as things are now. A model that went meanwhile is no fault.
        let state = self.runtime.memory_state();
        let still: Vec<String> = req
            .free
            .iter()
            .filter(|w| {
                matches!(w.as_str(), "all" | "results")
                    || state
                        .models
                        .iter()
                        .any(|m| m.label.to_lowercase() == w.to_lowercase())
            })
            .cloned()
            .collect();
        let Asked {
            models,
            mut in_use,
            all,
            results,
        } = Asked::of(&still, &state)?;
        let mut errors = Vec::new();
        if all {
            errors.extend(self.runtime.unload_all().await.err());
        } else {
            for m in &models {
                errors.extend(self.runtime.unload_model(&m.env, &m.key).await.err());
            }
        }
        let mut freed = Freed::default();
        let after = self.runtime.memory_state();
        for m in models {
            let stays = after
                .models
                .iter()
                .any(|a| a.env == m.env && a.key == m.key);
            if stays {
                // A run took it up meanwhile.
                in_use.insert(m.label);
            } else {
                // A model in the `mmap` tier had given its memory back already.
                if m.tier != Tier::Mmap {
                    freed.bytes += m.bytes;
                }
                freed.models.push(m.label);
            }
        }
        if results {
            let gone = self.runtime.clear_results().await;
            freed.results = gone.entries;
            freed.bytes += gone.ram_bytes + gone.vram_bytes;
        }
        freed.in_use = in_use.into_iter().collect();
        match errors.is_empty() {
            true => Ok(Some(freed)),
            false => Err(other(errors.join("; "))),
        }
    }

    /// The titles of the user's runs that have not ended, the oldest first.
    fn runs_of_the_user(&self) -> Vec<String> {
        let mut jobs = self.runtime.jobs();
        jobs.sort_by(|a, b| a.job.0.cmp(&b.job.0));
        let consents = lock(&self.consents);
        jobs.into_iter()
            .filter(|j| {
                matches!(
                    j.status,
                    JobStatus::Queued | JobStatus::Compiling | JobStatus::Running
                )
            })
            .filter(|j| {
                consents
                    .get(&j.job)
                    .is_some_and(|c| !matches!(c.origin, Origin::Mcp { .. }))
            })
            .map(|j| j.graph_title)
            .collect()
    }

    /// Only the user's own answer counts, every time.
    async fn ask_to_free(&self, origin: &Origin) -> Result<()> {
        let runs = self.runs_of_the_user();
        let Some(first) = runs.first() else {
            return Ok(());
        };
        let count = u32::try_from(runs.len()).unwrap_or(u32::MAX);
        let req = ApprovalRequest {
            id: short_id('a'),
            kind: ApprovalKind::Runs {
                action: RunsQuestion::FreeMemory,
                count,
                workflow: first.clone(),
            },
            summary: format!("Free memory while {count} of your runs have not ended ({first})"),
            details: serde_json::json!({}),
            origin: origin.clone(),
        };
        let consent = RunConsent {
            origin: origin.clone(),
            grants: Vec::new(),
        };
        match self.request_approval_with(req, Some(consent)).await? {
            ApprovalDecision::Approved { .. } => Ok(()),
            ApprovalDecision::Denied { reason } => Err(CoreError::Denied {
                reason: reason.unwrap_or_else(|| "denied".into()),
            }),
        }
    }
}

/// The free space where these folders are; a drive that does not tell is left out.
fn disks(folders: [(DiskHolds, PathBuf); 2]) -> Vec<DiskUse> {
    let there = folders.into_iter().filter_map(|(holds, path)| {
        let free = graft_registry::download::free_bytes(&path)?;
        Some(DiskUse { holds, path, free })
    });
    there.collect()
}

/// The largest first.
fn loaded(state: &MemoryState) -> Vec<LoadedModel> {
    let models = state.models.iter().map(|m| LoadedModel {
        name: m.label.clone(),
        bytes: m.bytes,
        tier: m.tier,
        in_use: m.in_use,
    });
    let mut models: Vec<LoadedModel> = models.collect();
    models.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
    models
}

#[cfg(test)]
#[path = "numbers_tests.rs"]
mod tests;
