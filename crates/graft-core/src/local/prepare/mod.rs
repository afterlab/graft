//! Preparing a workflow (contract: `core-api.md` §8b): [`plan`] finds out what is missing, one question lists it, [`job`]
//! downloads it, and [`finish`] fills the inputs in. The window, the assistant and MCP all come through here.

mod alone;
mod bring;
mod cards;
mod finish;
mod job;
mod plan;

use super::LocalEngine;
use crate::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, CoreError, Preparation, PreparePlan,
    PrepareRequest, PrepareState, Result, RunConsent,
    prepare::DETAILS,
    sources::NetworkSettings,
    util::{lock, other, short_id},
};
pub(super) use bring::ImportPlan;
use graft_graph::{Origin, Scope};
use graft_registry::Room;
use graft_types::{ModelKind, ModelRef, NodeId, PortName};
use plan::Changes;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

/// What to do about a gated file, after "accept its terms at …": the token never goes through a chat.
const GATED_HELP: &str =
    "then store your access token in Preferences > Models (never type it into a chat).";

/// Which declared model goes into which input.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Choice {
    scope: Scope,
    node: NodeId,
    port: PortName,
    /// What the input holds before (a pattern, or the file it names); `None` for an input nobody set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    /// What the input takes: one file can be two things.
    kind: ModelKind,
    plugin: String,
    model: String,
}

/// A file that was here before, for an input nobody set.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Given {
    scope: Scope,
    node: NodeId,
    port: PortName,
    model: ModelRef,
}

/// The preparations of this engine and the answers to open questions.
#[derive(Default)]
pub(crate) struct Preparing {
    jobs: Mutex<Vec<job::Job>>,
    /// Held from a change to the telling of it, so that listeners (and the file) hear the changes in the order they
    /// were made. `preparations` takes it too: a state that can be read has been told. Taken before `jobs`, never under it.
    told: Mutex<()>,
    /// What the user changed in the list, by the question's id, until [`LocalEngine::prepare_workflow`] takes it.
    answers: Mutex<HashMap<String, Changes>>,
    room: tokio::sync::OnceCell<()>,
    /// Whose turn it is in each line of downloads that come one after the other.
    lines: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    /// A test holds the copies at their next piece.
    #[cfg(test)]
    pub(super) hold_imports: std::sync::atomic::AtomicBool,
}

impl LocalEngine {
    /// What a workflow needs before it can run; changes nothing. `skip` and `instead` as in [`PrepareRequest`].
    pub async fn plan_preparation(&self, req: &PrepareRequest) -> Result<PreparePlan> {
        Ok(self.draft(&req.source, &changes(req)).await?.plan)
    }

    /// Asks once for everything, then downloads in the background and fills the inputs in. Returns when the work has
    /// begun, or at once with the one that runs for this workflow already. With nothing to download it returns when it
    /// is done.
    pub async fn prepare_workflow(&self, req: PrepareRequest) -> Result<Preparation> {
        let mut changes = changes(&req);
        let mut draft = self.draft(&req.source, &changes).await?;
        if let Some(running) = draft.plan.running.take() {
            return match running.state {
                PrepareState::Paused => self.resume_preparation(&running.id),
                _ => Ok(running),
            };
        }
        let possible = |plan: &PreparePlan| match &plan.blocked {
            Some(b) => Err(other(b.message.clone())),
            None => Ok(()),
        };
        possible(&draft.plan)?;
        if draft.plan.has_work()
            && let Some(answer) = self.ask_for_all(&req, &draft.plan).await?
        {
            changes.skip.extend(answer.skip);
            changes.instead.extend(answer.instead);
            draft = self.draft(&req.source, &changes).await?;
            possible(&draft.plan)?;
        }
        self.start_preparation(&req, draft).await
    }

    /// The answer to the question of a preparation, with the rows left out and the files taken in place of others.
    /// False when nobody waits for it any more.
    pub fn answer_preparation(
        &self,
        id: &str,
        skip: Vec<(String, String)>,
        instead: Vec<(String, String)>,
    ) -> bool {
        lock(&self.preparing.answers).insert(id.to_owned(), Changes { skip, instead });
        let heard = self.resolve_approval(id, ApprovalDecision::Approved { remember: false });
        if !heard {
            lock(&self.preparing.answers).remove(id);
        }
        heard
    }

    /// One question for all of it. `Ok`: go on, with what the user changed.
    async fn ask_for_all(
        &self,
        req: &PrepareRequest,
        plan: &PreparePlan,
    ) -> Result<Option<Changes>> {
        // The window showed the same list, and the click was the answer.
        if req.asked && req.origin == Origin::Ui {
            return Ok(None);
        }
        let rows: Vec<_> = plan.downloads.iter().filter(|d| d.chosen).collect();
        let details = serde_json::json!({ DETAILS: plan });
        let python = plan.python.as_ref().map(|p| ApprovalKind::SyncEnvironment {
            env: p.envs.join(", "),
        });
        let mut sources: Vec<&str> = rows.iter().map(|d| d.source.as_str()).collect();
        sources.sort_unstable();
        sources.dedup();
        let mut licenses: Vec<&str> = rows
            .iter()
            .filter_map(|d| Some(d.license.as_ref()?.name.as_str()))
            .collect();
        licenses.sort_unstable();
        licenses.dedup();
        let downloads = (!rows.is_empty()).then(|| ApprovalKind::Download {
            url_or_repo: sources.join(", "),
            bytes: Some(plan.download_bytes),
            license: (!licenses.is_empty()).then(|| licenses.join(", ")),
            link: match &rows[..] {
                [one] => one.page.clone(),
                _ => None,
            },
            gated: rows.iter().any(|d| d.gated),
        });
        // Each kind has a rule of its own in Preferences > Agents and Approvals. Where the first is settled by a rule
        // and nobody saw the list, the second is still a question.
        let seen = |kind: &ApprovalKind| !self.headless && !self.settled(kind, &req.origin);
        let kinds: Vec<ApprovalKind> = match (downloads, python) {
            (Some(first), Some(_)) if seen(&first) => vec![first],
            (first, second) => first.into_iter().chain(second).collect(),
        };
        let mut changes = None;
        for kind in kinds {
            let request = ApprovalRequest {
                id: short_id('a'),
                kind,
                summary: summary(plan),
                details: details.clone(),
                origin: req.origin.clone(),
            };
            let id = request.id.clone();
            let consent = RunConsent {
                origin: req.origin.clone(),
                grants: req.approvals.clone(),
            };
            let decision = self.request_approval_with(request, Some(consent)).await;
            let answer = lock(&self.preparing.answers).remove(&id);
            match decision? {
                ApprovalDecision::Approved { .. } => changes = answer.or(changes),
                ApprovalDecision::Denied { reason } => {
                    return Err(CoreError::Denied {
                        reason: reason.unwrap_or_else(|| "the user said not now".into()),
                    });
                }
            }
        }
        Ok(changes)
    }

    /// Asks the driver for the card, once per start of Graft: the choice between sizes of a model follows it.
    pub(super) async fn know_room(&self) {
        let ask = || async {
            let found = tokio::task::spawn_blocking(|| {
                room_of(
                    graft_workers::host::cards(),
                    graft_engine::limits::machine_ram(),
                )
            });
            self.set_room(found.await.unwrap_or_default());
        };
        self.preparing.room.get_or_init(ask).await;
    }

    /// What this machine holds, once it is known: the sizes on offer follow it, so whoever shows some looks again.
    pub fn set_room(&self, room: graft_registry::Room) {
        if self.models.room() != room {
            self.models.set_room(room);
            self.hub.publish(crate::EngineEvent::ModelsChanged);
        }
    }

    pub(super) fn network(&self) -> NetworkSettings {
        match &self.config.network_file {
            Some(path) => NetworkSettings::load_from(path),
            None => NetworkSettings::load(),
        }
    }

    /// The user's Civitai key, from the OS keychain and only there. Most downloads work without one.
    async fn civitai_key(&self) -> Option<String> {
        #[cfg(test)]
        return None;
        #[cfg(not(test))]
        {
            let account = crate::sources::CIVITAI_KEY_ACCOUNT.to_owned();
            let key = self.credentials.get_async(account).await.ok().flatten()?;
            let key = key.trim().to_owned();
            (!key.is_empty()).then_some(key)
        }
    }

    /// The user's Hugging Face token, from the OS keychain and only there.
    pub(super) async fn hf_token(&self) -> Option<String> {
        #[cfg(test)]
        return tests::token(&self.config.data_dir);
        #[cfg(not(test))]
        {
            let stored = self
                .credentials
                .get_async(crate::HF_TOKEN_ACCOUNT.to_owned());
            let token = stored.await.ok().flatten()?.trim().to_owned();
            (!token.is_empty()).then_some(token)
        }
    }
}

/// What a choice between sizes of a model is made for: the card the worker computes on (its first device), not the
/// largest one, and the machine's RAM. The cards come as [`graft_workers::host::cards`] gives them.
fn room_of(cards: Vec<graft_workers::host::Card>, ram: Option<u64>) -> Room {
    Room {
        card: graft_workers::host::worker_card(cards).map(|c| (c.name, c.total)),
        ram,
        token: false,
    }
}

fn changes(req: &PrepareRequest) -> Changes {
    Changes {
        skip: req.skip.clone(),
        instead: req.instead.clone(),
    }
}

/// "Download 4 files (33.1 GB) for H3 text to video, and set up Graft's Python parts".
fn summary(plan: &PreparePlan) -> String {
    let notices = (plan.python.iter()).flat_map(|p| p.notices.iter().map(|n| format!(" {n}")));
    format!("{}{}", first_line(plan), notices.collect::<String>())
}

fn first_line(plan: &PreparePlan) -> String {
    let files = plan.downloads.iter().filter(|d| d.chosen).count();
    let size = graft_types::fs_util::size_label(plan.download_bytes);
    let title = &plan.title;
    let parts = "Graft's Python parts";
    match (files, plan.python.is_some()) {
        (0, _) => format!("Set up {parts} for {title} ({size})"),
        (n, python) => {
            let files = if n == 1 {
                "1 model".to_owned()
            } else {
                format!("{n} models")
            };
            let too = if python {
                format!(" and {parts}")
            } else {
                String::new()
            };
            format!("Download {files}{too} for {title} ({size})")
        }
    }
}

#[cfg(test)]
mod tests;
