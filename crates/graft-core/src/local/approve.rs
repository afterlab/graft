//! The approval queue and policy (`approvals.rs` has the normative list).

use super::{LocalEngine, Pending};
use crate::{
    ApprovalDecision, ApprovalKindTag, ApprovalRequest, EngineEvent, RememberedApproval, Result,
    RunConsent, headless_decision, util::lock,
};
use tokio::sync::oneshot;

impl LocalEngine {
    /// Decides one approval request: remembered approvals first (every engine), then, headless, the
    /// CLI grants of the run that raised it and otherwise a denial; the app asks its user.
    /// `consent` is the raising run's consent (its origin and `--approve` grants); without it the run
    /// is found through `details.job`. Raises `ApprovalRequested` / `ApprovalResolved` either way.
    pub async fn request_approval_with(
        &self,
        req: ApprovalRequest,
        consent: Option<RunConsent>,
    ) -> Result<ApprovalDecision> {
        self.hub
            .publish(EngineEvent::ApprovalRequested { req: req.clone() });
        // A caller that stops waiting (Stop, Ctrl-C, a cancelled request) drops this future: its question goes too,
        // and everyone hears that it is over, whether it was answered just before or not.
        let asked_for = Withdraw {
            engine: self,
            id: Some(req.id.clone()),
        };
        let decision = self.decide_inner(&req, consent).await;
        asked_for.answered();
        self.hub.publish(EngineEvent::ApprovalResolved {
            id: req.id.clone(),
            decision: decision.clone(),
        });
        Ok(decision)
    }

    /// Whether a remembered answer or a rule of Preferences > Agents and Approvals allows it without a question.
    pub(super) fn settled(&self, kind: &crate::ApprovalKind, origin: &graft_graph::Origin) -> bool {
        !self.always_asked(kind)
            && (self.remembered.is_remembered(kind)
                || lock(&self.policy).allows(kind.tag(), origin))
    }

    /// Building an environment that is built on demand is always a question, whatever was remembered or allowed: the
    /// question names what it downloads and its licence.
    fn always_asked(&self, kind: &crate::ApprovalKind) -> bool {
        matches!(kind, crate::ApprovalKind::SyncEnvironment { env } if !self.on_demand_envs(env).is_empty())
    }

    async fn decide_inner(
        &self,
        req: &ApprovalRequest,
        consent: Option<RunConsent>,
    ) -> ApprovalDecision {
        let asked = self.always_asked(&req.kind);
        if !asked && self.remembers(&req.kind) {
            tracing::info!("approval {}: remembered ({})", req.kind.tag(), req.summary);
            return ApprovalDecision::Approved { remember: false };
        }
        if !asked && lock(&self.policy).allows(req.kind.tag(), &req.origin) {
            tracing::info!(
                "approval {}: allowed in Preferences > Agents and Approvals ({})",
                req.kind.tag(),
                req.summary
            );
            return ApprovalDecision::Approved { remember: false };
        }
        if self.headless {
            let consent = consent.or_else(|| {
                let job = req.details.get("job")?.as_str()?;
                lock(&self.consents)
                    .get(&graft_engine::JobId(job.to_owned()))
                    .cloned()
            });
            return headless_decision(req, consent.as_ref());
        }
        let (answer, wait) = oneshot::channel();
        // A second request with the same id replaces the first; its waiter is told so.
        lock(&self.pending).insert(
            req.id.clone(),
            Pending {
                req: req.clone(),
                answer,
            },
        );
        wait.await.unwrap_or(ApprovalDecision::Denied {
            reason: Some("the approval was withdrawn before it was answered".into()),
        })
    }

    /// Stop in the app: every run still waiting at an approval ends now, whoever asked for it.
    pub fn stop_waiting_runs(&self) {
        for req in self.pending_approvals() {
            if is_waiting_run(&req) {
                self.resolve_approval(
                    &req.id,
                    ApprovalDecision::Denied {
                        reason: Some("stopped in the app before it started".into()),
                    },
                );
            }
        }
    }

    /// Whether a run is waiting at an approval ([`Self::stop_waiting_runs`] would end it).
    pub fn has_waiting_runs(&self) -> bool {
        lock(&self.pending).values().any(|p| is_waiting_run(&p.req))
    }

    /// The app's answer to a queued request (`true` when it was still waiting). "Remember" is written
    /// here and only here.
    pub fn resolve_approval(&self, id: &str, decision: ApprovalDecision) -> bool {
        let Some(p) = lock(&self.pending).remove(id) else {
            return false;
        };
        if matches!(decision, ApprovalDecision::Approved { remember } if p.req.kind.keeps(remember))
            && let Err(e) = self.remembered.remember(&p.req.kind, &p.req.summary)
        {
            tracing::warn!("approvals.json: {e}; the approval was not remembered");
        }
        p.answer.send(decision).is_ok()
    }

    /// Requests waiting for the user (the app's approval queue), oldest first by id.
    pub fn pending_approvals(&self) -> Vec<ApprovalRequest> {
        let mut all: Vec<ApprovalRequest> = lock(&self.pending)
            .values()
            .map(|p| p.req.clone())
            .collect();
        all.sort_by(|a, b| a.id.cmp(&b.id));
        all
    }

    /// Whether the user said yes to this before and it was kept.
    pub fn remembers(&self, kind: &crate::ApprovalKind) -> bool {
        kind.keeps(true) && self.remembered.is_remembered(kind)
    }

    /// The settings list of remembered approvals.
    pub fn remembered_approvals(&self) -> Vec<RememberedApproval> {
        self.remembered.list()
    }

    pub fn forget_approval(&self, kind: ApprovalKindTag, subject_hash: &str) -> Result<bool> {
        self.remembered
            .forget(kind, subject_hash)
            .map_err(|e| crate::util::io_err("approvals.json", e))
    }
}

/// The key of an approval's details that marks it as raised by a run that has no job yet.
pub(super) const WAITING_RUN: &str = "waiting_run";

fn is_waiting_run(req: &ApprovalRequest) -> bool {
    req.details.get(WAITING_RUN).is_some()
}

/// Takes a question back when nobody waits for its answer any more.
struct Withdraw<'a> {
    engine: &'a LocalEngine,
    id: Option<String>,
}

impl Withdraw<'_> {
    fn answered(mut self) {
        self.id = None;
    }
}

impl Drop for Withdraw<'_> {
    fn drop(&mut self) {
        let Some(id) = self.id.take() else { return };
        lock(&self.engine.pending).remove(&id);
        self.engine.hub.publish(EngineEvent::ApprovalResolved {
            id,
            decision: ApprovalDecision::Denied {
                reason: Some("stopped before it was answered".into()),
            },
        });
    }
}

#[cfg(test)]
#[path = "approve_tests.rs"]
mod tests;
