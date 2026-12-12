//! Waiting for jobs: progress notifications, client cancellation and the approvals met on the way.

use crate::{call::Call, reply::Reply};
use leaxer_core::{ApprovalDecision, EngineEvent, EventStream, JobId, JobSnapshot, JobStatus, NodeRunState, graph::Origin};
use leaxer_engine::RunEvent;
use serde_json::{Value, json};
use std::{collections::HashMap, time::Duration};
use tokio::time::{Instant, interval, sleep_until};

pub fn is_terminal(s: JobStatus) -> bool {
    matches!(s, JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled)
}

pub struct WaitOutcome {
    pub snapshots: Vec<JobSnapshot>,
    /// What happened to approval requests while waiting (requested, approved, denied with reason).
    pub approvals: Vec<Value>,
    pub timed_out: bool,
}

/// Progress is counted in nodes (a running node counts its fraction); the message says what runs.
/// Values only grow, as the protocol asks.
struct Progress {
    fractions: HashMap<(JobId, String), f64>,
    last: f64,
    total: usize,
}

impl Progress {
    fn value(&self) -> f64 {
        self.fractions.values().sum()
    }
    /// The next value to send: the real one, or just above the last when only the message changed.
    fn next(&mut self) -> f64 {
        self.last = self.value().max(self.last + 0.001);
        self.last
    }
    fn total(&self) -> Option<f64> {
        (self.total > 0).then(|| self.total as f64)
    }
}

async fn poll(call: &Call<'_>, jobs: &[JobId]) -> Result<Vec<JobSnapshot>, Reply> {
    let mut out = Vec::with_capacity(jobs.len());
    for j in jobs {
        out.push(call.engine.job_status(j.clone()).await?);
    }
    Ok(out)
}

/// Waits until every job ended, `timeout` passed, or the client cancelled the request (which cancels
/// the jobs). `events` must have been subscribed before the jobs were queued.
pub async fn wait_for(call: &Call<'_>, events: EventStream, jobs: &[JobId], timeout: Option<Duration>) -> Result<WaitOutcome, Reply> {
    let mut snapshots = poll(call, jobs).await?;
    let mut progress = Progress { fractions: HashMap::new(), last: 0.0, total: snapshots.iter().map(|s| s.nodes.len()).sum() };
    let mut approvals = Vec::new();
    let deadline = timeout.map(|d| Instant::now() + d);
    let mut tick = interval(Duration::from_millis(750));
    let mut events_open = true;
    let mut timed_out = false;

    while !snapshots.iter().all(|s| is_terminal(s.status)) {
        let mut recheck = false;
        tokio::select! {
            _ = call.ctx.ct.cancelled() => {
                for s in snapshots.iter().filter(|s| !is_terminal(s.status)) {
                    if let Err(e) = call.engine.cancel(s.job.clone()).await {
                        tracing::debug!("cancel after client cancellation: {e}");
                    }
                }
                return Err(Reply::error("the request was cancelled by the client; its jobs were cancelled"));
            }
            _ = sleep_until(deadline.unwrap_or_else(Instant::now)), if deadline.is_some() => {
                timed_out = true;
                break;
            }
            ev = events.recv(), if events_open => match ev {
                Ok(e) => recheck = on_event(call, jobs, &mut progress, &mut approvals, e).await,
                Err(_) => events_open = false,
            },
            _ = tick.tick() => recheck = true,
        }
        if recheck {
            snapshots = poll(call, jobs).await?;
            progress.total = progress.total.max(snapshots.iter().map(|s| s.nodes.len()).sum());
        }
    }
    Ok(WaitOutcome { snapshots, approvals, timed_out })
}

/// Returns true when job state changed and should be re-read.
async fn on_event(call: &Call<'_>, jobs: &[JobId], p: &mut Progress, approvals: &mut Vec<Value>, event: EngineEvent) -> bool {
    match event {
        EngineEvent::Run { run } => match run {
            RunEvent::NodeProgress { job, node, step, total, activity, .. } if jobs.contains(&job) => {
                let frac = if total == 0 { 0.0 } else { (f64::from(step) / f64::from(total)).min(1.0) };
                p.fractions.insert((job, node.clone()), frac);
                let message = format!("{node}: {activity} {step}/{total}");
                let (v, t) = (p.next(), p.total());
                call.progress(v, t, message).await;
                false
            }
            RunEvent::NodeState { job, node, state } if jobs.contains(&job) => {
                if matches!(state, NodeRunState::Done { .. } | NodeRunState::Cached | NodeRunState::Skipped | NodeRunState::Failed { .. }) {
                    p.fractions.insert((job, node), 1.0);
                }
                false
            }
            RunEvent::JobFinished { job, .. } => jobs.contains(&job),
            _ => false,
        },
        EngineEvent::ApprovalRequested { req } => {
            if !matches!(req.origin, Origin::Mcp { .. }) {
                return false;
            }
            let message = if call.attached {
                format!("waiting for approval in the Leaxer app: {}", req.summary)
            } else {
                format!("approval needed: {}", req.summary)
            };
            approvals.push(json!({"id": req.id, "kind": req.kind, "summary": req.summary, "state": "requested"}));
            let (v, t) = (p.next(), p.total());
            call.progress(v, t, message).await;
            false
        }
        EngineEvent::ApprovalResolved { id, decision } => {
            if !approvals.iter().any(|a| a["id"] == id.as_str()) {
                return false;
            }
            let note = match decision {
                ApprovalDecision::Approved { remember } => json!({"state": "approved", "remembered": remember}),
                ApprovalDecision::Denied { reason } => json!({"state": "denied", "reason": reason}),
            };
            if let Some(a) = approvals.iter_mut().find(|a| a["id"] == id.as_str()) {
                a["state"] = note["state"].clone();
                a["reason"] = note.get("reason").cloned().unwrap_or(Value::Null);
            }
            true
        }
        _ => false,
    }
}
