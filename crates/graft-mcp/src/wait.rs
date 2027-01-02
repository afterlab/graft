//! Waiting for jobs: progress notifications, client cancellation and the approvals met on the way.

use crate::{call::Call, reply::Reply, results::ApprovalNote};
use graft_core::{
    ApprovalDecision, ApprovalKindTag, EngineEvent, EventStream, JobId, JobSnapshot, JobStatus,
    NodeRunState, QueueAction,
};
use graft_engine::{PauseReason, RunEvent};
use std::{collections::HashMap, time::Duration};
use tokio::time::{Instant, interval, sleep_until};

pub fn is_terminal(s: JobStatus) -> bool {
    matches!(
        s,
        JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled
    )
}

pub struct WaitOutcome {
    pub snapshots: Vec<JobSnapshot>,
    /// What happened to approval requests while waiting (requested, approved, denied with reason).
    pub approvals: Vec<ApprovalNote>,
    pub timed_out: bool,
}

/// Progress is counted in nodes plus one step per job for its end (a running node counts its
/// fraction, an ended job all of it), so only the last end reaches the total; nodes of a loop or map element (`n_loop[3]/n_add`) are not counted, their number is not
/// known before they run, but their messages are sent. The message says what runs. Values only grow, as the protocol asks. Node events are
/// coalesced to one notification per `NODE_EVERY` (a loop emits thousands); job states and
/// approvals are sent at once.
struct Progress {
    fractions: HashMap<(JobId, String), f64>,
    /// Per job: the sum of its node fractions, its node count, whether it ended.
    jobs: HashMap<JobId, JobProgress>,
    last: Option<f64>,
    sent_at: Option<Instant>,
    /// A coalesced node message not sent yet.
    pending: Option<String>,
}

#[derive(Default)]
struct JobProgress {
    sum: f64,
    nodes: usize,
    /// Its end was reported (from the event, or from a status poll when the event came late).
    ended: bool,
}

const NODE_EVERY: Duration = Duration::from_millis(250);

impl Progress {
    fn new() -> Self {
        Self {
            fractions: HashMap::new(),
            jobs: HashMap::new(),
            last: None,
            sent_at: None,
            pending: None,
        }
    }
    /// Node counts grow while a job compiles. Reports the jobs a poll found ended before their
    /// event arrived.
    async fn sizes(&mut self, call: &Call<'_>, snapshots: &[JobSnapshot], wants: bool) {
        for s in snapshots {
            let j = self.jobs.entry(s.job.clone()).or_default();
            j.nodes = j.nodes.max(s.nodes.keys().filter(|n| counted(n)).count());
        }
        for s in snapshots.iter().filter(|s| is_terminal(s.status)) {
            self.end(call, &s.job, s.status, wants).await;
        }
    }
    /// A job ended: all of its nodes count, and the client hears it once.
    async fn end(&mut self, call: &Call<'_>, job: &JobId, status: JobStatus, wants: bool) {
        let j = self.jobs.entry(job.clone()).or_default();
        if j.ended {
            return;
        }
        j.ended = true;
        if wants {
            self.send(call, format!("job {}: {}", job.0, status_word(status)))
                .await;
        }
    }
    fn set(&mut self, job: &JobId, node: String, frac: f64) {
        if !counted(&node) {
            return;
        }
        let old = self
            .fractions
            .insert((job.clone(), node), frac)
            .unwrap_or(0.0);
        self.jobs.entry(job.clone()).or_default().sum += frac - old;
    }
    fn value(&self) -> f64 {
        self.jobs
            .values()
            .map(|j| {
                if j.ended {
                    (j.nodes + 1) as f64
                } else {
                    j.sum.min(j.nodes as f64)
                }
            })
            .sum()
    }
    fn total(&self) -> Option<f64> {
        let t: usize = self.jobs.values().map(|j| j.nodes + 1).sum();
        (t > 0).then_some(t as f64)
    }
    /// Sends now: the real value, or just above the last one when only the message changed.
    async fn send(&mut self, call: &Call<'_>, message: String) {
        let v = match self.last {
            Some(last) => self.value().max(last + 1e-6),
            None => self.value(),
        };
        self.last = Some(v);
        self.sent_at = Some(Instant::now());
        self.pending = None;
        let total = self.total().map(|t| t.max(v));
        call.progress(v, total, message).await;
    }
    /// A node message: sent when the last notification is older than `NODE_EVERY`, else kept for
    /// the next tick.
    async fn node(&mut self, call: &Call<'_>, message: String) {
        if self.sent_at.is_some_and(|t| t.elapsed() < NODE_EVERY) {
            self.pending = Some(message);
        } else {
            self.send(call, message).await;
        }
    }
    async fn flush(&mut self, call: &Call<'_>) {
        if let Some(m) = self.pending.take() {
            self.send(call, m).await;
        }
    }
}

/// A node of the compiled graph, not one element run of a loop or map.
fn counted(node: &str) -> bool {
    !node.contains('[')
}

fn status_word(s: JobStatus) -> String {
    serde_json::to_value(s)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{s:?}").to_lowercase())
}

fn state_word(s: &NodeRunState) -> &'static str {
    match s {
        NodeRunState::Queued => "queued",
        NodeRunState::Cached => "cached",
        NodeRunState::Running { .. } => "running",
        NodeRunState::Done { .. } => "done",
        NodeRunState::Failed { .. } => "failed",
        NodeRunState::Cancelled => "cancelled",
        NodeRunState::Skipped => "skipped",
    }
}

/// How long a pause that somebody made lasts before a call that waits is answered.
const PAUSE: Duration = Duration::from_secs(3);

/// Whether none of these jobs can go on before somebody resumes the queue. A pause for disk space ends by itself.
async fn held(call: &Call<'_>, snapshots: &[JobSnapshot]) -> bool {
    let open = || snapshots.iter().filter(|s| !is_terminal(s.status));
    if !open().all(|s| s.status == JobStatus::Queued && s.paused.is_some()) {
        return false;
    }
    let queue = call.engine.queue(QueueAction::Status, call.origin()).await;
    // An engine that cannot tell knows only the pause for space.
    let pause = queue.ok().and_then(|q| q.paused);
    pause.is_some_and(|p| p.reason != PauseReason::DiskSpace)
}

async fn poll(call: &Call<'_>, jobs: &[JobId]) -> Result<Vec<JobSnapshot>, Reply> {
    let mut out = Vec::with_capacity(jobs.len());
    for j in jobs {
        out.push(call.engine.job_status(j.clone()).await?);
    }
    Ok(out)
}

/// Waits until every job ended, `timeout` passed, the queue was paused by somebody and none of the jobs runs, or the client cancelled the request (which cancels
/// those of the jobs it began). `events` must have been subscribed before the jobs were queued.
pub async fn wait_for(
    call: &Call<'_>,
    events: EventStream,
    jobs: &[JobId],
    timeout: Option<Duration>,
) -> Result<WaitOutcome, Reply> {
    let mut snapshots = poll(call, jobs).await?;
    let mut progress = Progress::new();
    let wants = call.wants_progress();
    progress.sizes(call, &snapshots, wants).await;
    if wants {
        for s in snapshots.iter().filter(|s| !is_terminal(s.status)) {
            progress
                .send(call, format!("job {}: {}", s.job.0, status_word(s.status)))
                .await;
        }
    }
    let mut approvals = Vec::new();
    let deadline = timeout.map(|d| Instant::now() + d);
    let mut tick = interval(Duration::from_millis(750));
    let mut events_open = true;
    let mut timed_out = false;
    let mut held_since: Option<Instant> = None;

    while !snapshots.iter().all(|s| is_terminal(s.status)) {
        let mut recheck = false;
        tokio::select! {
            () = call.caller.cancelled() => {
                let open = snapshots.iter().filter(|s| !is_terminal(s.status));
                // A run it only looked at, one of the user perhaps, goes on.
                let (mine, others): (Vec<_>, Vec<_>) = open.partition(|s| call.assets.has_begun(&s.job));
                for s in mine {
                    if let Err(e) = call.engine.cancel(s.job.clone()).await {
                        tracing::debug!("cancel after client cancellation: {}", crate::reply::code(e));
                    }
                }
                return Err(Reply::error(match others.is_empty() {
                    true => "the request was cancelled by the client; its jobs were cancelled",
                    false => "the request was cancelled by the client; runs it did not begin go on",
                }));
            }
            _ = sleep_until(deadline.unwrap_or_else(Instant::now)), if deadline.is_some() => {
                timed_out = true;
                break;
            }
            ev = events.recv(), if events_open => match ev {
                Ok(e) => recheck = on_event(call, jobs, &mut progress, &mut approvals, e, wants).await,
                Err(_) => events_open = false,
            },
            _ = tick.tick() => {
                recheck = true;
                progress.flush(call).await;
                // Hours can pass until they resume: the caller learns that its jobs wait, and why (`paused`).
                held_since = match held(call, &snapshots).await {
                    true => held_since.or_else(|| Some(Instant::now())),
                    false => None,
                };
                if held_since.is_some_and(|t| t.elapsed() >= PAUSE) {
                    break;
                }
            }
        }
        if recheck {
            snapshots = poll(call, jobs).await?;
            progress.sizes(call, &snapshots, wants).await;
        }
    }
    Ok(WaitOutcome {
        snapshots,
        approvals,
        timed_out,
    })
}

/// Returns true when job state changed and should be re-read. `wants`: the client sent a progress
/// token (otherwise nothing is formatted for it).
async fn on_event(
    call: &Call<'_>,
    jobs: &[JobId],
    p: &mut Progress,
    approvals: &mut Vec<ApprovalNote>,
    event: EngineEvent,
    wants: bool,
) -> bool {
    match event {
        EngineEvent::Run { run } => match run {
            RunEvent::JobStarted { job } if jobs.contains(&job) => {
                if wants {
                    p.send(call, format!("job {}: running", job.0)).await;
                }
                true
            }
            RunEvent::NodeProgress {
                job,
                node,
                step,
                total,
                activity,
                ..
            } if jobs.contains(&job) => {
                let frac = if total == 0 {
                    0.0
                } else {
                    (f64::from(step) / f64::from(total)).min(1.0)
                };
                p.set(&job, node.clone(), frac);
                if wants {
                    let what = if activity.is_empty() {
                        "running"
                    } else {
                        activity.as_str()
                    };
                    p.node(call, format!("{node}: {what} {step}/{total}")).await;
                }
                false
            }
            RunEvent::NodeState { job, node, state } if jobs.contains(&job) => {
                if !matches!(state, NodeRunState::Queued | NodeRunState::Running { .. }) {
                    p.set(&job, node.clone(), 1.0);
                }
                if wants && !matches!(state, NodeRunState::Queued) {
                    p.node(call, format!("{node}: {}", state_word(&state)))
                        .await;
                }
                false
            }
            RunEvent::JobFinished { job, status, .. } if jobs.contains(&job) => {
                p.end(call, &job, status, wants).await;
                true
            }
            _ => false,
        },
        // Jobs that wait do not start until there is room: the client learns why.
        EngineEvent::Storage { state, .. } => {
            if wants && let Some(pause) = state.paused {
                p.send(call, pause.message).await;
            }
            false
        }
        EngineEvent::ApprovalRequested { req } => {
            // Another agent's question is not this call's, and one about an asset or about seeing results is no run's.
            let asset = matches!(
                req.kind.tag(),
                ApprovalKindTag::AssetChange
                    | ApprovalKindTag::AssetRead
                    | ApprovalKindTag::ResultRead
                    | ApprovalKindTag::FileUse
            );
            if asset || req.origin != call.origin() {
                return false;
            }
            let message = if call.attached {
                format!("waiting for approval in the Graft app: {}", req.summary)
            } else {
                format!("approval needed: {}", req.summary)
            };
            approvals.push(ApprovalNote {
                id: req.id,
                kind: req.kind,
                summary: req.summary,
                state: "requested".into(),
                reason: None,
            });
            if wants {
                p.send(call, message).await;
            }
            false
        }
        EngineEvent::ApprovalResolved { id, decision } => {
            let Some(asked) = approvals.iter_mut().find(|a| a.id == id) else {
                return false;
            };
            (asked.state, asked.reason) = match decision {
                ApprovalDecision::Approved { .. } => ("approved".into(), None),
                ApprovalDecision::Denied { reason } => ("denied".into(), reason),
            };
            true
        }
        _ => false,
    }
}
