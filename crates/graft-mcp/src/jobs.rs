//! Runs: `run`, `job_status`, `cancel_job`, and the shared final report.

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult, bad_args},
    results::{ApprovalNote, JobAnswer, JobBrief, Nothing, RunAnswer},
    wait::{WaitOutcome, is_terminal, wait_for},
};
use graft_core::graph::{HeldFor, HeldNode, Hold};
use graft_core::types::PortName;
use graft_core::{CacheMode, EngineEvent, GraphSource, JobId, JobStatus, RunRequest, RunTargets};
use serde_json::{Map, Value};
use std::time::Duration;

type Args = Option<Map<String, Value>>;

pub(crate) fn targets(tool: &str, v: Option<Value>) -> Result<RunTargets, Reply> {
    match v {
        None => Ok(RunTargets::AllOutputs),
        Some(Value::String(s)) if s == "interface" => Ok(RunTargets::Interface),
        Some(Value::String(s)) if s == "all_outputs" => Ok(RunTargets::AllOutputs),
        Some(v @ Value::Array(_)) => serde_json::from_value(v)
            .map(RunTargets::Nodes)
            .map_err(|e| bad_args(tool, format!("targets: {e}"))),
        Some(_) => Err(bad_args(
            tool,
            "targets is a list of node ids, or \"interface\"",
        )),
    }
}

pub(crate) fn hold(of: &[HeldFor]) -> Hold {
    Hold {
        requests: of.contains(&HeldFor::Requests),
        files: of.contains(&HeldFor::Files),
    }
}

/// Builds the request an agent may make: origin MCP and never any approval grants.
pub(crate) fn mcp_request(
    c: &Call<'_>,
    source: GraphSource,
    inputs: std::collections::BTreeMap<String, Value>,
    targets: RunTargets,
    count: u32,
) -> RunRequest {
    RunRequest {
        source,
        inputs: inputs
            .into_iter()
            .map(|(k, v)| (PortName::new(k), v))
            .collect(),
        set: vec![],
        targets,
        count,
        priority: 0,
        approvals: vec![],
        cache: CacheMode::default(),
        hold: Default::default(),
        origin: c.origin(),
    }
}

/// Queues the request's jobs. A caller that gives the call up while the run waits for an approval (the Python setup)
/// stops it at once: the run is dropped and its question goes away. Given up otherwise, the jobs it queues are
/// cancelled, so none is left behind.
pub(crate) async fn start(c: &Call<'_>, req: RunRequest) -> Result<Vec<JobId>, Reply> {
    let events = c.engine.subscribe();
    let origin = req.origin.clone();
    let run = c.engine.run(req);
    let cancelled = c.caller.cancelled();
    tokio::pin!(run, cancelled);
    let (mut asked, mut given_up, mut listening) = (None, false, true);
    loop {
        tokio::select! {
            jobs = &mut run => {
                let jobs = jobs.map_err(|e| crate::names::refusal(c.assets, e))?;
                if !given_up {
                    c.assets.began(&jobs);
                    return Ok(jobs);
                }
                for job in jobs {
                    if let Err(e) = c.engine.cancel(job).await {
                        tracing::debug!("cancel after client cancellation: {}", crate::reply::code(e));
                    }
                }
                return Err(Reply::error("cancelled: the runs it queued were stopped"));
            }
            event = events.recv(), if listening => match event {
                Ok(EngineEvent::ApprovalRequested { req }) if req.origin == origin => asked = Some(req.id),
                Ok(EngineEvent::ApprovalResolved { id, .. }) if asked.as_ref() == Some(&id) => asked = None,
                Ok(_) => {}
                Err(_) => listening = false,
            },
            () = &mut cancelled, if !given_up => given_up = true,
        }
        if given_up && asked.is_some() {
            return Err(Reply::error("cancelled before the run started"));
        }
    }
}

/// Queues the request; with `wait` waits for the jobs and returns the final report.
pub(crate) async fn queue_and_report(c: &Call<'_>, req: RunRequest, wait: bool) -> ToolResult {
    let events = c.engine.subscribe();
    let jobs = start(c, req).await?;
    if !wait {
        return Ok(Reply::json(&RunAnswer {
            job_ids: jobs,
            status: None,
            jobs: None,
            approvals: vec![],
            held: vec![],
        }));
    }
    let mut outcome = wait_for(c, events, &jobs, None).await?;
    keep_back(c, &mut outcome.snapshots).await;
    Ok(report(&jobs, &outcome))
}

pub async fn run(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::Run = parse("run", a)?;
    let source = c.source(a.doc, a.path, a.graph).await?;
    let mut req = mcp_request(
        c,
        source,
        a.inputs,
        targets("run", a.targets)?,
        a.count.unwrap_or(1),
    );
    req.hold = hold(&a.hold);
    queue_and_report(c, req, a.wait).await
}

pub async fn job_status(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::JobStatus = parse("job_status", a)?;
    let job = JobId(a.job_id);
    let events = c.engine.subscribe();
    let mut snap = c.engine.job_status(job.clone()).await?;
    if !a.wait || is_terminal(snap.status) {
        keep_back(c, std::slice::from_mut(&mut snap)).await;
        return Ok(single(&snap, &[], false, a.brief));
    }
    let timeout = a
        .timeout_s
        .filter(|t| t.is_finite())
        .map(|t| Duration::from_secs_f64(t.clamp(0.0, 86_400.0)));
    let mut outcome = wait_for(c, events, std::slice::from_ref(&job), timeout).await?;
    keep_back(c, &mut outcome.snapshots).await;
    Ok(single(
        &outcome.snapshots[0],
        &outcome.approvals,
        outcome.timed_out,
        a.brief,
    ))
}

/// Takes out the texts that are an asset's own and that the user does not want to be read; everything else is by path.
async fn keep_back(c: &Call<'_>, jobs: &mut [graft_core::JobSnapshot]) {
    for job in jobs {
        let texts = job.outputs.iter().filter(|o| o.text.is_some());
        let texts: Vec<graft_core::OutputRecord> = texts.cloned().collect();
        let kept = crate::shown::withheld(c, &texts).await;
        let shown = job.outputs.iter_mut().filter(|o| o.text.is_some());
        for (n, o) in shown.enumerate() {
            if let Some(why) = kept.get(&n) {
                o.text = Some(format!("not shown: {why}"));
            }
        }
    }
}

pub(crate) async fn cancel_job(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::CancelJob = parse("cancel_job", a)?;
    c.engine.cancel(JobId(a.job_id)).await?;
    Ok(Reply::json(&Nothing {}))
}

pub(crate) async fn queue(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::Queue = parse("queue", a)?;
    Ok(Reply::json(&c.engine.queue(a.action, c.origin()).await?))
}

fn single(
    snap: &graft_core::JobSnapshot,
    approvals: &[ApprovalNote],
    timed_out: bool,
    brief: bool,
) -> Reply {
    match brief {
        true => Reply::json(&JobBrief::new(snap, approvals, timed_out)),
        false => Reply::json(&JobAnswer {
            job: snap.clone(),
            approvals: approvals.to_vec(),
            timed_out,
        }),
    }
    .flag_error(matches!(
        snap.status,
        JobStatus::Failed | JobStatus::Cancelled
    ))
}

/// The final report of queued jobs: overall status, each job's snapshot (errors verbatim) and the
/// approvals that were requested, with the reason when denied.
pub fn report(jobs: &[JobId], o: &WaitOutcome) -> Reply {
    let failed = o
        .snapshots
        .iter()
        .any(|s| matches!(s.status, JobStatus::Failed | JobStatus::Cancelled));
    let status = o
        .snapshots
        .iter()
        .map(|s| s.status)
        .find(|s| *s != JobStatus::Succeeded)
        .unwrap_or(JobStatus::Succeeded);
    let mut held: Vec<HeldNode> = Vec::new();
    for h in o.snapshots.iter().flat_map(|s| &s.held) {
        if !held.contains(h) {
            held.push(h.clone());
        }
    }
    Reply::json(&RunAnswer {
        job_ids: jobs.to_vec(),
        status: Some(status),
        jobs: Some(o.snapshots.clone()),
        approvals: o.approvals.clone(),
        held,
    })
    .flag_error(failed)
}
