//! Runs: `run`, `job_status`, `cancel_job`, and the shared final report.

use crate::{
    args::{self, parse},
    call::Call,
    reply::{Reply, ToolResult, bad_args},
    wait::{WaitOutcome, is_terminal, wait_for},
};
use graft_core::types::PortName;
use graft_core::{CacheMode, GraphSource, JobId, JobStatus, RunRequest, RunTargets};
use serde_json::{Map, Value, json};
use std::time::Duration;

type Args = Option<Map<String, Value>>;

fn targets(v: Option<Value>) -> Result<RunTargets, Reply> {
    match v {
        None => Ok(RunTargets::AllOutputs),
        Some(Value::String(s)) if s == "interface" => Ok(RunTargets::Interface),
        Some(Value::String(s)) if s == "all_outputs" => Ok(RunTargets::AllOutputs),
        Some(v @ Value::Array(_)) => serde_json::from_value(v)
            .map(RunTargets::Nodes)
            .map_err(|e| bad_args("run", format!("targets: {e}"))),
        Some(_) => Err(bad_args(
            "run",
            "targets is a list of node ids, or \"interface\"",
        )),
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
        count: count.clamp(1, 64),
        priority: 0,
        approvals: vec![],
        cache: CacheMode::default(),
        origin: c.origin(),
    }
}

/// Queues the request; with `wait` waits for the jobs and returns the final report.
pub(crate) async fn queue_and_report(c: &Call<'_>, req: RunRequest, wait: bool) -> ToolResult {
    let events = c.engine.subscribe();
    let jobs = c.engine.run(req).await?;
    if !wait {
        return Ok(Reply::json(&json!({"job_ids": jobs})));
    }
    let outcome = wait_for(c, events, &jobs, None).await?;
    Ok(report(&jobs, &outcome))
}

pub async fn run(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::Run = parse("run", a)?;
    let source = match a.graph {
        Some(graph) => GraphSource::Graph { graph },
        None => GraphSource::Doc {
            doc: c.doc(a.doc).await?,
        },
    };
    let req = mcp_request(
        c,
        source,
        a.inputs,
        targets(a.targets)?,
        a.count.unwrap_or(1),
    );
    queue_and_report(c, req, a.wait).await
}

pub async fn job_status(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::JobStatus = parse("job_status", a)?;
    let job = JobId(a.job_id);
    let events = c.engine.subscribe();
    let snap = c.engine.job_status(job.clone()).await?;
    if !a.wait || is_terminal(snap.status) {
        return Ok(single(&snap, &[], false));
    }
    let timeout = a
        .timeout_s
        .filter(|t| t.is_finite())
        .map(|t| Duration::from_secs_f64(t.clamp(0.0, 86_400.0)));
    let outcome = wait_for(c, events, std::slice::from_ref(&job), timeout).await?;
    Ok(single(
        &outcome.snapshots[0],
        &outcome.approvals,
        outcome.timed_out,
    ))
}

pub(crate) async fn cancel_job(c: &Call<'_>, a: Args) -> ToolResult {
    let a: args::CancelJob = parse("cancel_job", a)?;
    c.engine.cancel(JobId(a.job_id)).await?;
    Ok(Reply::json(&json!({})))
}

fn single(snap: &graft_core::JobSnapshot, approvals: &[Value], timed_out: bool) -> Reply {
    let mut v = serde_json::to_value(snap).unwrap_or(Value::Null);
    if let Some(o) = v.as_object_mut() {
        if !approvals.is_empty() {
            o.insert("approvals".into(), Value::Array(approvals.to_vec()));
        }
        if timed_out {
            o.insert("timed_out".into(), Value::Bool(true));
        }
    }
    Reply::json(&v).flag_error(matches!(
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
    let mut v = json!({"job_ids": jobs, "status": status, "jobs": o.snapshots});
    if !o.approvals.is_empty() {
        v["approvals"] = Value::Array(o.approvals.clone());
    }
    Reply::json(&v).flag_error(failed)
}
