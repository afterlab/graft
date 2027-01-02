//! The runs of the queue: `queue`, and `log` of `job_status`.

use crate::{
    args::{self, QueueDo, parse},
    call::Call,
    reply::{Reply, ToolResult, bad_args},
};
use graft_core::{JobId, QueueAction, RunQuery, RunsAction, RunsChanged, RunsControl};
use serde_json::{Map, Value};

pub async fn queue(c: &Call<'_>, a: Option<Map<String, Value>>) -> ToolResult {
    let a: args::Queue = parse("queue", a)?;
    let of_runs = !a.jobs.is_empty() || a.state.is_some();
    let whole = async |action| {
        if of_runs || a.limit.is_some() {
            return Err(bad_args(
                "queue",
                "status, pause and resume are about the whole queue: leave out jobs, state and limit",
            ));
        }
        Ok(Reply::json(&c.engine.queue(action, c.origin()).await?))
    };
    let action = match a.action {
        QueueDo::Status => return whole(QueueAction::Status).await,
        QueueDo::Pause => return whole(QueueAction::Pause).await,
        QueueDo::Resume => return whole(QueueAction::Resume).await,
        QueueDo::List => {
            let q = RunQuery {
                jobs: a.jobs,
                state: a.state,
                limit: a.limit.unwrap_or(RunQuery::default().limit),
            };
            return Ok(Reply::json(&c.engine.list_runs(q).await?));
        }
        QueueDo::Retry => RunsAction::Retry,
        QueueDo::First => RunsAction::First,
        QueueDo::Cancel => RunsAction::Cancel,
    };
    if a.limit.is_some() {
        return Err(bad_args("queue", "limit goes with list only"));
    }
    let req = RunsControl {
        action,
        jobs: a.jobs,
        state: a.state,
        origin: c.origin(),
    };
    let done = steer(c, req).await??;
    c.assets.began(&done.new);
    Ok(Reply::json(&done))
}

/// Given up by its caller while the user is asked, the call ends with its question and nothing is done.
pub(crate) async fn steer(
    c: &Call<'_>,
    req: RunsControl,
) -> Result<graft_core::Result<RunsChanged>, Reply> {
    tokio::select! {
        done = c.engine.control_runs(req) => Ok(done),
        () = c.caller.cancelled() => Err(Reply::error("cancelled before anything was done")),
    }
}

/// `job_status` with `log`.
pub(crate) async fn log(c: &Call<'_>, job: JobId, lines: u32) -> ToolResult {
    Ok(Reply::json(&c.engine.run_log(job, lines).await?))
}
