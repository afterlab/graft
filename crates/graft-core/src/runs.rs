//! Runs as an agent sees and steers them, and runs with other values (contract: core-api.md §12). Added in 0.1.6.

use crate::QueueStatus;
use graft_engine::{ErrorSummary, JobBatch, JobId, JobStatus};
use graft_graph::Origin;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, fmt, str::FromStr};

/// The most sets of values one request runs.
pub const MOST_SETS: usize = 64;
/// The most `node:port` targets of one run.
pub const MOST_PORT_TARGETS: usize = 9;
/// The Assistant starts up to so many runs with one call; above it the user is asked.
pub const MANY_RUNS: u32 = 8;

/// Values for one run, by `node:port` (`sampler:steps`). Inside a subgraph `sg_1/sampler:steps`, with the id of the
/// subgraph: it holds for every call of it.
pub type ValueSet = BTreeMap<String, Value>;

/// Runs that leave the workflow as it is and differ in some values: one run per set, as often as `count` says.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ValueSets {
    /// Up to [`MOST_SETS`]. None: the workflow as it is.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sets: Vec<ValueSet>,
    #[serde(default)]
    pub seed: SetSeed,
}

impl ValueSets {
    pub fn is_none(&self) -> bool {
        self.sets.is_empty()
    }
}

/// Which seeds the sets of a request get; a seed that a set names itself stays.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum SetSeed {
    /// Drawn once for all sets, so that only the values differ.
    #[default]
    Same,
    /// Each run draws its own.
    Each,
}

/// A run by its job, or all runs of a batch: `batch:` and the batch's first job.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(try_from = "String", into = "String")]
#[schemars(with = "String")]
pub enum RunRef {
    Job(JobId),
    Batch(JobId),
}

impl FromStr for RunRef {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let (id, batch) = match s.strip_prefix("batch:") {
            Some(id) => (id, true),
            None => (s, false),
        };
        if id.is_empty() {
            return Err("give the id of a job, or batch: and the id of its first job".into());
        }
        let id = JobId(id.to_owned());
        Ok(if batch {
            Self::Batch(id)
        } else {
            Self::Job(id)
        })
    }
}

impl TryFrom<String> for RunRef {
    type Error = String;

    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

impl From<RunRef> for String {
    fn from(r: RunRef) -> Self {
        r.to_string()
    }
}

impl fmt::Display for RunRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Job(job) => f.write_str(&job.0),
            Self::Batch(first) => write!(f, "batch:{}", first.0),
        }
    }
}

/// What [`crate::EngineApi::list_runs`] gives, the newest first.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunQuery {
    /// Only these; all when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jobs: Vec<RunRef>,
    /// Only runs in this state; `running` is `compiling` too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<JobStatus>,
    /// At most so many single runs.
    pub limit: u32,
}

impl Default for RunQuery {
    fn default() -> Self {
        Self {
            jobs: Vec::new(),
            state: None,
            limit: 20,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunsPage {
    #[serde(flatten)]
    pub queue: QueueStatus,
    /// Each batch in one line.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub batches: Vec<BatchRow>,
    pub runs: Vec<RunRow>,
    /// Runs past the limit.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub more: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BatchRow {
    /// `batch:j...`, as the other calls take it.
    pub batch: RunRef,
    pub workflow: String,
    /// The agent that began it; none: the user.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    pub total: u32,
    pub done: u32,
    pub failed: u32,
    pub cancelled: u32,
    pub running: u32,
    pub waiting: u32,
    /// Told from the third run that ended: the middle of their times, for those left.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_ms: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunRow {
    pub job: JobId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<JobBatch>,
    pub workflow: String,
    /// The agent that began it; none: the user.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    pub status: JobStatus,
    /// The node that runs now, and its step of how many.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// In one line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// What it was given in place of the values of the workflow.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: ValueSet,
}

/// What [`crate::EngineApi::control_runs`] does with runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunsAction {
    /// Runs failed and cancelled ones again with the same seeds, values and hold, as a new batch of who asks.
    Retry,
    /// Puts waiting runs before all others, in the order given.
    First,
    Cancel,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunsControl {
    pub action: RunsAction,
    /// Empty: every run that `origin` began.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jobs: Vec<RunRef>,
    /// Only those of them in this state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<JobStatus>,
    /// An agent's call asks the user before it cancels runs of theirs or puts its own before them.
    pub origin: Origin,
}

/// What became of a [`RunsControl`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunsChanged {
    /// The runs it was done to.
    pub jobs: Vec<JobId>,
    /// After `retry`: the new runs, in the same order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub new: Vec<JobId>,
    /// Those that stayed as they were.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left: Vec<RunLeft>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunLeft {
    pub job: JobId,
    pub why: String,
}

/// The log of one run in short.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunLog {
    pub job: JobId,
    pub status: JobStatus,
    /// The first thing that went wrong.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<ErrorSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<RunWarning>,
    /// The lines round the error, else the last ones, oldest first.
    pub lines: Vec<String>,
    /// Lines that are kept and not told here.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub more: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunWarning {
    pub node: String,
    pub message: String,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_is_named_apart_from_its_first_run() {
        let id = JobId("j1".into());
        assert_eq!("j1".parse(), Ok(RunRef::Job(id.clone())));
        assert_eq!("batch:j1".parse(), Ok(RunRef::Batch(id.clone())));
        assert_eq!(serde_json::json!(RunRef::Batch(id)), "batch:j1");
        assert!("".parse::<RunRef>().is_err() && "batch:".parse::<RunRef>().is_err());
    }
}
