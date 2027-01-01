//! Runs as agents see and steer them (`list_runs`, `control_runs`, `run_log`), and runs with other values.

use super::LocalEngine;
use crate::{
    JobId, Result, RunLog, RunQuery, RunRequest, RunsChanged, RunsControl, RunsPage, not_built,
};

impl LocalEngine {
    pub(super) async fn page_of_runs(&self, _q: RunQuery) -> Result<RunsPage> {
        Err(not_built("list_runs"))
    }

    pub(super) async fn steer_runs(&self, _req: RunsControl) -> Result<RunsChanged> {
        Err(not_built("control_runs"))
    }

    pub(super) async fn log_of(&self, _job: JobId, _lines: u32) -> Result<RunLog> {
        Err(not_built("run_log"))
    }

    /// A run with sets of values, or with `node:port` targets.
    pub(super) async fn run_with_values(&self, _req: RunRequest) -> Result<Vec<JobId>> {
        Err(not_built("a run with other values or a port as its target"))
    }
}
