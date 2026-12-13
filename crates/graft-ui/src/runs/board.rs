//! The jobs the engine reported, newest first: status, the nodes each ran in order with their
//! timings, the failure, and which node is executing now with its step and an ETA. Fed by the
//! bridge from `RunEvent`; read by the Queue panel and the status bar.

use graft_engine::{ErrorSummary, JobId, JobStatus, NodeRunState, RunEvent};
use std::collections::VecDeque;
use std::time::Instant;

/// Jobs kept; older finished ones drop off the end of the list. Queued and running jobs always stay.
const KEEP_JOBS: usize = 40;

#[derive(Clone, Debug)]
pub struct NodeEntry {
    /// The node path as the engine names it.
    pub node: String,
    pub state: NodeRunState,
    /// When the node first reported running (timeline offset), and how long it took once done.
    pub started: Option<Instant>,
    pub ms: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct JobRun {
    pub id: JobId,
    pub status: JobStatus,
    pub title: String,
    pub started: Option<Instant>,
    pub finished: Option<Instant>,
    pub nodes: Vec<NodeEntry>,
    pub error: Option<ErrorSummary>,
    pub outputs: usize,
}

impl JobRun {
    fn new(id: JobId) -> Self {
        Self {
            id,
            status: JobStatus::Queued,
            title: String::new(),
            started: None,
            finished: None,
            nodes: Vec::new(),
            error: None,
            outputs: 0,
        }
    }

    pub fn live(&self) -> bool {
        matches!(
            self.status,
            JobStatus::Queued | JobStatus::Compiling | JobStatus::Running
        )
    }

    /// Seconds since the job began running (to its end once finished).
    pub fn elapsed_ms(&self) -> Option<u64> {
        let start = self.started?;
        Some(
            self.finished
                .unwrap_or_else(Instant::now)
                .duration_since(start)
                .as_millis() as u64,
        )
    }

    pub fn done_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| {
                matches!(
                    n.state,
                    NodeRunState::Done { .. }
                        | NodeRunState::Cached
                        | NodeRunState::Skipped
                        | NodeRunState::Cancelled
                )
            })
            .count()
    }

    fn entry(&mut self, node: &str) -> &mut NodeEntry {
        let at = match self.nodes.iter().position(|n| n.node == node) {
            Some(at) => at,
            None => {
                self.nodes.push(NodeEntry {
                    node: node.to_owned(),
                    state: NodeRunState::Queued,
                    started: None,
                    ms: None,
                });
                self.nodes.len() - 1
            }
        };
        &mut self.nodes[at]
    }
}

/// The node being executed now.
#[derive(Clone, Debug)]
pub struct Running {
    pub job: JobId,
    pub node: String,
    pub step: u32,
    pub total: u32,
    pub activity: String,
    /// A rough time to finish this node from its pace so far.
    pub eta_ms: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub struct RunBoard {
    jobs: VecDeque<JobRun>,
    /// Titles given before the engine's first event for the job arrived.
    titles: Vec<(JobId, String)>,
}

impl RunBoard {
    /// Newest first.
    pub fn jobs(&self) -> impl Iterator<Item = &JobRun> {
        self.jobs.iter()
    }

    pub fn job(&self, id: &JobId) -> Option<&JobRun> {
        self.jobs.iter().find(|j| j.id == *id)
    }

    /// Jobs waiting to start.
    pub fn waiting(&self) -> usize {
        self.jobs
            .iter()
            .filter(|j| j.status == JobStatus::Queued)
            .count()
    }

    /// Jobs queued or running.
    pub fn live(&self) -> usize {
        self.jobs.iter().filter(|j| j.live()).count()
    }

    /// Name the jobs a Run started after the graph they run.
    pub fn set_title(&mut self, jobs: &[JobId], title: &str) {
        for id in jobs {
            match self.jobs.iter_mut().find(|j| j.id == *id) {
                Some(job) => job.title = title.to_owned(),
                None => self.titles.push((id.clone(), title.to_owned())),
            }
        }
    }

    /// Names a job after its graph unless a Run of this app named it already (jobs another client
    /// started, such as MCP, have no other name).
    pub fn name_untitled(&mut self, id: &JobId, title: &str) {
        if self.titles.iter().any(|(j, _)| j == id) {
            return;
        }
        if let Some(job) = self
            .jobs
            .iter_mut()
            .find(|j| j.id == *id && j.title.is_empty())
        {
            job.title = title.to_owned();
        }
    }

    /// The node executing now (in the latest running job).
    pub fn running(&self) -> Option<Running> {
        let job = self.jobs.iter().find(|j| j.status == JobStatus::Running)?;
        let entry = job
            .nodes
            .iter()
            .rev()
            .find(|n| matches!(n.state, NodeRunState::Running { .. }))?;
        let NodeRunState::Running {
            step,
            total,
            activity,
        } = &entry.state
        else {
            return None;
        };
        let eta_ms = entry
            .started
            .filter(|_| *step > 0 && total > step)
            .map(|start| {
                let spent = start.elapsed().as_millis() as u64;
                spent * u64::from(total - step) / u64::from(*step)
            });
        Some(Running {
            job: job.id.clone(),
            node: entry.node.clone(),
            step: *step,
            total: *total,
            activity: activity.clone(),
            eta_ms,
        })
    }

    fn job_mut(&mut self, id: &JobId) -> &mut JobRun {
        let at = match self.jobs.iter().position(|j| j.id == *id) {
            Some(at) => at,
            None => {
                let mut job = JobRun::new(id.clone());
                if let Some(at) = self.titles.iter().position(|(j, _)| j == id) {
                    job.title = self.titles.swap_remove(at).1;
                }
                self.jobs.push_front(job);
                // A live job that dropped off would come back on its next event without its start and
                // earlier nodes, so only finished ones go.
                while self.jobs.len() > KEEP_JOBS {
                    let Some(old) = self.jobs.iter().rposition(|j| !j.live()) else {
                        break;
                    };
                    self.jobs.remove(old);
                }
                0
            }
        };
        &mut self.jobs[at]
    }

    pub fn apply(&mut self, event: &RunEvent) {
        match event {
            RunEvent::JobQueued { job } => {
                self.job_mut(job);
            }
            RunEvent::JobStarted { job } => {
                let j = self.job_mut(job);
                j.status = JobStatus::Running;
                j.started = Some(Instant::now());
            }
            RunEvent::NodeState { job, node, state } => {
                let j = self.job_mut(job);
                let entry = j.entry(node);
                if matches!(state, NodeRunState::Running { .. }) && entry.started.is_none() {
                    entry.started = Some(Instant::now());
                }
                if let NodeRunState::Done { ms } = state {
                    entry.ms = Some(*ms);
                }
                entry.state = state.clone();
            }
            RunEvent::NodeProgress {
                job,
                node,
                step,
                total,
                activity,
                ..
            } => {
                let entry = self.job_mut(job).entry(node);
                entry.started.get_or_insert_with(Instant::now);
                entry.state = NodeRunState::Running {
                    step: *step,
                    total: *total,
                    activity: activity.clone(),
                };
            }
            RunEvent::JobFinished {
                job,
                status,
                outputs,
                error,
            } => {
                let j = self.job_mut(job);
                j.status = *status;
                j.finished = Some(Instant::now());
                j.outputs = outputs.len();
                j.error = error.clone();
                // Nodes that never finished (cancel, failure) stop reading as running or queued.
                for n in &mut j.nodes {
                    if matches!(n.state, NodeRunState::Running { .. } | NodeRunState::Queued) {
                        n.state = NodeRunState::Skipped;
                    }
                }
            }
            _ => {}
        }
    }
}
