//! Run and batches. Run (the Run widget, Run > Run, Ctrl+Enter) queues the workflow on screen as many
//! times as its Run count says (1 to 9999, kept in its document) in one request; the engine gives every
//! run its own random seeds and advances increment seeds by one per run. Run Until Cancelled queues one
//! run, then the next each time the last one finishes, until Cancel Run or a run that fails. The jobs of
//! one Run (or one Run Until Cancelled) are a batch: the Queue groups them, the status bar says "run i
//! of N", and Cancel Run stops all of them. Run to Here (a node's context menu, Run > Run to Selected,
//! Ctrl+Shift+Enter) runs once, only the selected nodes and what they read: the engine's run cache
//! gives back every result an earlier run already made.

use gpui_kit::*;
use graft_core::{CoreError, EngineApi, RunRequest, RunTargets};
use graft_engine::{JobId, JobStatus};
use graft_graph::Origin;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bridge::Severity;
use crate::canvas::RunTicket;
use crate::rt;
use crate::runs::BatchTag;
use crate::shell::Shell;

static NEXT_BATCH: AtomicU64 = AtomicU64::new(1);

/// Run Until Cancelled while it lasts: the workflow it runs, its batch, the runs queued so far and the
/// one in flight.
pub(crate) struct Until {
    uid: u64,
    batch: u64,
    runs: u32,
    job: Option<JobId>,
}

impl Until {
    #[cfg(test)]
    pub(crate) fn of(uid: u64) -> Self {
        Until {
            uid,
            batch: 0,
            runs: 1,
            job: None,
        }
    }

    pub(crate) fn runs(&self) -> u32 {
        self.runs
    }
}

impl Shell {
    /// How many runs Run queues for the workflow on screen.
    pub(crate) fn run_count(&self, cx: &App) -> u32 {
        self.panels.graph().read(cx).run_count()
    }

    pub(crate) fn set_run_count(&mut self, count: u32, cx: &mut Context<Self>) {
        self.graph_do(cx, |c, cx| c.set_run_count(count, cx));
        cx.notify();
    }

    /// Run: queue the workflow on screen its Run count of times.
    pub(crate) fn run_graph(&mut self, cx: &mut Context<Self>) {
        if !self.can_run(cx) || self.publish_gate(crate::shell::publish::Resume::Run, cx) {
            return;
        }
        let count = self.run_count(cx);
        let ticket = self.panels.graph().update(cx, |c, _| c.begin_run(count));
        let tag = (count > 1).then(|| BatchTag {
            id: NEXT_BATCH.fetch_add(1, Ordering::Relaxed),
            index: 1,
            total: Some(count),
        });
        self.submit(ticket, count, tag, RunTargets::AllOutputs, cx);
    }

    /// Run to Here: one run of the selected nodes and what they read.
    pub(crate) fn run_to_selected(&mut self, cx: &mut Context<Self>) {
        if self.bridge.read(cx).engine().is_none() {
            self.tell("No engine is attached.", cx);
            return;
        }
        if self.publish_gate(crate::shell::publish::Resume::RunToHere, cx) {
            return;
        }
        let targets = self.panels.graph().read(cx).run_targets();
        if targets.is_empty() {
            self.tell(
                "Nothing to run: select a node that is not muted or bypassed",
                cx,
            );
            return;
        }
        let ticket = self
            .panels
            .graph()
            .update(cx, |c, _| c.begin_run_to(targets.clone()));
        self.submit(ticket, 1, None, RunTargets::Nodes(targets), cx);
    }

    /// Run > Run Until Cancelled: one run now, the next whenever the last one ends.
    pub(crate) fn run_until_cancelled(&mut self, cx: &mut Context<Self>) {
        if self.until.is_some()
            || !self.can_run(cx)
            || self.publish_gate(crate::shell::publish::Resume::UntilCancelled, cx)
        {
            return;
        }
        let uid = self.panels.graph().read(cx).active_uid();
        self.until = Some(Until {
            uid,
            batch: NEXT_BATCH.fetch_add(1, Ordering::Relaxed),
            runs: 0,
            job: None,
        });
        self.queue_next_until(cx);
    }

    fn can_run(&mut self, cx: &mut Context<Self>) -> bool {
        if self.bridge.read(cx).engine().is_none() {
            self.tell("No engine is attached.", cx);
            return false;
        }
        // Nothing feeds an output node: the engine would queue a job that runs no node and says nothing.
        if !self.panels.graph().read(cx).runs_anything() {
            self.tell("Nothing to run: add a Save or Preview node", cx);
            return false;
        }
        true
    }

    fn queue_next_until(&mut self, cx: &mut Context<Self>) {
        let Some(until) = self.until.as_mut() else {
            return;
        };
        let uid = until.uid;
        until.runs += 1;
        until.job = None;
        let tag = BatchTag {
            id: until.batch,
            index: until.runs,
            total: None,
        };
        match self
            .panels
            .graph()
            .update(cx, |c, _| c.begin_run_of(uid, 1))
        {
            Some(ticket) => self.submit(ticket, 1, Some(tag), RunTargets::AllOutputs, cx),
            None => {
                self.until = None;
                self.tell("Run Until Cancelled stopped: its workflow was closed.", cx);
            }
        }
    }

    /// Run Until Cancelled runs a workflow as it is in its tab: with the tab closed, the run that is going now is
    /// the last one, and the user is told at once.
    pub(crate) fn end_until_closed(&mut self, cx: &mut Context<Self>) {
        let Some(until) = &self.until else { return };
        if self.panels.graph().read(cx).tab_of(until.uid).is_none() {
            self.until = None;
            self.tell(
                "Run Until Cancelled ends with the run that is going now: its workflow was closed.",
                cx,
            );
        }
    }

    /// Called whenever the engine reports: Run Until Cancelled queues its next run once the last one has
    /// ended well, and stops when it failed or was cancelled.
    pub(crate) fn follow_until(&mut self, cx: &mut Context<Self>) {
        let Some(job) = self.until.as_ref().and_then(|u| u.job.clone()) else {
            return;
        };
        let board = self.bridge.read(cx).board();
        let Some(run) = board.job(&job) else { return };
        match run.status {
            JobStatus::Succeeded => self.queue_next_until(cx),
            JobStatus::Failed | JobStatus::Cancelled => {
                let n = self.until.take().map_or(0, |u| u.runs);
                self.tell(
                    format!("Run Until Cancelled stopped: run {n} did not finish."),
                    cx,
                );
            }
            _ => {}
        }
    }

    /// Sends one Run request of `count` runs and files its jobs (named, tagged with their batch).
    fn submit(
        &mut self,
        ticket: RunTicket,
        count: u32,
        tag: Option<BatchTag>,
        targets: RunTargets,
        cx: &mut Context<Self>,
    ) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        self.blocked = None;
        self.pending_runs += 1;
        let epoch = self.run_epoch;
        let title = ticket.title;
        let req = RunRequest {
            source: ticket.source,
            inputs: Default::default(),
            set: Vec::new(),
            targets,
            count,
            priority: 0,
            approvals: Vec::new(),
            cache: Default::default(),
            origin: Origin::Ui,
        };
        // Stop drops a request still waiting (for the Python setup): the engine queues nothing and takes its
        // question back. A request that has queued its jobs is past waiting, and Stop cancels those as they arrive.
        let mut stop = self.stop_requests.subscribe();
        rt::call(
            cx,
            async move {
                tokio::select! {
                    result = engine.run(req) => Some(result),
                    _ = stop.changed() => None,
                }
            },
            move |this, result, cx| {
                this.pending_runs = this.pending_runs.saturating_sub(1);
                match result {
                    Some(Ok(jobs)) => this.accepted(jobs, &title, tag, epoch, cx),
                    Some(Err(e)) if epoch == this.run_epoch => this.refused(e, count, tag, cx),
                    // Stopped by the user: nothing went wrong.
                    _ => {
                        this.panels
                            .graph()
                            .update(cx, |canvas, _| canvas.run_refused(count));
                        cx.notify();
                    }
                }
            },
        );
    }

    fn accepted(
        &mut self,
        jobs: Vec<JobId>,
        title: &str,
        tag: Option<BatchTag>,
        epoch: u64,
        cx: &mut Context<Self>,
    ) {
        self.panels
            .graph()
            .update(cx, |canvas, _| canvas.run_accepted(&jobs));
        self.bridge.update(cx, |b, cx| {
            b.name_jobs(&jobs, title, cx);
            if let Some(tag) = tag {
                b.tag_jobs(&jobs, tag, cx);
            }
        });
        // Stop was pressed while this request was on its way: its jobs are cancelled as they arrive.
        if epoch != self.run_epoch {
            self.cancel_jobs(jobs, cx);
            cx.notify();
            return;
        }
        if let Some(u) = self.until.as_mut()
            && tag.is_some_and(|t| t.total.is_none() && t.id == u.batch)
        {
            u.job = jobs.first().cloned();
        }
        // Queue Another Run adds to the jobs Cancel Run stops; finished ones are dropped.
        let board = self.bridge.read(cx).board();
        self.jobs.retain(|j| board.job(j).is_none_or(|r| r.live()));
        self.jobs.extend(jobs);
        cx.notify();
    }

    /// Stop (the Run widget while its runs go, Run > Cancel Run, Ctrl+., Esc on the canvas, Cancel in the
    /// Queue): the jobs Run started that are queued or running (a whole batch), Run Until Cancelled, Runs
    /// still on their way, and whatever job is running now, whoever started it (an agent, the command line).
    pub(crate) fn cancel_run(&mut self, cx: &mut Context<Self>) {
        self.until = None;
        self.run_epoch += 1;
        self.stop_requests.send_replace(());
        if let Some(engine) = self.bridge.read(cx).engine() {
            engine.stop_waiting_runs();
        }
        let board = self.bridge.read(cx).board();
        let mut stop: Vec<JobId> = std::mem::take(&mut self.jobs)
            .into_iter()
            .filter(|j| board.job(j).is_none_or(|r| r.live()))
            .collect();
        for j in board
            .jobs()
            .filter(|j| matches!(j.status, JobStatus::Running | JobStatus::Compiling))
        {
            if !stop.contains(&j.id) {
                stop.push(j.id.clone());
            }
        }
        self.cancel_jobs(stop, cx);
        cx.notify();
    }

    /// Whether Stop would stop anything now.
    pub(crate) fn stoppable(&self, cx: &App) -> bool {
        self.live_jobs(cx) > 0
            || self.until.is_some()
            || (self.bridge.read(cx).engine()).is_some_and(|e| e.has_waiting_runs())
            || self
                .bridge
                .read(cx)
                .board()
                .jobs()
                .any(|j| matches!(j.status, JobStatus::Running | JobStatus::Compiling))
    }

    fn cancel_jobs(&mut self, jobs: Vec<JobId>, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        for job in jobs {
            let engine = engine.clone();
            rt::call(
                cx,
                async move { engine.cancel(job).await },
                |this, result, cx| {
                    if let Err(e) = result {
                        this.tell(format!("Could not cancel: {e}"), cx);
                    }
                },
            );
        }
    }

    fn refused(&mut self, e: CoreError, count: u32, tag: Option<BatchTag>, cx: &mut Context<Self>) {
        self.panels
            .graph()
            .update(cx, |canvas, _| canvas.run_refused(count));
        if tag.is_some_and(|t| t.total.is_none()) {
            self.until = None;
        }
        let block = match &e {
            CoreError::Invalid { diagnostics } => self
                .panels
                .graph()
                .update(cx, |canvas, cx| canvas.run_blocked(diagnostics, cx)),
            _ => None,
        };
        match block {
            // A needed node lacks an input (or has another error): one status line, the details in the Log.
            Some(block) => {
                self.bridge.update(cx, |b, cx| {
                    b.note(
                        Severity::Error,
                        "run",
                        format!("Not run: {}", block.text),
                        cx,
                    );
                    for line in &block.details {
                        b.note(Severity::Info, "run", line.clone(), cx);
                    }
                });
                self.blocked = Some(block);
                cx.notify();
            }
            None => self.tell(format!("Not run: {e}"), cx),
        }
    }
}
