//! Run and batches. Run (the Run widget, Run > Run, Ctrl+Enter) queues the workflow on screen as many
//! times as its Run count says (1 to 9999, kept in its document) in one request; the engine gives every
//! run its own random seeds and advances increment seeds by one per run. Run Until Cancelled queues one
//! run, then the next each time the last one finishes, until it is cancelled or a run fails. The jobs of
//! one Run (or one Run Until Cancelled) are a batch: the Queue groups them, the status bar says "run i
//! of N". Cancelling is three things, each named for what it stops: one run, a batch, or all runs (Stop, Ctrl+.).
//! What was cancelled before it had started can be brought back while Graft is open. Run to Here (a node's context menu, Run > Run to Selected,
//! Ctrl+Shift+Enter) runs once, only the selected nodes and what they read: the engine's run cache
//! gives back every result an earlier run already made.

use gpui_kit::*;
use graft_core::{CoreError, EngineApi, RunRequest, RunTargets};
use graft_engine::{JobId, JobStatus};
use graft_graph::Origin;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bridge::Severity;
use crate::canvas::RunTicket;
use crate::rt;
use crate::runs::{BatchTag, Progress};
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

    pub(crate) fn uid(&self) -> u64 {
        self.uid
    }

    pub(crate) fn batch(&self) -> u64 {
        self.batch
    }

    #[cfg(test)]
    pub(crate) fn runs(&self) -> u32 {
        self.runs
    }
}

/// A request on its way to the engine: the name and the number of its runs, and Run Until Cancelled's batch.
struct Asked {
    title: String,
    count: u32,
    tag: Option<BatchTag>,
    /// The canvas waits for its jobs, to show them on their workflow.
    claimed: bool,
    /// It runs failed runs of the history again.
    again: bool,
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
        self.came_back(cx);
        let count = self.run_count(cx);
        let ticket = self.panels.graph().update(cx, |c, _| c.begin_run(count));
        // The engine makes one batch of a request of several runs, and says so with each job.
        self.submit(ticket, count, None, RunTargets::AllOutputs, cx);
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
        self.came_back(cx);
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
        self.came_back(cx);
        let uid = self.panels.graph().read(cx).active_uid();
        self.until = Some(Until {
            uid,
            batch: NEXT_BATCH.fetch_add(1, Ordering::Relaxed),
            runs: 0,
            job: None,
        });
        self.queue_next_until(cx);
    }

    /// Somebody at the window starts runs: what the queue came to before was seen, and the next count is of the new
    /// ones, as in the Run widget. (Runs that are brought back go on in their count.)
    fn came_back(&mut self, cx: &mut Context<Self>) {
        self.panels.queue().update(cx, |q, cx| q.summary_seen(cx));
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
        let asked = Asked {
            title: ticket.title,
            count,
            tag,
            claimed: true,
            again: false,
        };
        self.send(asked, async move { engine.run(req).await }, cx);
    }

    /// Waits for the engine to queue the runs of a request.
    fn send(
        &mut self,
        asked: Asked,
        request: impl Future<Output = Result<Vec<JobId>, CoreError>> + Send + 'static,
        cx: &mut Context<Self>,
    ) {
        self.blocked = None;
        self.pending_runs += 1;
        let epoch = self.run_epoch;
        // Stop drops a request still waiting (for the Python setup): the engine queues nothing and takes its
        // question back. A request that has queued its jobs is past waiting, and Stop cancels those as they arrive.
        let mut stop = self.stop_requests.subscribe();
        rt::call(
            cx,
            async move {
                tokio::select! {
                    result = request => Some(result),
                    _ = stop.changed() => None,
                }
            },
            move |this, result, cx| {
                this.pending_runs = this.pending_runs.saturating_sub(1);
                match result {
                    Some(Ok(jobs)) => this.accepted(jobs, &asked, epoch, cx),
                    Some(Err(e)) if epoch == this.run_epoch => this.refused(e, &asked, cx),
                    // Stopped by the user: nothing went wrong.
                    _ => {
                        this.unclaim(&asked, cx);
                        cx.notify();
                    }
                }
            },
        );
    }

    /// The engine queued nothing: the canvas waits for no jobs of this request.
    fn unclaim(&mut self, asked: &Asked, cx: &mut Context<Self>) {
        if asked.claimed {
            let graph = self.panels.graph().clone();
            graph.update(cx, |canvas, _| canvas.run_refused(asked.count));
        }
    }

    fn accepted(&mut self, jobs: Vec<JobId>, asked: &Asked, epoch: u64, cx: &mut Context<Self>) {
        let tag = asked.tag;
        if asked.claimed {
            self.panels
                .graph()
                .update(cx, |canvas, _| canvas.run_accepted(&jobs));
        }
        self.bridge.update(cx, |b, cx| {
            b.name_jobs(&jobs, &asked.title, cx);
            if let Some(tag) = tag {
                b.tag_jobs(&jobs, tag, cx);
            }
        });
        if tag.is_some() {
            let queue = self.panels.queue().clone();
            queue.update(cx, |q, cx| q.batches_changed(cx));
        }
        // Stop was pressed while this request was on its way: its jobs are cancelled as they arrive.
        if epoch != self.run_epoch {
            self.stop(jobs, cx);
            return;
        }
        if let Some(u) = self.until.as_mut()
            && tag.is_some_and(|t| t.total.is_none() && t.id == u.batch)
        {
            u.job = jobs.first().cloned();
        }
        // Queue Another Run adds to the jobs that count as this app's; finished ones are dropped.
        let board = self.bridge.read(cx).board();
        let live = |j: &JobId| !board.has_ended(j);
        self.jobs.retain(live);
        self.jobs.extend(jobs.into_iter().filter(live));
        cx.notify();
    }

    /// Run > Cancel All Runs, and Stop with nothing of the workflow on screen to stop: every job that waits or goes,
    /// whoever queued it (an agent, the command line), Run Until Cancelled, and Runs still on their way.
    pub(crate) fn cancel_run(&mut self, cx: &mut Context<Self>) {
        self.until = None;
        self.run_epoch += 1;
        self.stop_requests.send_replace(());
        if let Some(engine) = self.bridge.read(cx).engine() {
            engine.stop_waiting_runs();
        }
        self.stop(self.live_order(cx), cx);
    }

    /// Cancels these runs and no others; the next one starts. Of Run Until Cancelled it is the last run.
    pub(crate) fn cancel_jobs(&mut self, jobs: &[JobId], cx: &mut Context<Self>) {
        let jobs: HashSet<&JobId> = jobs.iter().collect();
        let stop = (self.live_order(cx).into_iter()).filter(|j| jobs.contains(j));
        self.stop(stop.collect(), cx);
    }

    /// Cancels the runs of one batch that wait or go.
    pub(crate) fn cancel_batch(&mut self, batch: u64, cx: &mut Context<Self>) {
        if self.until.as_ref().is_some_and(|u| u.batch == batch) {
            self.until = None;
        }
        let board = self.bridge.read(cx).board();
        let of = |id: &JobId| board.job(id).and_then(|j| j.batch).map(|b| b.id) == Some(batch);
        let stop = self.live_order(cx).into_iter().filter(of).collect();
        self.stop(stop, cx);
    }

    /// The run that goes now (the lowest of a batch), and its batch.
    pub(crate) fn this_run(&self, cx: &App) -> Option<(JobId, Option<BatchTag>)> {
        let board = self.bridge.read(cx).board();
        let job = (board.live_jobs())
            .find(|j| j.status == JobStatus::Running)
            .or_else(|| board.live_jobs().next())?;
        Some((job.id.clone(), job.batch))
    }

    /// Where the batch that goes now stands, with its number for [`Self::cancel_batch`].
    pub(crate) fn this_batch(&self, cx: &App) -> Option<(u64, Progress)> {
        let id = self.this_run(cx)?.1?.id;
        Some((id, self.bridge.read(cx).board().progress(id)?))
    }

    /// The jobs that go, then those that wait in the order they will be taken.
    fn live_order(&self, cx: &App) -> Vec<JobId> {
        let bridge = self.bridge.read(cx);
        let queued = crate::queue::waiting(bridge.engine());
        let waits: HashSet<&JobId> = queued.iter().collect();
        let live = bridge.board().live_jobs().map(|j| &j.id);
        // Jobs the engine has not reported on yet are only in the list of this app.
        let new = (self.jobs.iter())
            .filter(|j| bridge.board().job(j).is_none() && !bridge.board().has_ended(j));
        let going = live.chain(new).filter(|j| !waits.contains(j)).cloned();
        going.chain(queued.iter().cloned()).collect()
    }

    /// Whether Stop would stop anything now.
    pub(crate) fn stoppable(&self, cx: &App) -> bool {
        self.live_jobs(cx) > 0
            || self.until.is_some()
            || (self.bridge.read(cx).engine()).is_some_and(|e| e.has_waiting_runs())
            || self.bridge.read(cx).board().live() > 0
    }

    /// Escape on the canvas with nothing else to leave. It never stops a run: it is pressed by habit, and a night's
    /// batch must not end by it. While runs go it says once what does stop them.
    pub(crate) fn escape_run(&mut self, cx: &mut Context<Self>) {
        if self.stoppable(cx) && !std::mem::replace(&mut self.escape_told, true) {
            let how = crate::frame::hint("Stop", &crate::actions::CancelRun);
            self.tell(format!("The runs go on. To stop them: {how}"), cx);
        }
    }

    /// Bring Back: what the last press cancelled is queued again.
    pub(crate) fn bring_back(&mut self, cx: &mut Context<Self>) {
        let asked = self.bridge.read(cx).cancelled();
        let back = self.bridge.update(cx, |b, cx| b.bring_back(cx));
        if back.len() < asked {
            let text = match back.len() {
                0 => "These runs cannot come back.".to_owned(),
                n => format!("{n} of {asked} runs came back."),
            };
            self.tell(text, cx);
        }
        let graph = self.panels.graph().clone();
        let tabs = back.iter().filter_map(|b| Some((b.new.clone(), b.tab?)));
        let tabs: Vec<(JobId, u64)> = tabs.collect();
        graph.update(cx, |c, _| c.own_jobs(tabs));
        if let Some(widget) = self.run_widget.clone() {
            let ids = back.iter().map(|b| (b.old.clone(), b.new.clone()));
            let ids: Vec<(JobId, JobId)> = ids.collect();
            widget.update(cx, |w, cx| w.came_back(ids, cx));
        }
        let (old, new): (Vec<JobId>, Vec<JobId>) = back.into_iter().map(|b| (b.old, b.new)).unzip();
        let queue = self.panels.queue().clone();
        queue.update(cx, |q, cx| q.came_back(&old, cx));
        let board = self.bridge.read(cx).board();
        self.jobs
            .extend(new.into_iter().filter(|j| !board.has_ended(j)));
        cx.notify();
    }

    /// Runs failed runs of the history again, with their inputs and seeds; several are a new batch.
    pub(crate) fn run_again(&mut self, jobs: &[JobId], cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("No engine is attached.", cx);
            return;
        };
        let (title, runs) = self.panels.queue().read(cx).kept(jobs);
        if runs.is_empty() {
            self.tell("These runs kept no workflow to run again.", cx);
            return;
        }
        let count = runs.len() as u32;
        let graph = self.panels.graph().clone();
        self.came_back(cx);
        let claimed = graph.update(cx, |c, _| c.claim_again(&jobs[0], count));
        let asked = Asked {
            title,
            count,
            tag: None,
            claimed,
            again: true,
        };
        self.send(asked, async move { engine.run_again(runs).await }, cx);
    }

    /// Cancels these jobs together. All of them can come back, but for a single run that had started.
    fn stop(&mut self, jobs: Vec<JobId>, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let board = self.bridge.read(cx).board();
        let waits = |id: &JobId| board.job(id).is_none_or(|j| j.status != JobStatus::Running);
        if jobs.len() > 1 || jobs.iter().any(waits) {
            let graph = self.panels.graph().read(cx);
            let runs = jobs.iter().map(|id| (id.clone(), graph.tab_of_job(id)));
            let runs = runs.collect();
            self.bridge
                .update(cx, |b, cx| b.remember_cancelled(runs, cx));
        }
        if !jobs.is_empty() {
            rt::call(
                cx,
                async move {
                    engine.cancel_runs(&jobs);
                    jobs
                },
                |this, jobs, cx| this.bridge.update(cx, |b, cx| b.stopping(&jobs, cx)),
            );
        }
        cx.notify();
    }

    /// The queue is empty and nothing more is on its way: say what it came to, once. Run Until Cancelled is one
    /// queue from its first run to its last.
    pub(crate) fn follow_queue(&mut self, cx: &mut Context<Self>) {
        if self.until.is_some() || self.pending_runs > 0 {
            return;
        }
        if self.escape_told && !self.stoppable(cx) {
            self.escape_told = false;
        }
        if let Some(done) = self.bridge.update(cx, |b, _| b.take_drained()) {
            crate::notify::alert(&done, cx);
            let queue = self.panels.queue().clone();
            queue.update(cx, |q, cx| q.summarize(&done, cx));
        }
    }

    fn refused(&mut self, e: CoreError, asked: &Asked, cx: &mut Context<Self>) {
        self.unclaim(asked, cx);
        if asked.tag.is_some_and(|t| t.total.is_none()) {
            self.until = None;
        }
        let block = match &e {
            // Runs made again have the workflow they had then, not the one on screen.
            CoreError::Invalid { diagnostics } if asked.claimed && !asked.again => self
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
