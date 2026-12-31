//! A step of the assistant: one call of a function in the core pack's worker, outside any graph. It takes the same slot
//! as the jobs with worker nodes, behind all of them (`turns`). When a run wants the slot the step is stopped at its next
//! word, waits, and goes on from there. Before the first GPU task of a run the assistant's model leaves the card.
//! Contract: `docs/contracts/core-api.md` §8a, `docs/contracts/worker-protocol.md` §5a.

use crate::{
    exec::Cancel,
    runtime::Inner,
    sched::{Scheduler, TaskInfo},
    turns::StepSlot,
};
use graft_protocol::{Call, CancelReason, ErrorInfo, ErrorKind, ModelCmd, TaskStats, Tier};
use graft_types::fs_util::memory_label;
use graft_workers::{TaskEvent, TaskOutcome, WorkerError, WorkerHandle};
use serde_json::Value;
use std::{collections::BTreeMap, sync::Arc, time::Duration};
use tokio::sync::mpsc;

/// The pack whose functions a step may call.
const PLUGIN: &str = "graft.core";
/// A step that was told to stop and does not answer: the first one may still be importing its libraries, which nothing
/// can interrupt, and killing the worker would throw away the results it holds.
const STOP_GRACE: Duration = Duration::from_secs(20);
/// RAM that stays available beside the assistant's model while a run goes: a quarter of the machine's, at least this.
const LEAST_RAM_BESIDE: u64 = 8_000_000_000;

/// What to run.
#[derive(Clone, Debug, Default)]
pub struct StepRequest {
    /// `module:function` of the core pack. It is called with the context a node gets and `params` as keyword arguments.
    pub entry: String,
    pub params: BTreeMap<String, Value>,
    /// The text this step has written already, by port: set to go on after a Stop. After a pause the engine adds to it
    /// what came since. The function gets it as the argument `so_far`, only when there is any.
    pub so_far: BTreeMap<String, String>,
    /// What the step needs on the card, if known: models of earlier runs in other workers leave until that much is free.
    /// (Those in its own worker make room by themselves.)
    pub vram_bytes: u64,
}

/// What a step reports, in order. The last one is `Done`, `Stopped` or `Failed`.
#[derive(Clone, Debug)]
pub enum StepEvent {
    /// A run has the worker; the step starts, or goes on, after it.
    Waiting,
    /// It has the worker: the worker may still be starting and the model loading.
    Working,
    /// `ctx.progress`: the model loads, a long text is read.
    Progress {
        step: u32,
        total: u32,
        activity: String,
        message: Option<String>,
    },
    /// `ctx.stream`: adds to the text of this port.
    Text {
        port: String,
        text: String,
    },
    /// What the function returned.
    Done {
        result: Value,
        stats: TaskStats,
    },
    /// Stopped by `stop`. All text it wrote was sent before.
    Stopped,
    Failed {
        error: ErrorInfo,
    },
}

impl StepEvent {
    pub fn is_last(&self) -> bool {
        matches!(
            self,
            Self::Done { .. } | Self::Stopped | Self::Failed { .. }
        )
    }
}

/// A step that runs. Dropping it stops the step.
pub struct StepRun {
    events: mpsc::UnboundedReceiver<StepEvent>,
    stop: StepStop,
}

impl StepRun {
    /// A run whose events come from `StepWriter`: the engine's own, or the script of a test.
    pub fn scripted() -> (StepWriter, Self) {
        let (tx, events) = mpsc::unbounded_channel();
        let stop = Arc::new(Cancel::new());
        let writer = StepWriter {
            tx,
            stop: stop.clone(),
        };
        let stop = StepStop(stop);
        (writer, Self { events, stop })
    }

    /// The next event; `None` after the last one.
    pub async fn next(&mut self) -> Option<StepEvent> {
        self.events.recv().await
    }

    /// Stops the step at its next word, or takes it out of the line. `Stopped` follows, unless it ended just before.
    pub fn stop(&self) {
        self.stop.stop();
    }

    /// To stop it from elsewhere.
    pub fn stopper(&self) -> StepStop {
        self.stop.clone()
    }
}

impl Drop for StepRun {
    fn drop(&mut self) {
        self.stop();
    }
}

#[derive(Clone)]
pub struct StepStop(Arc<Cancel>);

impl StepStop {
    pub fn stop(&self) {
        self.0.cancel(CancelReason::User);
    }
}

/// The other end of a `StepRun`.
pub struct StepWriter {
    tx: mpsc::UnboundedSender<StepEvent>,
    stop: Arc<Cancel>,
}

impl StepWriter {
    pub fn send(&self, event: StepEvent) {
        let _ = self.tx.send(event);
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.is_set()
    }

    /// Resolves when the step is to stop.
    pub async fn stopped(&self) {
        self.stop.wait().await;
    }
}

/// The worker the last step ran in, and whether its model may still be on the card.
#[derive(Default)]
pub(crate) struct Assistant {
    worker: Option<WorkerHandle>,
    on_card: bool,
}

fn failed(kind: ErrorKind, message: impl Into<String>) -> StepEvent {
    StepEvent::Failed {
        error: ErrorInfo {
            kind,
            message: message.into(),
            detail: None,
            hint: None,
        },
    }
}

fn worker_failed(e: &WorkerError) -> StepEvent {
    let kind = match e {
        WorkerError::Env(_) | WorkerError::Init(_) => ErrorKind::Dependency,
        WorkerError::Protocol(_) | WorkerError::Unsupported(_) => ErrorKind::Protocol,
        _ => ErrorKind::WorkerCrashed,
    };
    failed(kind, e.to_string())
}

/// Runs a step to its end, however often it has to wait in between.
pub(crate) async fn drive(inner: Arc<Inner>, mut req: StepRequest, out: StepWriter) {
    let last = loop {
        let Some(slot) = turn(&inner, &out).await else {
            break StepEvent::Stopped;
        };
        out.send(StepEvent::Working);
        // The slot goes before the last event is sent: a run the assistant asks for next finds it free.
        if let Some(last) = attempt(&inner, &mut req, &out, &slot).await {
            break last;
        }
    };
    out.send(last);
}

/// Waits for the slot; `None` when the step was stopped meanwhile.
async fn turn(inner: &Inner, out: &StepWriter) -> Option<StepSlot> {
    let id = inner.next_task();
    let mut turn = inner.turns.join_step(id);
    let slot = match turn.try_recv() {
        Ok(slot) => Some(slot),
        Err(_) => {
            out.send(StepEvent::Waiting);
            tokio::select! {
                slot = turn => slot.ok(),
                () = out.stopped() => {
                    inner.turns.leave_step(id);
                    None
                }
            }
        }
    };
    slot.filter(|_| !out.is_stopped())
}

/// Resolves when the step has to leave the worker: it was stopped, or a run wants the slot.
async fn interrupted(share: Duration, out: &StepWriter, slot: &StepSlot) {
    let wanted = async {
        if slot.shares {
            tokio::time::sleep(share).await;
            slot.share_over();
        }
        slot.pause.wait().await;
    };
    tokio::select! {
        () = out.stopped() => {}
        () = wanted => {}
    }
}

/// The step, until it ends or is interrupted. Its last event, or `None` when a run wants the slot.
async fn attempt(
    inner: &Arc<Inner>,
    req: &mut StepRequest,
    out: &StepWriter,
    slot: &StepSlot,
) -> Option<StepEvent> {
    let Some(env) = inner.pool.envs.env_of(PLUGIN) else {
        return Some(failed(
            ErrorKind::Dependency,
            "Graft's core nodes are not loaded",
        ));
    };
    let interrupt = interrupted(inner.config.step_share, out, slot);
    tokio::pin!(interrupt);
    let left = || out.is_stopped().then_some(StepEvent::Stopped);
    // In a task of its own: a start is never dropped half-way, the run that comes instead needs the worker too.
    let start = tokio::spawn({
        let (inner, env) = (inner.clone(), env.clone());
        async move { inner.handle(&env).await }
    });
    let handle = tokio::select! {
        started = start => match started {
            Ok(Ok(handle)) => handle,
            Ok(Err(e)) => return Some(worker_failed(&e)),
            Err(e) => return Some(failed(ErrorKind::Internal, format!("the worker start panicked: {e}"))),
        },
        () = &mut interrupt => return left(),
    };
    tokio::select! {
        () = inner.room_for_step(&handle, req.vram_bytes) => {}
        () = &mut interrupt => return left(),
    }
    let task = inner.next_task();
    let mut params = req.params.clone();
    if !req.so_far.is_empty() {
        params.insert("so_far".into(), serde_json::json!(req.so_far));
    }
    let call = Call {
        task,
        plugin: PLUGIN.into(),
        entry: req.entry.clone(),
        params,
        model_roots: inner.model_roots(),
    };
    let (tx, mut events) = mpsc::unbounded_channel();
    let run = handle.call(call, tx);
    tokio::pin!(run);
    let mut leaving = false;
    let outcome = loop {
        tokio::select! {
            // `run` first: its first poll makes the task known to the connection, so that a cancel finds it.
            biased;
            outcome = &mut run => break outcome,
            Some(event) = events.recv() => pass_on(inner, req, out, event),
            () = &mut interrupt, if !leaving => {
                leaving = true;
                handle.cancel_within(task, CancelReason::User, STOP_GRACE);
            }
        }
    };
    while let Some(event) = events.recv().await {
        pass_on(inner, req, out, event);
    }
    match outcome {
        Ok(TaskOutcome::Returned { result, stats }) => Some(StepEvent::Done { result, stats }),
        Ok(TaskOutcome::Failed(error)) => Some(StepEvent::Failed { error }),
        Ok(TaskOutcome::Cancelled) if leaving => left(),
        // The worker is being shut down.
        Ok(TaskOutcome::Cancelled) => Some(StepEvent::Stopped),
        Ok(TaskOutcome::Done { .. }) => Some(failed(
            ErrorKind::Protocol,
            "the worker answered a call as if it were a node",
        )),
        Err(e) => Some(worker_failed(&e)),
    }
}

fn pass_on(inner: &Inner, req: &mut StepRequest, out: &StepWriter, event: TaskEvent) {
    match event {
        TaskEvent::TextChunk(c) => {
            let port = c.port.to_string();
            req.so_far
                .entry(port.clone())
                .or_default()
                .push_str(&c.text);
            out.send(StepEvent::Text { port, text: c.text });
        }
        TaskEvent::Progress(p) => out.send(StepEvent::Progress {
            step: p.step,
            total: p.total,
            activity: p.activity,
            message: p.message,
        }),
        TaskEvent::Log(l) => inner.log(&l.level, "assistant", l.message),
        TaskEvent::Started
        | TaskEvent::Preview(_)
        | TaskEvent::AudioChunk(_)
        | TaskEvent::ImageChunk(_) => {}
    }
}

impl Inner {
    /// Before a step: what runs left on the card in other workers leaves until `need` bytes are free. Nothing to do
    /// while the assistant's model is still there from the step before.
    async fn room_for_step(&self, handle: &WorkerHandle, need: u64) {
        let mut assistant = self.assistant.lock().await;
        let stayed = assistant.on_card
            && assistant
                .worker
                .as_ref()
                .is_some_and(|w| w.worker_id() == handle.worker_id());
        assistant.worker = Some(handle.clone());
        assistant.on_card = true;
        let others: Vec<WorkerHandle> = self
            .live_workers()
            .into_iter()
            .filter(|w| {
                w.env != handle.env && w.model_state().is_some_and(|s| !s.entries.is_empty())
            })
            .collect();
        if stayed || need == 0 || others.is_empty() {
            return;
        }
        // Its own worker first: those models would have to go anyway.
        for worker in std::iter::once(handle).chain(&others) {
            if let Err(e) = worker
                .model_cmd(ModelCmd::TrimVram { target_free: need })
                .await
            {
                self.log(
                    "warning",
                    "assistant",
                    format!("no room made in {}: {e}", worker.env),
                );
            }
        }
    }

    /// Before a task of a run: the assistant's model leaves the card when the task uses it, whichever worker it runs in.
    /// The model stays in RAM while enough is left beside it; in a run of another worker, which cannot drop it when it
    /// gets short itself, that is looked at before each task and counts what the task is about to load.
    pub(crate) async fn make_way(&self, sched: &Scheduler, info: &TaskInfo) {
        // Held until it is done: tasks that start together all wait for it.
        let mut assistant = self.assistant.lock().await;
        let Some(worker) = assistant.worker.clone() else {
            return;
        };
        if worker.is_dead() {
            *assistant = Assistant::default();
            return;
        }
        let (used, total) = graft_workers::host::ram().unwrap_or_default();
        let mut keep = (total / 4).max(LEAST_RAM_BESIDE);
        let elsewhere = worker.env != *sched.env();
        if elsewhere {
            keep += sched.missing(info);
        }
        let short = || {
            total.saturating_sub(used) < keep
                && worker.model_state().is_some_and(|s| {
                    let in_ram = |t| matches!(t, Tier::Cpu | Tier::Gpu);
                    s.entries.iter().any(|e| e.assistant && in_ram(e.tier))
                })
        };
        if !(info.gpu && assistant.on_card || elsewhere && !assistant.on_card && short()) {
            return;
        }
        match worker
            .model_cmd(ModelCmd::YieldCard { keep_ram: keep })
            .await
        {
            Ok(()) => {
                assistant.on_card = false;
                let kept = memory_label(keep);
                let message = format!(
                    "its model made way for {} ({kept} of RAM kept free)",
                    info.path
                );
                self.log("debug", "assistant", message);
            }
            Err(e) => self.log(
                "warning",
                "assistant",
                format!("its model did not leave: {e}"),
            ),
        }
    }
}

#[cfg(test)]
#[path = "step_tests.rs"]
mod tests;
