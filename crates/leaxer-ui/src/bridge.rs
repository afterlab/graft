//! `EngineBridge`: the one place engine events enter the UI. A foreground task drains the engine's
//! async-channel and applies each event to this entity on the UI thread; views observe the entity
//! (for counters and the log) or subscribe to [`BridgeEvent`] for the raw events.
//!
//! The bridge never calls the engine on the render path. Commands go out through the engine handle,
//! which later packages call from event handlers.

use async_channel::Receiver;
use gpui_kit::*;
use leaxer_core::{EngineEvent, LocalEngine};
use leaxer_engine::RunEvent;
use std::{collections::VecDeque, sync::Arc};

/// Log lines kept for the log console.
const LOG_CAPACITY: usize = 2000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub struct LogLine {
    pub severity: Severity,
    pub source: String,
    pub message: String,
}

/// Re-emitted so any view can react without owning a second channel.
#[derive(Clone, Debug)]
pub struct BridgeEvent(pub Arc<EngineEvent>);

pub struct EngineBridge {
    engine: Option<Arc<LocalEngine>>,
    log: VecDeque<LogLine>,
    events_seen: u64,
    jobs_active: u32,
    jobs_finished: u32,
    connected: bool,
    _task: Task<()>,
}

impl EventEmitter<BridgeEvent> for EngineBridge {}

impl EngineBridge {
    /// Attach to `events` (an engine's `subscribe()` stream, or a dev feed). `engine` is only held
    /// so commands have somewhere to go; the bridge itself only reads the stream.
    pub fn new(engine: Option<Arc<LocalEngine>>, events: Option<Receiver<EngineEvent>>, cx: &mut Context<Self>) -> Self {
        let connected = events.is_some();
        let task = match events {
            Some(rx) => cx.spawn(async move |this, cx| {
                while let Ok(event) = rx.recv().await {
                    if this.update(cx, |bridge, cx| bridge.ingest(event, cx)).is_err() {
                        break;
                    }
                }
                this.update(cx, |bridge, cx| {
                    bridge.connected = false;
                    bridge.push_log(Severity::Warn, "engine", "event stream closed");
                    cx.notify();
                })
                .ok();
            }),
            None => Task::ready(()),
        };
        let mut bridge = Self {
            engine,
            log: VecDeque::new(),
            events_seen: 0,
            jobs_active: 0,
            jobs_finished: 0,
            connected,
            _task: task,
        };
        let status = if connected { "attached to the engine event stream" } else { "no engine attached" };
        bridge.push_log(Severity::Info, "ui", status);
        bridge
    }

    pub fn engine(&self) -> Option<&Arc<LocalEngine>> {
        self.engine.as_ref()
    }

    pub fn is_connected(&self) -> bool {
        self.connected
    }

    pub fn events_seen(&self) -> u64 {
        self.events_seen
    }

    pub fn jobs_active(&self) -> u32 {
        self.jobs_active
    }

    pub fn jobs_finished(&self) -> u32 {
        self.jobs_finished
    }

    pub fn log(&self) -> impl DoubleEndedIterator<Item = &LogLine> {
        self.log.iter()
    }

    fn push_log(&mut self, severity: Severity, source: impl Into<String>, message: impl Into<String>) {
        if self.log.len() == LOG_CAPACITY {
            self.log.pop_front();
        }
        self.log.push_back(LogLine { severity, source: source.into(), message: message.into() });
    }

    fn ingest(&mut self, event: EngineEvent, cx: &mut Context<Self>) {
        self.events_seen += 1;
        match &event {
            EngineEvent::Run { run } => self.ingest_run(run),
            EngineEvent::DocChanged { label, origin, .. } => {
                let what = label.as_deref().unwrap_or("edit");
                self.push_log(Severity::Info, "doc", format!("{what} ({origin:?})"));
            }
            EngineEvent::DocOpened { .. } => self.push_log(Severity::Info, "doc", "document opened"),
            EngineEvent::DocClosed { .. } => self.push_log(Severity::Info, "doc", "document closed"),
            EngineEvent::ModelsChanged => self.push_log(Severity::Info, "models", "model list changed"),
            EngineEvent::RecipesChanged => self.push_log(Severity::Info, "recipes", "recipes changed"),
            EngineEvent::ApprovalRequested { req } => {
                self.push_log(Severity::Warn, "approval", format!("requested: {}", req.summary));
            }
            EngineEvent::ApprovalResolved { id, .. } => {
                self.push_log(Severity::Info, "approval", format!("resolved {id}"));
            }
            EngineEvent::SelectionChanged { .. } => {}
        }
        cx.emit(BridgeEvent(Arc::new(event)));
        cx.notify();
    }

    fn ingest_run(&mut self, run: &RunEvent) {
        match run {
            RunEvent::JobStarted { .. } => self.jobs_active += 1,
            RunEvent::JobFinished { error, .. } => {
                self.jobs_active = self.jobs_active.saturating_sub(1);
                self.jobs_finished += 1;
                if let Some(e) = error {
                    self.push_log(Severity::Error, "run", format!("job failed: {}", e.message));
                }
            }
            RunEvent::Log { level, source, message } => {
                let severity = match level.as_str() {
                    "error" => Severity::Error,
                    "warn" | "warning" => Severity::Warn,
                    _ => Severity::Info,
                };
                self.push_log(severity, source.clone(), message.clone());
            }
            RunEvent::WorkerState { env, state } => {
                self.push_log(Severity::Info, "worker", format!("{env}: {state}"));
            }
            RunEvent::JobQueued { .. }
            | RunEvent::NodeState { .. }
            | RunEvent::NodeProgress { .. }
            | RunEvent::NodePreview { .. } => {}
        }
    }
}
