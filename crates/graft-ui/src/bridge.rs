//! `EngineBridge`: the one place engine events enter the UI. A foreground task takes them in batches
//! (`feed`), one per frame at most, and applies them to this entity on the UI thread; views observe the entity
//! (for counters and the log) or subscribe to [`BridgeEvent`] for the raw events.
//!
//! The bridge never calls the engine on the render path. Commands go out through the engine handle,
//! which later packages call from event handlers.

use async_channel::Receiver;
use gpui_kit::*;
use graft_core::{EngineEvent, LocalEngine};
use graft_engine::{MemoryState, RunEvent};
use std::{
    collections::VecDeque,
    fs::File,
    io::Write,
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use crate::runs::RunBoard;

/// Log lines kept for the log console.
const LOG_CAPACITY: usize = 2000;
/// Source tags whose readable name is remembered; more than the log can show.
const MAX_SOURCE_NAMES: usize = 2 * LOG_CAPACITY;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Debug,
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub struct LogLine {
    /// When the bridge received it.
    pub at: std::time::SystemTime,
    pub severity: Severity,
    pub source: String,
    pub message: String,
}

/// The app's log file (set once by the binary): every log line is also appended there.
static LOG_FILE: OnceLock<(Arc<File>, PathBuf)> = OnceLock::new();

/// Mirror the log console into `file` (at `path`, shown as the first line of the console).
pub fn set_log_file(file: Arc<File>, path: PathBuf) {
    let _ = LOG_FILE.set((file, path));
}

/// Re-emitted so any view can react without owning a second channel.
/// With it comes the picture of a preview, made already.
#[derive(Clone, Debug)]
pub struct BridgeEvent(pub Arc<EngineEvent>, pub Option<Arc<RenderImage>>);

pub struct EngineBridge {
    engine: Option<Arc<LocalEngine>>,
    log: VecDeque<LogLine>,
    /// The readable name of each log source tag seen (worker environments and node paths resolved once).
    source_names: std::collections::HashMap<String, String>,
    events_seen: u64,
    /// The jobs the engine reported, with their nodes and timings (Queue panel, status bar).
    board: RunBoard,
    /// The VRAM and RAM picture and the resident models (status bar, resident-model card).
    memory: Option<MemoryState>,
    connected: bool,
    /// Declared model downloads asked for from this app, with their progress.
    downloads: crate::models::DownloadBoard,
    /// Lines for the log file while a batch of events is taken in: they are written in one go.
    unwritten: Option<String>,
    _task: Task<()>,
    _memory_poll: Task<()>,
}

/// The engine's events are taken in once in this time at most, which is once per frame: a burst of them is one
/// update of the window. (A test takes them as they come: its clock stands still.)
const PACE: std::time::Duration = if cfg!(test) {
    std::time::Duration::ZERO
} else {
    graft_tokens::timing::EVENT_PACE
};

const MEMORY_POLL: std::time::Duration = graft_tokens::timing::MEMORY_POLL;

impl EventEmitter<BridgeEvent> for EngineBridge {}

impl EngineBridge {
    /// Attach to `events` (an engine's `subscribe()` stream, or a dev feed). `engine` is only held
    /// so commands have somewhere to go; the bridge itself only reads the stream.
    pub fn new(
        engine: Option<Arc<LocalEngine>>,
        events: Option<Receiver<EngineEvent>>,
        cx: &mut Context<Self>,
    ) -> Self {
        let connected = events.is_some();
        let task = match events {
            Some(rx) => cx.spawn(async move |this, cx| {
                let batches = crate::feed::batches(rx, cx.background_executor());
                while let Ok(batch) = batches.recv().await {
                    if this
                        .update(cx, |bridge, cx| bridge.ingest_batch(batch, cx))
                        .is_err()
                    {
                        break;
                    }
                    if !PACE.is_zero() {
                        cx.background_executor().timer(PACE).await;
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
        let memory_poll = match &engine {
            Some(engine) => {
                let engine = engine.clone();
                cx.spawn(async move |this, cx| {
                    loop {
                        let asked = engine.clone();
                        if let Ok(Ok(state)) =
                            crate::rt::spawn(async move { asked.model_state().await })
                                .recv()
                                .await
                            && this
                                .update(cx, |bridge, cx| bridge.set_memory(state, cx))
                                .is_err()
                        {
                            break;
                        }
                        cx.background_executor().timer(MEMORY_POLL).await;
                    }
                })
            }
            None => Task::ready(()),
        };
        let mut bridge = Self {
            engine,
            log: VecDeque::new(),
            source_names: Default::default(),
            events_seen: 0,
            board: RunBoard::default(),
            memory: None,
            connected,
            downloads: Default::default(),
            unwritten: None,
            _task: task,
            _memory_poll: memory_poll,
        };
        let status = if connected {
            "Engine attached"
        } else {
            "No engine is attached"
        };
        bridge.push_log(Severity::Info, "ui", status);
        if let Some((_, path)) = LOG_FILE.get() {
            bridge.push_log(
                Severity::Info,
                "ui",
                format!("This log is also written to {}", path.display()),
            );
        }
        let problems = bridge.engine.as_ref().map(|e| e.folder_problems());
        let problems = problems.into_iter().flat_map(|p| [p.outputs, p.downloads]);
        for problem in problems.flatten().collect::<Vec<_>>() {
            bridge.push_log(Severity::Warn, "folders", problem);
        }
        if let Some(message) = bridge.missing_packs() {
            bridge.push_log(Severity::Error, "plugins", message);
        }
        bridge
    }

    /// The engine found none of the built-in node packs (only the Rust nodes load): its message, naming
    /// the folders it searched.
    pub fn missing_packs(&self) -> Option<String> {
        let registry = self.engine.as_ref()?.registry();
        let note = registry.diagnostics().iter().find(|d| {
            d.plugin.is_none() && d.root.is_none() && d.severity == graft_registry::Severity::Error
        })?;
        Some(note.message.clone())
    }

    pub fn engine(&self) -> Option<&Arc<LocalEngine>> {
        self.engine.as_ref()
    }

    pub fn board(&self) -> &RunBoard {
        &self.board
    }

    pub fn downloads(&self) -> &crate::models::DownloadBoard {
        &self.downloads
    }

    /// Downloads a model a plugin declares: the engine asks for consent (the approval dialog shows the
    /// size, source and licence), then progress arrives as events, for the Models panel.
    pub fn download_model(&mut self, plugin: &str, model: &str, cx: &mut Context<Self>) {
        self.download(plugin, model, false, cx);
    }

    /// The Models panel's Download button (its row showed the size, source and licence) and the
    /// Retry of a download: the click is the consent, so no second dialog asks again.
    pub fn download_model_clicked(&mut self, plugin: &str, model: &str, cx: &mut Context<Self>) {
        self.download(plugin, model, true, cx);
    }

    fn download(&mut self, plugin: &str, model: &str, asked: bool, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else {
            self.push_log(
                Severity::Warn,
                "models",
                "no engine is attached: nothing can be downloaded",
            );
            cx.notify();
            return;
        };
        if self.downloads.is_running(plugin, model) {
            return;
        }
        let title = engine
            .declared_models()
            .into_iter()
            .find(|d| d.plugin == plugin && d.model.id == model)
            .map_or_else(|| model.to_owned(), |d| d.model.title);
        self.downloads.requested(plugin, model, &title);
        self.push_log(
            Severity::Info,
            "models",
            format!("download of {plugin}/{model} asked for"),
        );
        let req = graft_core::ModelDownloadRequest {
            plugin: plugin.into(),
            model: Some(model.into()),
            origin: graft_core::graph::Origin::Ui,
            approvals: Vec::new(),
            asked,
        };
        let (plugin, model) = (plugin.to_owned(), model.to_owned());
        crate::rt::call(
            cx,
            async move { graft_core::EngineApi::download_models(&*engine, req).await },
            move |bridge: &mut Self, answer, cx| {
                let result = match answer {
                    Ok(report) => match report.outcomes.iter().find_map(|o| o.error.clone()) {
                        Some(e) => Err(e.message),
                        None => Ok(report.outcomes.iter().any(|o| o.path.is_some())),
                    },
                    Err(e) => Err(e.to_string()),
                };
                match &result {
                    Ok(_) => bridge.push_log(
                        Severity::Info,
                        "models",
                        format!("{plugin}/{model} is installed"),
                    ),
                    Err(e) => bridge.push_log(
                        Severity::Warn,
                        "models",
                        format!("{plugin}/{model} was not downloaded: {e}"),
                    ),
                }
                bridge.downloads.outcome(&plugin, &model, result);
                cx.notify();
            },
        );
        cx.notify();
    }

    pub fn cancel_download(&mut self, plugin: &str, model: &str, cx: &mut Context<Self>) {
        if let Some(engine) = self.engine.clone() {
            let (p, m) = (plugin.to_owned(), model.to_owned());
            crate::rt::call(
                cx,
                async move { graft_core::EngineApi::cancel_model_download(&*engine, p, m).await },
                |_: &mut Self, _, _| {},
            );
        }
    }

    pub fn dismiss_download(&mut self, plugin: &str, model: &str, cx: &mut Context<Self>) {
        self.downloads.dismiss(plugin, model);
        cx.notify();
    }

    /// Name the jobs a Run started after the graph they run.
    pub fn name_jobs(&mut self, jobs: &[graft_engine::JobId], title: &str, cx: &mut Context<Self>) {
        self.board.set_title(jobs, title);
        cx.notify();
    }

    /// The jobs of one batch, in run order from `tag.index`.
    pub fn tag_jobs(
        &mut self,
        jobs: &[graft_engine::JobId],
        tag: crate::runs::BatchTag,
        cx: &mut Context<Self>,
    ) {
        self.board.set_batch(jobs, tag);
        cx.notify();
    }

    /// The latest memory picture (none until the engine answered once).
    pub fn memory(&self) -> Option<&MemoryState> {
        self.memory.as_ref()
    }

    pub(crate) fn set_memory(&mut self, state: MemoryState, cx: &mut Context<Self>) {
        if self.memory.as_ref() != Some(&state) {
            self.memory = Some(state);
            cx.notify();
        }
    }

    pub fn is_connected(&self) -> bool {
        self.connected
    }

    pub fn events_seen(&self) -> u64 {
        self.events_seen
    }

    pub fn log(&self) -> impl DoubleEndedIterator<Item = &LogLine> {
        self.log.iter()
    }

    pub fn log_len(&self) -> usize {
        self.log.len()
    }

    /// The name the log shows for the source tag `source` ("Toy Diffusion worker", a node's title).
    pub fn source_name(&self, source: &str) -> String {
        self.source_names
            .get(source)
            .cloned()
            .unwrap_or_else(|| crate::logs::source_name(None, source))
    }

    /// The `index`-th line still in the ring (0 = oldest).
    pub fn log_line(&self, index: usize) -> Option<&LogLine> {
        self.log.get(index)
    }

    /// Add a line from the UI itself (a panel reporting what it asked the app to do).
    pub fn note(
        &mut self,
        severity: Severity,
        source: &str,
        message: impl Into<String>,
        cx: &mut Context<Self>,
    ) {
        self.push_log(severity, source, message);
        cx.notify();
    }

    fn push_log(
        &mut self,
        severity: Severity,
        source: impl Into<String>,
        message: impl Into<String>,
    ) {
        if self.log.len() == LOG_CAPACITY {
            self.log.pop_front();
        }
        let source: String = source.into();
        if !self.source_names.contains_key(&source) {
            // Every element of every mapped list is a source of its own.
            if self.source_names.len() >= MAX_SOURCE_NAMES {
                self.source_names.clear();
            }
            let name = crate::logs::source_name(self.engine.as_deref(), &source);
            self.source_names.insert(source.clone(), name);
        }
        let line = LogLine {
            at: std::time::SystemTime::now(),
            severity,
            source,
            message: message.into(),
        };
        if let Some((file, _)) = LOG_FILE.get() {
            let secs = line
                .at
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
                % 86_400;
            let stamp = format!("{:02}:{:02}:{:02}", secs / 3600, secs / 60 % 60, secs % 60);
            let text = format!(
                "{stamp} UTC {:?} {}: {}\n",
                line.severity, line.source, line.message
            );
            match &mut self.unwritten {
                Some(lines) => lines.push_str(&text),
                None => {
                    let _ = (&**file).write_all(text.as_bytes());
                }
            }
        }
        self.log.push_back(line);
    }

    /// Everything the engine said since the last frame, in one update of the window.
    fn ingest_batch(&mut self, batch: Vec<crate::feed::Arrived>, cx: &mut Context<Self>) {
        self.unwritten = Some(String::new());
        for crate::feed::Arrived { event, image } in batch {
            self.ingest(event, image, cx);
        }
        let lines = self.unwritten.take().unwrap_or_default();
        if let Some((file, _)) = LOG_FILE.get().filter(|_| !lines.is_empty()) {
            let _ = (&**file).write_all(lines.as_bytes());
        }
    }

    fn ingest(
        &mut self,
        event: EngineEvent,
        image: Option<Arc<RenderImage>>,
        cx: &mut Context<Self>,
    ) {
        self.events_seen += 1;
        match &event {
            EngineEvent::Run { run } => {
                self.ingest_run(run);
                if let RunEvent::JobQueued { job, .. } = run {
                    self.title_from_engine(job.clone(), cx);
                }
            }
            EngineEvent::DocChanged { label, origin, .. } => {
                let what = label.as_deref().unwrap_or("Edit");
                let by = match origin {
                    graft_core::graph::Origin::Mcp { client } => {
                        format!(" (by the agent {client})")
                    }
                    graft_core::graph::Origin::Cli => " (from the command line)".to_owned(),
                    _ => String::new(),
                };
                self.push_log(Severity::Info, "doc", format!("{what}{by}"));
            }
            EngineEvent::DocOpened { .. } => {
                self.push_log(Severity::Info, "doc", "Opened a workflow")
            }
            EngineEvent::DocClosed { .. } => {
                self.push_log(Severity::Info, "doc", "Closed a workflow")
            }
            EngineEvent::ModelsChanged => {
                if let Some(engine) = &self.engine {
                    engine.fill_open_docs();
                }
                self.push_log(Severity::Info, "models", "The model list changed")
            }
            EngineEvent::FoldersChanged => self.push_log(
                Severity::Info,
                "folders",
                "The outputs or the download folder changed",
            ),
            EngineEvent::RecipesChanged => {
                self.push_log(Severity::Info, "recipes", "The recipes changed")
            }
            EngineEvent::PluginsChanged => {
                self.push_log(Severity::Info, "plugins", "The plugins changed")
            }
            EngineEvent::ApprovalRequested { req } => {
                self.push_log(
                    Severity::Info,
                    "approval",
                    format!("Asks for approval: {}", req.summary),
                );
            }
            EngineEvent::ApprovalResolved { id, .. } => {
                self.push_log(
                    Severity::Info,
                    "approval",
                    format!("Approval {id} answered"),
                );
            }
            EngineEvent::ModelDownload { progress } => {
                if let Some(m) = &progress.message {
                    self.push_log(Severity::Info, "models", format!("{}: {m}", progress.title));
                }
                self.downloads.apply(progress);
            }
            // The card of the assistant's chat draws it.
            EngineEvent::Preparation { .. } => {}
            EngineEvent::Memory { state } => self.memory = Some(state.clone()),
            EngineEvent::SelectionChanged { .. } => {}
        }
        cx.emit(BridgeEvent(Arc::new(event), image));
        cx.notify();
    }

    /// Asks the engine what a queued job runs, for the Queue's name of jobs this app did not start.
    fn title_from_engine(&mut self, job: graft_engine::JobId, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else {
            return;
        };
        let id = job.clone();
        crate::rt::call(
            cx,
            async move { graft_core::EngineApi::job_status(&*engine, job).await },
            move |bridge: &mut Self, answer, cx| {
                if let Ok(snap) = answer
                    && !snap.graph_title.is_empty()
                {
                    bridge.board.name_untitled(&id, &snap.graph_title);
                    cx.notify();
                }
            },
        );
    }

    fn ingest_run(&mut self, run: &RunEvent) {
        self.board.apply(run);
        match run {
            RunEvent::JobFinished { error: Some(e), .. } => self.push_log(
                Severity::Error,
                "run",
                format!("The run failed: {}", e.message),
            ),
            RunEvent::Log {
                level,
                source,
                message,
            } => {
                let severity = match level.as_str() {
                    "error" => Severity::Error,
                    "warn" | "warning" => Severity::Warn,
                    "debug" | "trace" => Severity::Debug,
                    _ => Severity::Info,
                };
                self.push_log(severity, source.clone(), message.clone());
            }
            RunEvent::WorkerState { env, state } => {
                self.push_log(Severity::Info, "worker", format!("{env}: {state}"));
            }
            RunEvent::NodeOutputs { node, outputs, .. } => {
                self.push_log(
                    Severity::Debug,
                    "run",
                    format!(
                        "node {node} produced {} file{}",
                        outputs.len(),
                        if outputs.len() == 1 { "" } else { "s" }
                    ),
                );
            }
            RunEvent::JobQueued { .. }
            | RunEvent::JobStarted { .. }
            | RunEvent::JobFinished { error: None, .. }
            | RunEvent::NodeState { .. }
            | RunEvent::NodeProgress { .. }
            | RunEvent::NodePreview { .. }
            | RunEvent::NodeAudio { .. }
            | RunEvent::NodeText { .. }
            | RunEvent::NodeImage { .. }
            // The same text comes as a log line.
            | RunEvent::NodeWarning { .. } => {}
        }
    }
}
