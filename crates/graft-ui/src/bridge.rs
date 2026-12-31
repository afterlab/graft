//! `EngineBridge`: the one place engine events enter the UI. A foreground task takes them in batches
//! (`feed`), one per frame at most, and applies them to this entity on the UI thread; views observe the entity
//! (for counters and the log) or subscribe to [`BridgeEvent`] for the raw events.
//!
//! The bridge never calls the engine on the render path. Commands go out through the engine handle,
//! which later packages call from event handlers.

use async_channel::Receiver;
use gpui_kit::*;
use graft_core::{EngineEvent, LocalEngine};
use graft_engine::{JobId, MemoryState, QueuePause, RunEvent, StorageState};
use graft_types::log_file::LogFile;
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, OnceLock},
};

use crate::runs::{BatchTag, Drained, JobRun, RunBoard};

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
    /// Its number: lines count up from 1.
    pub id: u64,
    /// When the bridge received it.
    pub at: std::time::SystemTime,
    pub severity: Severity,
    pub source: String,
    pub message: String,
    /// The failed run it tells of: a click can go there.
    pub job: Option<JobId>,
}

/// Runs that one press cancelled, some of them before they had started: they can be queued again.
struct Cancelled {
    /// In the order they would have run.
    runs: Vec<CancelledRun>,
}

struct CancelledRun {
    job: JobId,
    batch: Option<BatchTag>,
    /// The workflow tab it is of.
    tab: Option<u64>,
}

/// A run that came back: the cancelled job, the one queued for it, and the workflow tab it is of.
pub struct CameBack {
    pub old: JobId,
    pub new: JobId,
    pub tab: Option<u64>,
}

/// The app's log file (set once by the binary): every log line is also appended there.
static LOG_FILE: OnceLock<Arc<LogFile>> = OnceLock::new();

/// Mirror the log console into `file` (its path is shown as the first line of the console).
pub fn set_log_file(file: Arc<LogFile>) {
    let _ = LOG_FILE.set(file);
}

/// Re-emitted so any view can react without owning a second channel.
/// With it comes the picture of a preview, made already.
#[derive(Clone, Debug)]
pub struct BridgeEvent(pub Arc<EngineEvent>, pub Option<Arc<RenderImage>>);

pub struct EngineBridge {
    engine: Option<Arc<LocalEngine>>,
    log: VecDeque<LogLine>,
    /// The lines written so far, also those that left the ring.
    lines: u64,
    /// The readable name of each log source tag seen (worker environments and node paths resolved once).
    source_names: std::collections::HashMap<String, String>,
    events_seen: u64,
    /// Counts the changes of the jobs and of what the queue waits for: a view of them draws again when it is another.
    runs_changed: u64,
    /// The jobs the engine reported, with their nodes and timings (Queue panel, status bar).
    board: RunBoard,
    /// What was cancelled this session and did not come back, the last press at the end.
    cancelled: Vec<Cancelled>,
    /// The VRAM and RAM picture and the resident models (status bar, resident-model card).
    memory: Option<MemoryState>,
    /// What Graft holds on the disk, after the last change.
    storage: Option<StorageState>,
    /// Counts the changes of `memory`.
    memory_changed: u64,
    connected: bool,
    /// Declared model downloads asked for from this app, with their progress.
    downloads: crate::models::DownloadBoard,
    /// Lines for the log file while a batch of events is taken in: they are written in one go.
    unwritten: Option<String>,
    _task: Task<()>,
    _memory_poll: Task<()>,
}

/// The engine's events are taken in once in this time at most, so a burst of them is one update of the window. (A test takes them as they come: its clock stands still.)
const PACE: std::time::Duration = if cfg!(test) {
    std::time::Duration::ZERO
} else {
    graft_tokens::timing::EVENT_PACE
};

const MEMORY_POLL: std::time::Duration = graft_tokens::timing::MEMORY_POLL;

impl EventEmitter<BridgeEvent> for EngineBridge {}

/// Whether an event changes what is said of the jobs. Pictures and sound of a running node do not, and neither does a
/// line of the log.
fn changes_runs(event: &EngineEvent) -> bool {
    match event {
        EngineEvent::Run { run } => !matches!(
            run,
            RunEvent::NodePreview { .. }
                | RunEvent::NodeImage { .. }
                | RunEvent::NodeAudio { .. }
                | RunEvent::NodeText { .. }
                | RunEvent::Log { .. }
        ),
        EngineEvent::Storage { .. } => true,
        _ => false,
    }
}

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
            lines: 0,
            source_names: Default::default(),
            events_seen: 0,
            runs_changed: 0,
            board: RunBoard::default(),
            cancelled: Vec::new(),
            memory: None,
            storage: None,
            memory_changed: 0,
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
        if let Some(file) = LOG_FILE.get() {
            bridge.push_log(
                Severity::Info,
                "ui",
                format!("This log is also written to {}", file.path().display()),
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
        self.note_runs(cx);
    }

    /// The jobs of one batch, in run order from `tag.index`.
    pub fn tag_jobs(
        &mut self,
        jobs: &[graft_engine::JobId],
        tag: crate::runs::BatchTag,
        cx: &mut Context<Self>,
    ) {
        self.board.set_batch(jobs, tag);
        self.note_runs(cx);
    }

    /// Remembers runs that are being cancelled, each with its workflow tab.
    pub fn remember_cancelled(&mut self, jobs: Vec<(JobId, Option<u64>)>, cx: &mut Context<Self>) {
        let runs = jobs.into_iter().map(|(job, tab)| CancelledRun {
            batch: self.board.job(&job).and_then(|j| j.batch),
            job,
            tab,
        });
        let runs = runs.collect();
        self.cancelled.push(Cancelled { runs });
        self.note_runs(cx);
    }

    /// A run ended by itself before the engine could stop it: it was not cancelled, so it does not come back.
    fn not_cancelled(&mut self, job: &JobId) {
        for press in &mut self.cancelled {
            press.runs.retain(|r| r.job != *job);
        }
        self.cancelled.retain(|press| !press.runs.is_empty());
    }

    /// How many runs Bring Back would queue again: those the last press cancelled.
    pub fn cancelled(&self) -> usize {
        self.cancelled.last().map_or(0, |c| c.runs.len())
    }

    /// The engine was told to stop these jobs; each ends when its node lets go.
    pub fn stopping(&mut self, jobs: &[JobId], cx: &mut Context<Self>) {
        self.board.stopping(jobs);
        self.note_runs(cx);
    }

    /// Queues again what the last press cancelled, each run in its place of its batch.
    pub fn bring_back(&mut self, cx: &mut Context<Self>) -> Vec<CameBack> {
        let (Some(engine), Some(last)) = (self.engine.clone(), self.cancelled.pop()) else {
            return Vec::new();
        };
        let ids: Vec<JobId> = last.runs.iter().map(|r| r.job.clone()).collect();
        let mut runs: HashMap<JobId, CancelledRun> =
            last.runs.into_iter().map(|r| (r.job.clone(), r)).collect();
        let mut back = Vec::new();
        for (old, new) in engine.bring_back(&ids) {
            let run = runs.remove(&old);
            let then = run.as_ref().and_then(|r| r.batch);
            let tag = self.board.job(&old).and_then(|j| j.batch).or(then);
            self.board.came_back(&old, tag);
            // The engine knows the batch of a request of several runs; Run Until Cancelled's is the app's.
            if let Some(tag) = tag.filter(|t| t.total.is_none()) {
                self.board.set_batch(std::slice::from_ref(&new), tag);
            }
            let tab = run.and_then(|r| r.tab);
            back.push(CameBack { old, new, tab });
        }
        self.note_runs(cx);
        back
    }

    /// The queue ran dry: what it came to, once.
    pub fn take_drained(&mut self) -> Option<Drained> {
        self.board.take_drained()
    }

    /// The latest memory picture (none until the engine answered once).
    pub fn memory(&self) -> Option<&MemoryState> {
        self.memory.as_ref()
    }

    /// What Graft holds on the disk, as the engine said last.
    pub(crate) fn storage(&self) -> Option<&StorageState> {
        self.storage.as_ref()
    }

    /// Why the queue starts no job.
    pub(crate) fn queue_pause(&self) -> Option<&QueuePause> {
        self.storage.as_ref()?.paused.as_ref()
    }

    pub(crate) fn set_memory(&mut self, state: MemoryState, cx: &mut Context<Self>) {
        if self.memory.as_ref() != Some(&state) {
            self.memory = Some(state);
            self.memory_changed += 1;
            cx.notify();
        }
    }

    pub fn is_connected(&self) -> bool {
        self.connected
    }

    pub fn memory_changed(&self) -> u64 {
        self.memory_changed
    }

    pub fn runs_changed(&self) -> u64 {
        self.runs_changed
    }

    fn note_runs(&mut self, cx: &mut Context<Self>) {
        self.runs_changed += 1;
        cx.notify();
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

    /// The number of the newest line: it changes when the log does.
    pub fn log_lines(&self) -> u64 {
        self.lines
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
            // A long night of plain lines does not push out what went wrong in its first hour.
            let errors = self.log.iter().filter(|l| l.severity == Severity::Error);
            let plain = self.log.iter().position(|l| l.severity != Severity::Error);
            let full = errors.count() > LOG_CAPACITY / 2;
            self.log.remove(plain.filter(|_| !full).unwrap_or(0));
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
        self.lines += 1;
        let line = LogLine {
            id: self.lines,
            at: std::time::SystemTime::now(),
            severity,
            source,
            message: message.into(),
            job: None,
        };
        if let Some(file) = LOG_FILE.get() {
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
                    let _ = file.append(text.as_bytes());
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
        if let Some(file) = LOG_FILE.get().filter(|_| !lines.is_empty()) {
            let _ = file.append(lines.as_bytes());
        }
    }

    fn ingest(
        &mut self,
        event: EngineEvent,
        image: Option<Arc<RenderImage>>,
        cx: &mut Context<Self>,
    ) {
        self.events_seen += 1;
        self.runs_changed += u64::from(changes_runs(&event));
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
            EngineEvent::Memory { state } => {
                self.memory = Some(state.clone());
                self.memory_changed += 1;
            }
            // The runtime logs a pause itself.
            EngineEvent::Storage { state, .. } => self.storage = Some(state.clone()),
            // The Outputs panel shows them.
            EngineEvent::SelectionChanged { .. } | EngineEvent::OutputsMarked { .. } => {}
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
            async move { engine.job_snapshot(&job) },
            move |bridge: &mut Self, answer, cx| {
                if let Some(snap) = answer
                    && !snap.graph_title.is_empty()
                {
                    bridge.board.name_untitled(&id, &snap.graph_title);
                    bridge.note_runs(cx);
                }
            },
        );
    }

    fn ingest_run(&mut self, run: &RunEvent) {
        self.board.apply(run);
        if let RunEvent::JobFinished { job, status, .. } = run
            && *status != graft_engine::JobStatus::Cancelled
        {
            self.not_cancelled(job);
        }
        match run {
            RunEvent::JobFinished {
                job,
                error: Some(e),
                ..
            } => {
                let name = self.board.job(job).map(JobRun::name);
                let name = name.unwrap_or_else(|| "A run".to_owned());
                self.push_log(
                    Severity::Error,
                    "run",
                    format!("{name} failed: {}", e.message),
                );
                if let Some(line) = self.log.back_mut() {
                    line.job = Some(job.clone());
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;
    use gpui_kit::TestAppContext;

    #[gpui_kit::test]
    fn a_run_that_ended_before_it_was_stopped_does_not_come_back(cx: &mut TestAppContext) {
        use graft_engine::JobStatus::{Cancelled, Failed, Succeeded};
        let bridge = cx.new(|cx| EngineBridge::new(None, None, cx));
        bridge.update(cx, |b, cx| {
            let job = |n: usize| JobId(format!("j{n}"));
            b.remember_cancelled((0..4).map(|n| (job(n), None)).collect(), cx);
            for (n, status) in [Failed, Succeeded, Cancelled, Cancelled]
                .into_iter()
                .enumerate()
            {
                b.ingest_run(&RunEvent::JobFinished {
                    job: job(n),
                    status,
                    outputs: Vec::new(),
                    error: None,
                });
            }
            assert_eq!(b.cancelled(), 2);
        });
    }

    #[gpui_kit::test]
    fn an_error_stays_in_the_log_and_names_its_run(cx: &mut TestAppContext) {
        let bridge = cx.new(|cx| EngineBridge::new(None, None, cx));
        bridge.update(cx, |b, cx| {
            let job = JobId("j".into());
            let queued = RunEvent::JobQueued {
                job: job.clone(),
                batch: Some(graft_engine::JobBatch {
                    first: JobId("i".into()),
                    index: 17,
                    total: 300,
                }),
            };
            b.board.apply(&queued);
            b.name_jobs(std::slice::from_ref(&job), "portrait", cx);
            let finished = RunEvent::JobFinished {
                job: job.clone(),
                status: graft_engine::JobStatus::Failed,
                outputs: Vec::new(),
                error: Some(graft_engine::ErrorSummary {
                    node: None,
                    kind: "x".into(),
                    message: "no space left".into(),
                    detail: None,
                    fix: None,
                }),
            };
            b.ingest_run(&finished);
            for n in 0..LOG_CAPACITY * 2 {
                b.push_log(Severity::Info, "worker", format!("line {n}"));
            }
            assert_eq!(b.log.len(), LOG_CAPACITY);
            let first = b.log.front().expect("the error");
            assert_eq!(
                first.message,
                "portrait, run 17 of 300, failed: no space left"
            );
            assert_eq!(first.job.as_ref(), Some(&job));
        });
    }
}
