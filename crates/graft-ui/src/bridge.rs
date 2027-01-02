//! `EngineBridge`: the one place engine events enter the UI. A foreground task takes them in batches
//! (`feed`), one per frame at most, and applies them to this entity on the UI thread; views observe the entity
//! (for counters and the log) or subscribe to [`BridgeEvent`] for the raw events.
//!
//! The bridge never calls the engine on the render path. Commands go out through the engine handle,
//! which later packages call from event handlers.

use async_channel::Receiver;
use gpui_kit::*;
use graft_core::{EngineEvent, LocalEngine, Preparation, PrepareState, RunPlace};
use graft_engine::{JobId, MemoryState, QueuePause, RunEvent, StorageState};
use graft_types::log_file::LogFile;
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, OnceLock},
};

use crate::runs::{BatchTag, Drained, JobRun, RunBoard, Tally};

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

/// Runs that one press cancelled, some of them before they had started, in the order they would have run: they can be
/// queued again.
pub(crate) type Cancelled = Vec<CancelledRun>;

#[derive(Clone, Debug)]
pub(crate) struct CancelledRun {
    pub job: JobId,
    pub batch: Option<BatchTag>,
    /// The workflow tab it is of; none when that was in an earlier session.
    pub tab: Option<u64>,
    /// It is held: the engine keeps it, also for the next start, until it is resumed or let go.
    pub held: bool,
    /// The workflow, to find it when it is opened again.
    pub place: RunPlace,
}

/// Held runs that were let go: for a moment they can still be kept.
struct LetGo {
    uid: u64,
    runs: Cancelled,
}

/// A run that came back: the cancelled job, and the one queued for it.
pub struct CameBack {
    pub old: JobId,
    pub new: JobId,
}

/// How long held runs that were let go can still be kept.
const UNDO: std::time::Duration = graft_tokens::canvas::run_pill::CHOICE;

/// The runs held from an earlier session, those of one workflow as one press.
fn held_before(engine: &LocalEngine) -> Vec<Cancelled> {
    let mut all: Vec<Cancelled> = Vec::new();
    for run in engine.held_runs() {
        let run = CancelledRun {
            job: run.job,
            batch: run.batch.as_ref().map(BatchTag::of),
            tab: None,
            held: true,
            place: run.place,
        };
        match all.iter_mut().find(|runs| runs[0].place.same(&run.place)) {
            Some(runs) => runs.push(run),
            None => all.push(vec![run]),
        }
    }
    all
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
    /// What was cancelled and did not come back, the last press at the end: that of this session, and before it the runs
    /// held from an earlier one.
    cancelled: Vec<Cancelled>,
    let_go: Option<LetGo>,
    /// The VRAM and RAM picture and the resident models (status bar, resident-model card).
    memory: Option<MemoryState>,
    /// What Graft holds on the disk, after the last change.
    storage: Option<StorageState>,
    /// Counts the changes of `memory`.
    memory_changed: u64,
    connected: bool,
    downloads: Vec<Preparation>,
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

/// Unsaved work that is not being kept is said in the window (`LocalEngine::recovery_trouble`).
fn say_unkept(
    mut said: tokio::sync::watch::Receiver<Option<String>>,
    cx: &mut Context<EngineBridge>,
) {
    said.mark_changed();
    cx.spawn(async move |_, cx| {
        while said.changed().await.is_ok() {
            if let Some(text) = said.borrow_and_update().clone() {
                cx.update(|cx| crate::snack::show(Severity::Error, text, Vec::new(), cx));
            }
        }
    })
    .detach();
}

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

pub(crate) fn missing_packs(engine: &LocalEngine) -> Option<String> {
    let registry = engine.registry();
    let note = registry.diagnostics().iter().find(|d| {
        d.plugin.is_none() && d.root.is_none() && d.severity == graft_registry::Severity::Error
    })?;
    Some(note.message.clone())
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
        if let Some(engine) = &engine {
            say_unkept(engine.recovery_trouble(), cx);
        }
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
                // It sleeps most of the time; the engine is not kept by that.
                let engine = Arc::downgrade(engine);
                cx.spawn(async move |this, cx| {
                    while let Some(asked) = engine.upgrade() {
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
        let downloads = engine.as_ref().map(|e| e.preparations());
        let downloads = downloads.unwrap_or_default();
        let cancelled = engine.as_ref().map(|e| held_before(e));
        let mut bridge = Self {
            engine,
            log: VecDeque::new(),
            lines: 0,
            source_names: Default::default(),
            events_seen: 0,
            runs_changed: 0,
            board: RunBoard::default(),
            cancelled: cancelled.unwrap_or_default(),
            let_go: None,
            memory: None,
            storage: None,
            memory_changed: 0,
            connected,
            downloads,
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
        missing_packs(self.engine.as_ref()?)
    }

    pub fn engine(&self) -> Option<&Arc<LocalEngine>> {
        self.engine.as_ref()
    }

    pub fn board(&self) -> &RunBoard {
        &self.board
    }

    /// Every download, oldest first: a workflow's files, a single model, the Assistant's, an agent's; also the finished ones
    /// until the list is cleared.
    pub fn downloads(&self) -> &[Preparation] {
        &self.downloads
    }

    /// The list as the engine has it now: its events say when.
    pub(crate) fn refresh_downloads(&mut self, cx: &mut Context<Self>) {
        if let Some(engine) = &self.engine {
            self.downloads = engine.preparations();
            cx.notify();
        }
    }

    /// Says in the Log what came of a download, when it is over.
    fn download_told(&mut self, p: &Preparation) {
        let before = self.downloads.iter().find(|d| d.id == p.id);
        if before.is_none_or(|d| d.state == p.state) || !p.had_work() {
            return;
        }
        let problem = p.files.iter().find_map(|f| f.problem.as_ref());
        match p.state {
            PrepareState::Done => {
                let text = format!("{}: every file is here", p.title);
                self.push_log(Severity::Info, "models", text)
            }
            PrepareState::Failed => {
                let why = problem.map_or("it stopped", |p| p.message.as_str());
                let text = format!("{} was not downloaded: {why}", p.title);
                self.push_log(Severity::Warn, "models", text)
            }
            _ => {}
        }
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

    /// Remembers runs that are being cancelled, each with its workflow tab. With `hold` those the engine keeps wait for
    /// Resume.
    pub fn remember_cancelled(
        &mut self,
        jobs: Vec<(JobId, Option<u64>)>,
        hold: bool,
        cx: &mut Context<Self>,
    ) {
        let runs = jobs.into_iter().map(|(job, tab)| {
            let kept = self.engine.as_ref().and_then(|e| e.kept_open(&job));
            CancelledRun {
                batch: self.board.job(&job).and_then(|j| j.batch),
                tab,
                held: hold && kept.is_some(),
                place: kept.unwrap_or_default(),
                job,
            }
        });
        let runs = runs.collect();
        self.cancelled.push(runs);
        self.note_runs(cx);
    }

    /// The batches the held runs are of, run by run, with their workflows' names.
    pub(crate) fn held_batches(&self) -> Vec<(BatchTag, String)> {
        let held = self.cancelled.iter().flatten().filter(|r| r.held);
        held.filter_map(|r| Some((r.batch?, r.place.title.clone())))
            .collect()
    }

    pub(crate) fn restore_batch(&mut self, tag: BatchTag, title: &str, tally: Tally, ran_ms: u64) {
        self.board.restore(tag, title, tally, ran_ms);
        self.runs_changed += 1;
    }

    /// The held runs `of` a workflow, in their order.
    pub(crate) fn held(&self, of: impl Fn(&CancelledRun) -> bool) -> Vec<&CancelledRun> {
        let runs = self.cancelled.iter().flatten();
        runs.filter(|r| r.held && of(r)).collect()
    }

    /// Takes the held runs `of` a workflow, to resume them or to let them go. Nobody else can take them then.
    pub(crate) fn take_held(
        &mut self,
        of: impl Fn(&CancelledRun) -> bool,
        cx: &mut Context<Self>,
    ) -> Cancelled {
        let mut taken = Cancelled::new();
        for press in &mut self.cancelled {
            taken.extend(press.extract_if(.., |r| r.held && of(r)));
        }
        self.cancelled.retain(|press| !press.is_empty());
        self.note_runs(cx);
        taken
    }

    /// Takes what the last press cancelled.
    pub(crate) fn take_cancelled(&mut self, cx: &mut Context<Self>) -> Cancelled {
        self.note_runs(cx);
        self.cancelled.pop().unwrap_or_default()
    }

    /// These did not come back after all.
    pub(crate) fn return_cancelled(&mut self, runs: Cancelled, cx: &mut Context<Self>) {
        if !runs.is_empty() {
            self.cancelled.push(runs);
            self.note_runs(cx);
        }
    }

    /// Gives held runs up. For `UNDO` they can still be kept; Graft closing meanwhile keeps them too.
    pub(crate) fn let_go(&mut self, uid: u64, runs: Cancelled, cx: &mut Context<Self>) {
        self.really_let_go();
        if runs.is_empty() {
            return;
        }
        let first = runs[0].job.clone();
        self.let_go = Some(LetGo { uid, runs });
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(UNDO).await;
            this.update(cx, |bridge, cx| {
                if bridge
                    .let_go
                    .as_ref()
                    .is_some_and(|l| l.runs[0].job == first)
                {
                    bridge.really_let_go();
                    bridge.note_runs(cx);
                }
            })
            .ok();
        })
        .detach();
        self.note_runs(cx);
    }

    fn really_let_go(&mut self) {
        if let (Some(gone), Some(engine)) = (self.let_go.take(), &self.engine) {
            let jobs: Vec<JobId> = gone.runs.into_iter().map(|r| r.job).collect();
            engine.let_go(&jobs);
        }
    }

    /// How many runs of this workflow were let go a moment ago.
    pub(crate) fn letting_go(&self, uid: u64) -> Option<u32> {
        let gone = self.let_go.as_ref().filter(|l| l.uid == uid)?;
        Some(gone.runs.len() as u32)
    }

    /// Undo of letting go.
    pub(crate) fn keep_held(&mut self, cx: &mut Context<Self>) {
        let runs = self.let_go.take().map(|l| l.runs).unwrap_or_default();
        self.return_cancelled(runs, cx);
    }

    /// Jobs that had not started are taken back: they count nowhere.
    pub(crate) fn taken_back(&mut self, jobs: &[JobId], cx: &mut Context<Self>) {
        self.board.taken_back(jobs);
        self.note_runs(cx);
    }

    /// The workflow, as the estimates know it, that these jobs run.
    pub(crate) fn set_work(&mut self, jobs: &[JobId], work: u64) {
        self.board.set_work(jobs, work);
    }

    /// How many runs Bring Back would queue again: those the last press cancelled.
    pub fn cancelled(&self) -> usize {
        self.cancelled.last().map_or(0, Vec::len)
    }

    /// They wait for Resume, as in the Run widget: runs that were stopped, not single ones that were cancelled.
    pub(crate) fn cancelled_held(&self) -> bool {
        (self.cancelled.last()).is_some_and(|press| press.iter().all(|r| r.held))
    }

    /// The engine was told to stop these jobs; each ends when its node lets go.
    pub fn stopping(&mut self, jobs: &[JobId], cx: &mut Context<Self>) {
        self.board.stopping(jobs);
        self.note_runs(cx);
    }

    /// Queues cancelled runs again, each in its place of its batch.
    pub(crate) fn bring_back(&mut self, runs: Cancelled, cx: &mut Context<Self>) -> Vec<CameBack> {
        let Some(engine) = self.engine.clone() else {
            return Vec::new();
        };
        let ids: Vec<JobId> = runs.iter().map(|r| r.job.clone()).collect();
        let mut runs: HashMap<JobId, CancelledRun> =
            runs.into_iter().map(|r| (r.job.clone(), r)).collect();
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
            back.push(CameBack { old, new });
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

    /// An event as if the engine had told of it.
    #[cfg(test)]
    pub(crate) fn told(&mut self, event: EngineEvent, cx: &mut Context<Self>) {
        let event = crate::feed::Arrived { event, image: None };
        self.ingest_batch(vec![event], cx);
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
            }
            EngineEvent::Preparation { preparation } => {
                self.download_told(preparation);
                match &self.engine {
                    // What it has now: a press may be ahead of the events that are on their way.
                    Some(engine) => self.downloads = engine.preparations(),
                    None => {
                        self.downloads.retain(|p| p.id != preparation.id);
                        self.downloads.push((**preparation).clone());
                    }
                }
            }
            EngineEvent::Memory { state } => {
                self.memory = Some(state.clone());
                self.memory_changed += 1;
            }
            // The runtime logs a pause itself.
            EngineEvent::Storage { state, .. } => self.storage = Some(state.clone()),
            // The Assets tab and the prompts read the one, the Outputs panel shows the other.
            EngineEvent::SelectionChanged { .. }
            | EngineEvent::AssetsChanged { .. }
            | EngineEvent::OutputsMarked { .. } => {}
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
        // It had ended before it was stopped: there is nothing to come back.
        if let RunEvent::JobFinished { job, status, .. } = run
            && *status != graft_engine::JobStatus::Cancelled
        {
            for press in &mut self.cancelled {
                press.retain(|r| r.job != *job);
            }
            self.cancelled.retain(|press| !press.is_empty());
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
            | RunEvent::NodeHeld { .. }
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
            b.remember_cancelled((0..4).map(|n| (job(n), None)).collect(), false, cx);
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
