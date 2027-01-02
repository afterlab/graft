//! The Queue panel in three stages: the jobs running now (tall, with the node, its step, the time left and
//! Cancel), the jobs up next (numbered, to move or remove), and the history by day. A job is in one stage only
//! and a batch is one row in each. The selected job's details show beside the list, or over it in a narrow
//! panel (`details`); Up, Down and Enter work like a click. Stages and days fold, and their runs stand under their names.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::resizable::{ResizableState, h_resizable, resizable_panel};
use gpui_kit::*;
use graft_core::KeptRun;
use graft_engine::{JobId, JobStatus, RunEvent};
use graft_tokens::{ColorRole, Radius, Size, Space, TypeRole};

use super::board::{BatchState, BatchTag, Drained, JobRun, Part, Progress, Tally};
use super::stages::{self, Line};
use super::status::running_text;
use crate::actions::{self, ctx};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::canvas::{CanvasView, duration_text};
use crate::chrome::icon_button;
use crate::dialog::{self, Ask};
use crate::icons::{Icon, icon};
use crate::panels::PanelKind;
use crate::queue::{self as jobs_queue, Batch, History, Past, PastBatch, Summary, span};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};
use crate::viewer::OutputsPanel;
use crate::widgets::{ButtonKind, button, message, progress_bar, text_button};
use crate::workflows::Folds;
use crate::{popup, rows};

/// Thumbnails kept before the next one makes the oldest off screen go.
const KEEP_THUMBS: usize = 300;

pub struct QueuePanel {
    focus: FocusHandle,
    pub(super) bridge: Entity<EngineBridge>,
    canvas: Entity<CanvasView>,
    pub(super) outputs: Entity<OutputsPanel>,
    /// The job the person chose. Until then the running one shows, else the newest.
    pub(super) selected: Option<JobId>,
    /// In a narrow panel the details cover the list.
    pub(super) reading: bool,
    pub(super) failed_only: bool,
    /// Finished jobs, also of earlier sessions.
    pub(super) history: History,
    /// When this panel was made: tells the batches of two sessions apart in the history.
    pub(super) session: u64,
    /// The history changed and is about to be written.
    write_due: bool,
    /// What the list shows, from the last draw. The running jobs: of a batch, its runs in one entry, the lowest first.
    pub(super) running: Vec<JobId>,
    pub(super) going: Vec<Vec<JobId>>,
    waiting: Vec<Vec<JobId>>,
    lines: Vec<Line>,
    folds: Folds,
    /// The heading the arrow keys are at; none while they are at the selected job.
    heading: Option<Line>,
    /// The lines of the history, and what they were made for: its changes, the filter and the time.
    past: (Option<(u64, bool, u64)>, Vec<Line>),
    scroll: UniformListScrollHandle,
    split: Entity<ResizableState>,
    /// The panel's width, from the last paint.
    width: Rc<Cell<Pixels>>,
    pub(super) details_width: Rc<Cell<Pixels>>,
    pub(super) details_scroll: super::details::DetailsScroll,
    /// The state of the jobs the last draw was asked for.
    seen: u64,
    /// Small pictures of result files; none while one is read and for a file without one. With each, when it was last
    /// asked for, as counted by `asks`.
    thumbs: HashMap<PathBuf, (u64, Option<Arc<RenderImage>>)>,
    asks: u64,
    /// `asks` when the last two draws began: what was asked for after the first of them is on screen.
    drawn: (u64, u64),
    /// Previews of the listed jobs that made room for newer ones.
    pub(super) gone: HashSet<PathBuf>,
    _watch: Subscription,
    _events: Subscription,
}

impl EventEmitter<PanelEvent> for QueuePanel {}

impl QueuePanel {
    pub fn new(
        bridge: Entity<EngineBridge>,
        canvas: Entity<CanvasView>,
        outputs: Entity<OutputsPanel>,
        cx: &mut Context<Self>,
    ) -> Self {
        // A preview, a sound or a line of the log changes nothing here.
        let watch = cx.observe(&bridge, |this, bridge, cx| {
            let now = bridge.read(cx).runs_changed();
            if std::mem::replace(&mut this.seen, now) != now {
                cx.notify();
            }
        });
        let events = cx.subscribe(&bridge, |this, bridge, event: &BridgeEvent, cx| {
            this.keep_finished(&bridge, event, cx)
        });
        let engine = bridge.read(cx).engine().cloned();
        let data_dir = engine.as_ref().map(|e| e.config.data_dir.clone());
        let folds = engine.as_ref().map(|e| e.config.ui_folder());
        let history = History::load(data_dir.as_deref());
        if let Some(engine) = engine {
            let in_use = history.kept_requests();
            let clean = async move { engine.forget_kept_runs(&in_use) };
            cx.background_executor().spawn(clean).detach();
        }
        outputs.update(cx, |o, cx| o.learn_runs(history.items().to_vec(), cx));
        let panel = Self {
            history,
            _events: events,
            focus: cx.focus_handle(),
            bridge,
            canvas,
            outputs,
            selected: None,
            reading: false,
            failed_only: false,
            write_due: false,
            session: jobs_queue::now(),
            running: Vec::new(),
            going: Vec::new(),
            waiting: Vec::new(),
            lines: Vec::new(),
            folds: Folds::load(folds),
            heading: None,
            past: (None, Vec::new()),
            scroll: UniformListScrollHandle::new(),
            split: cx.new(|_| ResizableState::default()),
            width: Rc::new(Cell::new(Pixels::ZERO)),
            details_width: Rc::new(Cell::new(px_size(Size::QueueWide))),
            details_scroll: Default::default(),
            seen: 0,
            thumbs: HashMap::new(),
            asks: 0,
            drawn: (0, 0),
            gone: HashSet::new(),
            _watch: watch,
        };
        panel.restore(cx);
        panel
    }

    /// Puts a job that just finished into the history.
    fn keep_finished(
        &mut self,
        bridge: &Entity<EngineBridge>,
        event: &BridgeEvent,
        cx: &mut Context<Self>,
    ) {
        if let graft_core::EngineEvent::Storage { removed, .. } = &*event.0
            && !removed.is_empty()
        {
            self.gone.extend(removed.iter().cloned());
            let listed: HashSet<&PathBuf> = self
                .history
                .items()
                .iter()
                .flat_map(|p| &p.previews)
                .collect();
            self.gone.retain(|p| listed.contains(p));
            return cx.notify();
        }
        let graft_core::EngineEvent::Run {
            run: RunEvent::JobFinished { job, outputs, .. },
        } = &*event.0
        else {
            return;
        };
        let board = bridge.read(cx).board();
        let Some(run) = board.job(job).filter(|_| !board.returned(job)) else {
            return;
        };
        // A job taken out of the queue never ran: it leaves the list, and its batch says how many did.
        let ran = run.status != JobStatus::Cancelled || run.started.is_some();
        let past = ran.then(|| {
            let mut past = Past::of(run, outputs, self.session, |path| {
                self.title_of(job, path, cx).to_string()
            });
            past.values = self.values_of(job, cx);
            self.in_its_batch(past, run)
        });
        let failed = run.status == JobStatus::Failed;
        match past {
            Some(past) => self.history.record(past),
            None => self.history.stopped(job),
        }
        self.batches_changed(cx);
        self.tell_outputs(cx);
        if failed {
            self.keep_for_again(job.clone(), cx);
        }
        self.write_soon(cx);
        cx.notify();
    }

    /// The values the engine gave a run of this session in place of those of the workflow.
    fn values_of(
        &self,
        job: &JobId,
        cx: &App,
    ) -> std::collections::BTreeMap<String, serde_json::Value> {
        let engine = self.bridge.read(cx).engine();
        let snapshot = engine.and_then(|e| e.job_snapshot(job));
        snapshot.map(|s| s.values).unwrap_or_default()
    }

    /// The same of any run that is listed, in words.
    pub(super) fn given_to(&self, job: &JobId, cx: &App) -> Option<String> {
        match self.history.find(&job.0) {
            Some(past) => past.given(),
            None => jobs_queue::given(&self.values_of(job, cx)),
        }
    }

    /// The batches the board knows go into the history: the tag of a run that ended before the app's answer with
    /// it arrived, and the totals.
    pub(crate) fn batches_changed(&mut self, cx: &mut Context<Self>) {
        let board = self.bridge.read(cx).board();
        let mut seen = HashSet::new();
        let mut tags: HashMap<&str, PastBatch> = HashMap::new();
        for run in board.jobs().filter(|j| !j.live()) {
            let Some(tag) = run.batch else { continue };
            if !board.returned(&run.id) {
                let mut of = PastBatch::new(tag, self.session);
                of.key = self.key(tag.id);
                tags.insert(&run.id.0, of);
            }
            if seen.insert(tag.id)
                && let Some(batch) = board.batch(tag.id)
            {
                self.history.put_batch(self.batch_of(batch, cx));
            }
        }
        self.history.tag(tags);
        self.write_soon(cx);
    }

    /// The key of a batch of the board: one that began in an earlier session keeps its own.
    pub(super) fn key(&self, id: u64) -> String {
        self.history.key_of(id, self.session)
    }

    fn held(&self, id: u64, cx: &App) -> u32 {
        let held = self.bridge.read(cx).held_batches();
        held.iter().filter(|(tag, _)| tag.id == id).count() as u32
    }

    /// "Stopped at 3 of 12": the rest of a batch that ended is held for Resume.
    pub(super) fn stopped_at(&self, batch: &Batch, cx: &App) -> Option<String> {
        let bridge = self.bridge.read(cx);
        let of = |tag: &BatchTag| self.key(tag.id) == batch.key;
        let held = bridge.held_batches().iter().any(|(tag, _)| of(tag));
        let live = (bridge.board().live_jobs()).any(|j| j.batch.is_some_and(|tag| of(&tag)));
        let at = batch.tally.done() + 1;
        let total = batch.total.filter(|total| held && !live && at <= *total)?;
        Some(format!("Stopped at {at} of {total}"))
    }

    fn batch_of(&self, state: &BatchState, cx: &App) -> Batch {
        let mut batch = Batch::of(state, self.session);
        batch.key = self.key(state.id);
        // Those that are held have not ended: they come back.
        let held = self.held(state.id, cx);
        batch.tally.cancelled = batch.tally.cancelled.saturating_sub(held);
        batch
    }

    pub(super) fn in_its_batch(&self, mut past: Past, run: &JobRun) -> Past {
        if let (Some(of), Some(tag)) = (&mut past.batch, run.batch) {
            of.key = self.key(tag.id);
        }
        past
    }

    /// The batches whose runs are held from an earlier session go on in their counts: the history has how the others of
    /// them ended. A crash can have come before the last of that was written, but which runs are left is known.
    fn restore(&self, cx: &mut Context<Self>) {
        let mut left: HashMap<u64, (BatchTag, u32)> = HashMap::new();
        for (tag, _) in self.bridge.read(cx).held_batches() {
            left.entry(tag.id).or_insert((tag, 0)).1 += 1;
        }
        for (id, (tag, left)) in left {
            let key = self.key(id);
            let mut tally = self.history.batch(&key).tally;
            let ended = tag.total.unwrap_or(0).saturating_sub(left);
            tally.cancelled = tally.cancelled.min(ended.saturating_sub(tally.failed));
            tally.ok = ended.saturating_sub(tally.failed + tally.cancelled);
            // The board counts them as stopped until they come back.
            tally.cancelled += left;
            let (title, ms, runs) = self.history.took(&key);
            let mean = ms / u64::from(runs.max(1));
            let ran = mean * u64::from(tally.ok + tally.failed);
            self.bridge.update(cx, |b, _| {
                b.restore_batch(tag, title.as_deref().unwrap_or_default(), tally, ran)
            });
        }
    }

    /// How long a run of this workflow usually takes in milliseconds, and how much it saves.
    pub(crate) fn usual(&self, work: u64) -> Option<(u64, u64)> {
        self.history.usual(work)
    }

    /// The failed runs of these, also those of an earlier session.
    pub(crate) fn failed_among(&self, parts: &[Part]) -> Vec<JobId> {
        let of = parts.iter().flat_map(|part| match part {
            Part::Batch(id) => self.history.failed_of(&self.key(*id)),
            Part::One(job) => {
                let failed = self.history.find(&job.0).is_some_and(Past::failed);
                failed.then(|| job.clone()).into_iter().collect()
            }
        });
        of.collect()
    }

    /// Keeps what a failed run needs to run again, now and after a restart.
    fn keep_for_again(&self, job: JobId, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        cx.spawn(async move |this, cx| {
            let id = job.clone();
            let keep = cx
                .background_executor()
                .spawn(async move { engine.keep_run(&id) });
            match keep.await {
                Ok(Some(again)) => {
                    this.update(cx, |panel, cx| {
                        panel.history.set_again(&job, again);
                        panel.write_soon(cx);
                        cx.notify();
                    })
                    .ok();
                }
                Ok(None) => {}
                Err(e) => tracing::warn!("a failed run cannot be kept to run again: {e}"),
            }
        })
        .detach();
    }

    /// The Outputs panel groups its files by the run that made them.
    fn tell_outputs(&self, cx: &mut Context<Self>) {
        let runs = self.history.items().to_vec();
        self.outputs.update(cx, |o, cx| o.learn_runs(runs, cx));
    }

    /// Writes the history a moment from now, on another thread.
    fn write_soon(&mut self, cx: &mut Context<Self>) {
        if std::mem::replace(&mut self.write_due, true) {
            return;
        }
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(jobs_queue::WRITE_AFTER)
                .await;
            let state = this.update(cx, |panel, _| {
                panel.write_due = false;
                panel.history.unwritten()
            });
            if let Ok(Some(state)) = state {
                let write = async move { state.write() };
                cx.background_executor().spawn(write).await;
            }
        })
        .detach();
    }

    /// Graft quits: the runs that wait or go end now, as cancelled, but for those that are kept for the next start. The
    /// history is written before the window goes.
    pub(crate) fn close(&mut self, cx: &mut Context<Self>) {
        let bridge = self.bridge.read(cx);
        let (board, engine) = (bridge.board(), bridge.engine());
        let ends = |run: &&JobRun| engine.is_none_or(|e| e.kept_open(&run.id).is_none());
        let mut dropped: Vec<(Past, bool)> = Vec::new();
        let mut batches: Vec<Batch> = Vec::new();
        for run in board.live_jobs().filter(ends) {
            let mut past = Past::of(run, &[], self.session, |path| {
                self.title_of(&run.id, path, cx).to_string()
            });
            past = self.in_its_batch(past, run);
            past.end_as_cancelled();
            let state = run.batch.and_then(|tag| board.batch(tag.id));
            if let Some(state) = state {
                let key = self.key(state.id);
                let at = match batches.iter().position(|b| b.key == key) {
                    Some(at) => at,
                    None => {
                        batches.push(self.batch_of(state, cx));
                        batches.len() - 1
                    }
                };
                batches[at].tally.cancelled += 1;
            }
            dropped.push((past, run.started.is_some()));
        }
        for batch in batches {
            self.history.put_batch(batch);
        }
        for (past, started) in dropped {
            // A run that never started is one of its batch's count; the batch needs one run to be listed.
            let key = past.batch.as_ref().map(|b| &b.key);
            let listed = |p: &Arc<Past>| p.batch.as_ref().map(|b| &b.key) == key;
            if started || key.is_none() || !self.history.items().iter().any(listed) {
                self.history.record(past);
            } else {
                self.history.stopped(&JobId(past.id));
            }
        }
        if let Some(state) = self.history.unwritten() {
            state.write();
        }
    }

    /// The queue ran dry: what it came to is said until somebody opens it.
    pub(crate) fn summarize(&mut self, done: &Drained, cx: &mut Context<Self>) {
        self.history.summarize(done);
        self.write_soon(cx);
        cx.notify();
    }

    pub(crate) fn summary(&self) -> Option<&Summary> {
        self.history.summary()
    }

    /// What the queue came to was seen: the status bar says it no longer.
    pub(crate) fn summary_seen(&mut self, cx: &mut Context<Self>) {
        if self.history.summary_seen().is_some() {
            cx.notify();
        }
    }

    /// The summary in the status bar was clicked: the run it is about shows, a failed one first.
    pub(crate) fn open_summary(&mut self, cx: &mut Context<Self>) {
        if let Some(id) = self.history.summary_seen().and_then(|s| s.show) {
            self.select(JobId(id), cx);
        }
        self.write_soon(cx);
        cx.notify();
    }

    /// Selects a run, from elsewhere in the app.
    pub(crate) fn show(&mut self, job: JobId, cx: &mut Context<Self>) {
        self.select(job, cx);
    }

    /// How these runs ended, also in an earlier session.
    pub(crate) fn ends_of(&self, jobs: &[String]) -> Tally {
        self.history.ends_of(jobs)
    }

    /// What these failed runs need to run again, those that kept it, with the workflow's name.
    pub(crate) fn kept(&self, jobs: &[JobId]) -> (String, Vec<KeptRun>) {
        let runs: Vec<&Past> = jobs
            .iter()
            .filter_map(|j| self.history.find(&j.0))
            .collect();
        let title = runs.first().map(|p| p.title.clone());
        let kept = runs.iter().filter_map(|p| p.again.clone());
        (title.unwrap_or_default(), kept.collect())
    }

    /// Cancelled runs were queued again: they are not of the past any more.
    pub(crate) fn came_back(&mut self, jobs: &[JobId], cx: &mut Context<Self>) {
        self.history.remove(jobs);
        self.batches_changed(cx);
        cx.notify();
    }

    /// Opens the workflow of a job as a new tab, or says there is none to open.
    pub(super) fn open_workflow(&self, job: &JobId, cx: &mut Context<Self>) {
        let outputs = self.history.find(&job.0).map(|p| p.outputs.clone());
        let engine = self.bridge.read(cx).engine().cloned();
        let canvas = self.canvas.clone();
        if !jobs_queue::recall(
            &canvas,
            engine.as_ref(),
            job,
            &outputs.unwrap_or_default(),
            cx,
        ) {
            canvas.update(cx, |c, cx| {
                c.notice("That run kept no workflow to open.");
                cx.notify();
            });
        }
    }

    pub(super) fn title_of(&self, job: &JobId, path: &str, cx: &App) -> SharedString {
        self.canvas
            .read(cx)
            .job_node_title(job, path)
            .unwrap_or_else(|| path.to_owned().into())
    }

    /// Pans to the node (and to the workflow its job runs, when that is another tab).
    pub(super) fn reveal(&self, job: &JobId, path: &str, cx: &mut Context<Self>) {
        self.canvas
            .update(cx, |c, cx| c.reveal_job_node(job, path, cx));
    }

    /// The small picture of a result file; it is read when it is first asked for.
    pub(super) fn thumb(
        &mut self,
        path: &Path,
        cx: &mut Context<Self>,
    ) -> Option<Arc<RenderImage>> {
        if self.gone.contains(path) {
            return None;
        }
        self.asks += 1;
        if let Some((asked, thumb)) = self.thumbs.get_mut(path) {
            *asked = self.asks;
            return thumb.clone();
        }
        if self.thumbs.len() >= KEEP_THUMBS {
            self.drop_old_thumbs(cx);
        }
        self.thumbs.insert(path.to_owned(), (self.asks, None));
        let path = path.to_owned();
        cx.spawn(async move |this, cx| {
            let file = path.clone();
            let read = async move { crate::viewer::thumb_of(file) };
            let image = cx.background_executor().spawn(read).await;
            this.update(cx, |panel, cx| {
                // One that made room meanwhile is read again when it is next asked for.
                if let Some((_, thumb)) = panel.thumbs.get_mut(&path) {
                    *thumb = image;
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
        None
    }

    /// Makes room for more small pictures: the ones off screen that were asked for longest ago go.
    fn drop_old_thumbs(&mut self, cx: &mut Context<Self>) {
        let off = self
            .thumbs
            .iter()
            .filter(|(_, (asked, _))| *asked <= self.drawn.0);
        let mut off: Vec<(u64, PathBuf)> = off
            .map(|(path, (asked, _))| (*asked, path.clone()))
            .collect();
        off.sort_unstable();
        let going = self.thumbs.len().saturating_sub(KEEP_THUMBS * 3 / 4);
        for (_, path) in off.into_iter().take(going) {
            if let Some((_, Some(image))) = self.thumbs.remove(&path) {
                cx.drop_image(image, None);
            }
        }
    }

    // ---- what is listed, and what is selected --------------------------------------------------

    /// Sorts the jobs into the three stages.
    fn arrange(&mut self, cx: &App) {
        let bridge = self.bridge.read(cx);
        let board = bridge.board();
        let queued = jobs_queue::waiting(bridge.engine());
        let runs = |j: &&JobRun| j.status == JobStatus::Running;
        // The engine reads the workflow of a job before its turn and does not list it meanwhile: with nothing
        // else running it starts now, else it is the next.
        let idle = bridge.engine().is_some() && !board.live_jobs().any(|j| runs(&j));
        let places: HashSet<&JobId> = queued.iter().collect();
        let (now, later): (Vec<&JobRun>, Vec<&JobRun>) = board
            .live_jobs()
            .partition(|j| runs(j) || (idle && !places.contains(&j.id)));
        self.running = now.iter().map(|j| j.id.clone()).collect();
        self.going = stages::running_groups(&now);
        let running: HashSet<&JobId> = self.running.iter().collect();
        let unlisted = later
            .iter()
            .map(|j| &j.id)
            .filter(|id| !places.contains(id));
        let listed = queued.iter().filter(|id| !running.contains(id));
        let order: Vec<JobId> = unlisted.chain(listed).cloned().collect();
        self.waiting = stages::waiting_groups(&order, |id| Some(board.job(id)?.batch?.id));
        let (now, zone) = (jobs_queue::now(), jiff::tz::TimeZone::system());
        let day = |at| jobs_queue::day(at, now, &zone);
        // The panel is drawn many times between two finished runs, and thousands of them take a while to sort. The
        // quarter of an hour is for "Today", which ends at midnight.
        let key = (self.history.changes(), self.failed_only, now / 900);
        if self.past.0 != Some(key) {
            let past = stages::lines(0, 0, self.history.items(), self.failed_only, day);
            self.past = (Some(key), past);
        }
        let nothing: &[Past] = &[];
        self.lines = stages::lines(self.waiting.len(), bridge.cancelled(), nothing, false, day);
        self.lines.extend_from_slice(&self.past.1);
        let lines = std::mem::take(&mut self.lines);
        self.lines = stages::unfolded(lines, |line| !self.is_open(line));
        let gone = |h: &Line| match h {
            Line::Running => self.running.is_empty(),
            h => !self.lines.contains(h),
        };
        if self.heading.as_ref().is_some_and(gone) {
            self.heading = None;
        }
    }

    fn is_open(&self, line: &Line) -> bool {
        (line.fold()).is_none_or(|key| self.folds.is_open(&key, true))
    }

    fn fold(&mut self, line: &Line, open: bool, cx: &mut Context<Self>) {
        if let Some(key) = line.fold() {
            self.folds.set(&key, open);
            self.heading = Some(line.clone());
            cx.notify();
        }
    }

    /// Right and Left: into a heading and out to it, as in every tree.
    fn turn(&mut self, key: &str, cx: &mut Context<Self>) {
        let Some(heading) = self.heading.clone() else {
            if key == "left" {
                let current = self.current();
                let on = |line: &Line| {
                    current
                        .as_ref()
                        .is_some_and(|id| self.jobs_of(line).contains(id))
                };
                let at = self.lines.iter().position(on);
                let running = current.is_some_and(|id| self.running.contains(&id));
                let to = match at {
                    Some(at) => {
                        stages::heading_of(&self.lines, at).map(|at| self.lines[at].clone())
                    }
                    None => running.then_some(Line::Running),
                };
                self.to_heading(to, cx);
            }
            return;
        };
        match rows::turn(key, Some(self.is_open(&heading))) {
            Some(rows::Turn::Open) => self.fold(&heading, true, cx),
            Some(rows::Turn::Close) => self.fold(&heading, false, cx),
            Some(rows::Turn::In) => self.step(true, cx),
            Some(rows::Turn::Out) => {
                let at = self.lines.iter().position(|l| *l == heading);
                let to = at.and_then(|at| stages::heading_of(&self.lines, at));
                self.to_heading(to.map(|at| self.lines[at].clone()), cx)
            }
            None => {}
        }
    }

    fn to_heading(&mut self, to: Option<Line>, cx: &mut Context<Self>) {
        let Some(to) = to else { return };
        if let Some(at) = self.lines.iter().position(|l| *l == to) {
            self.scroll.scroll_to_item(at, ScrollStrategy::Nearest);
        }
        self.heading = Some(to);
        cx.notify();
    }

    /// A heading: a press folds it.
    fn stage(
        &self,
        line: Line,
        text: impl Into<SharedString>,
        cx: &Context<Self>,
    ) -> Stateful<Div> {
        let open = self.is_open(&line);
        let level = line.level();
        let ink = match level {
            0 => ColorRole::Foreground,
            _ => ColorRole::Faint,
        };
        let id = SharedString::from(line.fold().unwrap_or_default());
        let (text, selector) = (text.into(), id.clone());
        let heading = rows::fold_heading(id, text.clone(), open, 0).aria_level(level + 1);
        rows::ringed(heading, self.heading.as_ref() == Some(&line))
            .debug_selector(move || selector.to_string())
            .aria_label(text)
            .h(px_size(Size::ListRow))
            .text_color(theme::color(ink))
            .on_click(cx.listener(move |this, _, window, cx| {
                window.focus(&this.focus, cx);
                this.fold(&line, !open, cx)
            }))
    }

    /// The job the details are about.
    pub(super) fn current(&self) -> Option<JobId> {
        let listed = |id: &JobId| {
            self.running.contains(id)
                || self.waiting.iter().flatten().any(|j| j == id)
                || self.history.find(&id.0).is_some()
        };
        let chosen = self.selected.clone().filter(listed);
        chosen
            .or_else(|| self.running.first().cloned())
            .or_else(|| self.history.items().first().map(|p| JobId(p.id.clone())))
            .or_else(|| self.waiting.first()?.first().cloned())
    }

    pub(super) fn select(&mut self, id: JobId, cx: &mut Context<Self>) {
        // Opening the run the summary is about, or one of its batch, is looking at it.
        let batch = |id: &str| self.history.find(id).and_then(|p| p.batch.as_ref());
        let said = self.history.summary().and_then(|s| s.show.as_deref());
        let looked = said.is_some_and(|s| {
            s == id.0 || batch(s).is_some_and(|b| batch(&id.0).is_some_and(|o| o.key == b.key))
        });
        if looked {
            self.history.summary_seen();
            self.write_soon(cx);
        }
        self.selected = Some(id);
        self.heading = None;
        self.reading = true;
        cx.notify();
    }

    /// The jobs a line of the list stands for.
    fn jobs_of(&self, line: &Line) -> Vec<JobId> {
        match line {
            Line::Waiting(at) => self.waiting.get(*at).cloned().unwrap_or_default(),
            Line::Past(runs) => {
                let id = |&i: &usize| Some(JobId(self.history.items().get(i)?.id.clone()));
                runs.iter().filter_map(id).collect()
            }
            _ => Vec::new(),
        }
    }

    /// The job a click on a line opens: a batch's failed run before its others.
    fn opens(&self, line: &Line) -> Option<JobId> {
        match line {
            Line::Past(runs) => {
                let at = stages::first_to_open(self.history.items(), runs)?;
                Some(JobId(self.history.items()[at].id.clone()))
            }
            line => self.jobs_of(line).into_iter().next(),
        }
    }

    /// Up and Down: the job before or after the selected one. A closed heading is a stop too, to open it from.
    fn step(&mut self, down: bool, cx: &mut Context<Self>) {
        let over = (!self.running.is_empty()).then_some((Vec::new(), Some(Line::Running), None));
        let cards = self.going.iter().map(|jobs| (jobs.clone(), None, None));
        let cards = cards.filter(|_| self.is_open(&Line::Running));
        let listed = self.lines.iter().enumerate().map(|(i, line)| {
            let heading = line.fold().is_some().then(|| line.clone());
            (self.jobs_of(line), heading, Some(i))
        });
        let stops: Vec<(Vec<JobId>, Option<Line>, Option<usize>)> = (over.into_iter())
            .chain(cards)
            .chain(listed)
            .filter(|(jobs, heading, _)| match heading {
                // The heading the keys are at stays one, to go on from.
                Some(h) => self.heading.as_ref() == Some(h) || !self.is_open(h),
                None => !jobs.is_empty(),
            })
            .collect();
        let now = self.current();
        let at = match &self.heading {
            Some(h) => stops
                .iter()
                .position(|(_, heading, _)| heading.as_ref() == Some(h)),
            None => now.and_then(|id| stops.iter().position(|(jobs, ..)| jobs.contains(&id))),
        };
        let next = match at {
            Some(at) if down => (at + 1).min(stops.len() - 1),
            Some(at) => at.saturating_sub(1),
            None => 0,
        };
        let Some((jobs, heading, line)) = stops.get(next) else {
            return;
        };
        self.heading = heading.clone();
        if heading.is_none() {
            self.selected = match line {
                Some(line) => self.opens(&self.lines[*line]),
                None => jobs.first().cloned(),
            };
        }
        if let Some(line) = line {
            self.scroll.scroll_to_item(*line, ScrollStrategy::Nearest);
        }
        cx.notify();
    }

    /// Enter: the details in a narrow panel, then (and in a wide one) the workflow of a finished job.
    fn enter(&mut self, cx: &mut Context<Self>) {
        if let Some(heading) = self.heading.clone() {
            return self.fold(&heading, !self.is_open(&heading), cx);
        }
        if self.narrow() && !self.reading {
            self.reading = true;
        } else if let Some(id) = self.current()
            && self.history.find(&id.0).is_some()
        {
            self.open_workflow(&id, cx);
        }
        cx.notify();
    }

    pub(super) fn narrow(&self) -> bool {
        self.width.get() < px_size(Size::QueueWide)
    }
}

/// The look of a state: a shape and a colour.
pub(super) fn mark(status: &str) -> (Icon, ColorRole) {
    match status {
        "succeeded" => (Icon::Check, ColorRole::Muted),
        "failed" => (Icon::ErrorCircle, ColorRole::Error),
        "cancelled" => (Icon::Stop, ColorRole::Muted),
        "running" => (Icon::Play, ColorRole::AccentHover),
        _ => (Icon::Clock, ColorRole::Muted),
    }
}

pub(super) fn muted(text: impl Into<SharedString>) -> Div {
    div()
        .flex_none()
        .whitespace_nowrap()
        .type_role(TypeRole::Value)
        .text_color(theme::color(ColorRole::Muted))
        .child(text.into())
}

/// "3 of 10", or "run 3" for Run Until Cancelled: beside the workflow's name, and never cut off.
pub(super) fn place(batch: &PastBatch) -> String {
    let tag = BatchTag {
        id: 0,
        index: batch.index,
        total: batch.total,
    };
    tag.progress()
}

/// How the runs of a batch ended, as marks with numbers; a kind without runs is left out.
pub(super) fn tally_marks(tally: Tally) -> Div {
    let of = |count: u32, status: &str| {
        let (glyph, ink) = mark(status);
        (count > 0).then(|| {
            div()
                .flex_none()
                .flex()
                .items_center()
                .gap(px_space(Space::Xxs))
                .child(icon(glyph, Size::IconSmall, ink))
                .child(muted(count.to_string()).text_color(theme::color(ink)))
        })
    };
    div()
        .flex_none()
        .flex()
        .items_center()
        .gap(px_space(Space::S))
        .children(of(tally.ok, "succeeded"))
        .children(of(tally.failed, "failed"))
        .children(of(tally.cancelled, "cancelled"))
}

/// The words of a batch that goes: "123 of 300 done", "2 failed", the time so far and a rough time left.
pub(crate) fn progress_words(now: &Progress) -> Vec<String> {
    let done = now.tally.ok;
    let mut words = vec![match now.total {
        Some(total) => format!("{done} of {total} done"),
        None => format!("{done} done"),
    }];
    if now.tally.failed > 0 {
        words.push(format!("{} failed", now.tally.failed));
    }
    if now.tally.cancelled > 0 {
        words.push(format!("{} cancelled", now.tally.cancelled));
    }
    words.extend(now.elapsed_ms.map(|ms| format!("{} so far", span(ms))));
    words.extend(now.left_ms.map(crate::run_widget::left));
    words
}

/// A result file as a small square: its picture, else `glyph`.
pub(super) fn picture(image: Option<Arc<RenderImage>>, glyph: Icon, ink: ColorRole) -> Div {
    let face = div()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .overflow_hidden()
        .rounded(px_radius(Radius::Small))
        .bg(theme::color(ColorRole::SurfaceSunken));
    match image {
        Some(image) => face.child(img(image).size_full().object_fit(ObjectFit::Cover)),
        None => face.child(icon(glyph, Size::IconSmall, ink)),
    }
}

impl QueuePanel {
    /// The running jobs of one entry: a job alone, or the runs of a batch that go now under the batch's own line.
    fn running_card(&self, jobs: &[JobId], cx: &Context<Self>) -> Option<Stateful<Div>> {
        let id = jobs.first()?;
        let board = self.bridge.read(cx).board();
        let job = board.job(id);
        let title = job
            .map(|j| j.title.as_str())
            .filter(|t| !t.is_empty())
            .unwrap_or("Workflow")
            .to_owned();
        let tag = job.and_then(|j| j.batch);
        let batch = tag.and_then(|tag| Some((tag, board.progress(tag.id)?)));
        let now = job.and_then(JobRun::running);
        let text = match &now {
            Some(r) => running_text(r, &self.title_of(id, &r.node, cx)),
            None => "Starting".to_owned(),
        };
        let text = match (tag, jobs.len()) {
            (None, _) => text,
            (Some(tag), 1) => format!("Run {} · {text}", tag.index),
            (Some(tag), n) => format!("{n} runs at once · run {} · {text}", tag.index),
        };
        let step = now.as_ref().filter(|r| r.total > 0);
        let step = step.map_or(0.0, |r| r.step as f32 / r.total as f32);
        let done = match &batch {
            Some((_, p)) if p.total.is_some() => p.fraction(),
            _ => step,
        };
        let left = now.and_then(|r| r.eta_ms);
        let ran = job.and_then(JobRun::elapsed_ms).map(duration_text);
        let selected = self.current().is_some_and(|id| jobs.contains(&id));
        let fill = if selected {
            theme::hsla(graft_tokens::selection_wash())
        } else {
            theme::color(ColorRole::SurfaceRaised)
        };
        let button = |id: String, label: &'static str, action: Box<dyn Action>| {
            text_button(id, label, false, true).on_click(move |_, window, cx| {
                cx.stop_propagation();
                window.dispatch_action(action.boxed_clone(), cx)
            })
        };
        let stopping = job.is_some_and(|j| j.stopping);
        let one = (jobs.len() == 1 && !stopping).then(|| {
            let label = if batch.is_some() { "Stop Run" } else { "Stop" };
            let action = actions::CancelJobs {
                jobs: vec![id.clone()],
            };
            button(format!("cancel-{}", id.0), label, Box::new(action))
        });
        let all = batch.as_ref().filter(|(_, p)| !p.stopping).map(|(tag, _)| {
            let action = actions::CancelBatch { batch: tag.id };
            let id = format!("cancel-batch-{}", tag.id);
            button(id, "Stop Batch", Box::new(action))
        });
        let line = || div().flex().items_center().gap(px_space(Space::S));
        let small = |text: String| rows::name(text).text_color(theme::color(ColorRole::Muted));
        let progress = batch.as_ref().map(|(_, p)| progress_words(p).join(" · "));
        let given = (jobs.len() == 1).then(|| self.given_to(id, cx)).flatten();
        let open = id.clone();
        Some(
            div()
                .id(SharedString::from(format!("running-{}", id.0)))
                .role(Role::TreeItem)
                .aria_level(2)
                .w_full()
                .flex_none()
                .flex()
                .flex_col()
                .gap(px_space(Space::Xs))
                .px(rows::inset())
                .py(px_space(Space::S))
                .border_l_2()
                .border_color(theme::color(ColorRole::Accent))
                .bg(fill)
                .cursor_pointer()
                .child(
                    // In a narrow panel the buttons go under the name.
                    line()
                        .flex_wrap()
                        .child(
                            line()
                                .flex_1()
                                .min_w(px_size(Size::NodeMinWidth))
                                .child(icon(Icon::Play, Size::Icon, ColorRole::AccentHover))
                                .child(rows::name(title).type_role(TypeRole::Title)),
                        )
                        .children(stopping.then(|| muted("Stopping…")))
                        .children(one)
                        .children(all),
                )
                .children(progress.map(small))
                .children(given.map(small))
                .child(line().child(small(text)).children(match left {
                    Some(ms) => Some(muted(format!("~{} left", duration_text(ms)))),
                    None => ran.map(muted),
                }))
                .child(progress_bar(done, ColorRole::AccentHover))
                .on_click(cx.listener(move |this, _, _, cx| this.select(open.clone(), cx))),
        )
    }

    /// One line of the list; all are as tall as each other, so a long history draws only what shows.
    fn line(&mut self, at: usize, current: Option<&JobId>, cx: &mut Context<Self>) -> AnyElement {
        let Some(line) = self.lines.get(at).cloned() else {
            return div().into_any_element();
        };
        let jobs = self.jobs_of(&line);
        let selected = self.heading.is_none() && current.is_some_and(|id| jobs.contains(id));
        let level = line.level();
        let opens = self.opens(&line);
        let row = |id: String| {
            rows::tree_item(rows::row(SharedString::from(id), selected), level, None)
                .aria_selected(selected)
                .h(px_size(Size::ListRow))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(id) = opens.clone() {
                        this.select(id, cx)
                    }
                }))
        };
        let line = match line {
            Line::Running => div().into_any_element(),
            Line::UpNext => {
                let runs = self.waiting.iter().map(Vec::len).sum::<usize>();
                self.stage(Line::UpNext, format!("Up next ({runs})"), cx)
                    .into_any_element()
            }
            Line::Waiting(at) => {
                let row = row(format!("waiting-{}", jobs[0].0));
                self.waiting_row(row, at, &jobs, cx).into_any_element()
            }
            Line::Cancelled(count) => self.cancelled_row(count, cx).into_any_element(),
            Line::History => self.history_heading(cx).into_any_element(),
            Line::Day(day) => self
                .stage(Line::Day(day.clone()), day, cx)
                .into_any_element(),
            Line::Past(runs) => {
                let row = row(format!("past-{}", jobs[0].0));
                self.past_row(row, &runs, cx).into_any_element()
            }
            Line::NoHistory => rows::heading("No run failed.")
                .h(px_size(Size::ListRow))
                .type_role(TypeRole::Ui)
                .into_any_element(),
        };
        rows::inside(level, line).into_any_element()
    }

    /// A waiting job with its place in the queue, and the buttons that move and remove it.
    fn waiting_row(
        &self,
        row: Stateful<Div>,
        at: usize,
        jobs: &[JobId],
        cx: &Context<Self>,
    ) -> Stateful<Div> {
        let board = self.bridge.read(cx).board();
        let job = board.job(&jobs[0]);
        let title = job
            .map(|j| j.title.as_str())
            .filter(|t| !t.is_empty())
            .unwrap_or("Workflow");
        let runs = match (job.and_then(|j| j.batch), jobs.len()) {
            (Some(tag), 1) => Some(tag.progress()),
            (_, 1) => None,
            (_, runs) => Some(jobs_queue::runs_text(runs)),
        };
        let title = title.to_owned();
        let shift = |button: Stateful<Div>, to: usize| {
            button.on_click(cx.listener(move |this, _, _, cx| {
                cx.stop_propagation();
                let engine = this.bridge.read(cx).engine().cloned();
                let order = stages::with_move(&this.waiting, at, to);
                jobs_queue::run_first(engine.as_ref(), &order);
                cx.notify();
            }))
        };
        let arrow = |glyph: Icon, label: &'static str| {
            by_keyboard(icon_button((label, at), glyph, false, true))
                .aria_label(label)
                .tooltip(move |window, cx| popup::tooltip(label, window, cx))
        };
        let (gone, count) = (jobs.to_vec(), jobs.len());
        row.child(
            div()
                .flex_none()
                .size(px_size(Size::StatusButton))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px_radius(Radius::Small))
                .border_1()
                .border_color(theme::color(ColorRole::BorderHover))
                .type_role(TypeRole::Value)
                .text_color(theme::color(ColorRole::Muted))
                .child(format!("{}", at + 1)),
        )
        .child(rows::name(title))
        .children(runs.map(muted))
        .children((at > 1).then(|| {
            let next = text_button(("Run next", at), "Run next", false, true);
            shift(next, 0)
        }))
        .children((at > 0).then(|| shift(arrow(Icon::CaretUp, "Up"), at - 1)))
        .children(
            (at + 1 < self.waiting.len()).then(|| shift(arrow(Icon::CaretDown, "Down"), at + 1)),
        )
        .child(
            by_keyboard(icon_button(("Remove", at), Icon::Close, false, true))
                .aria_label("Remove")
                .tooltip(move |window, cx| {
                    let text = match count {
                        1 => "Remove from the queue".to_owned(),
                        n => format!("Remove these {n} runs from the queue"),
                    };
                    popup::tooltip(text, window, cx)
                })
                .on_click(cx.listener(move |_, _, window, cx| {
                    cx.stop_propagation();
                    let jobs = gone.clone();
                    window.dispatch_action(Box::new(actions::CancelJobs { jobs }), cx);
                    cx.notify();
                })),
        )
    }

    /// Stopped runs that can come back.
    fn cancelled_row(&self, count: usize, cx: &App) -> Div {
        rows::heading(format!("{} stopped", jobs_queue::runs_text(count)))
            .h(px_size(Size::ListRow))
            .type_role(TypeRole::Ui)
            .justify_between()
            .child(bring_back("queue-bring-back", self.bridge.read(cx)))
    }

    /// Clear: asks before the finished runs go.
    fn ask_clear(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let me = cx.entity();
        let panel = me.downgrade();
        dialog::confirm_about(&me, window, cx, move |this, _| {
            let runs = this.history.items().len();
            let ask = match runs {
                0 => return None,
                n => format!("Remove {} from the history?", jobs_queue::runs_text(n)),
            };
            let panel = panel.clone();
            let ask = Ask::danger(ask, "Remove").text(
                "Their times, errors and logs go for good. The files they saved stay, and so do runs that wait or go.",
            );
            Some(ask.does(move |_, cx| {
                panel
                    .update(cx, |this, cx| {
                        this.history.clear();
                        this.write_soon(cx);
                        cx.notify();
                    })
                    .ok();
            }))
        });
    }

    /// "History" with its filter and Clear.
    fn history_heading(&self, cx: &Context<Self>) -> Stateful<Div> {
        let filter = |label: &'static str, failed: bool| {
            text_button(label, label, self.failed_only == failed, true).on_click(cx.listener(
                move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.failed_only = failed;
                    cx.notify();
                },
            ))
        };
        self.stage(Line::History, "History", cx)
            .child(filter("All", false))
            .child(filter("Failed", true))
            .child(
                text_button("Clear", "Clear…", false, true).on_click(cx.listener(
                    |this, _, window, cx| {
                        cx.stop_propagation();
                        this.ask_clear(window, cx);
                    },
                )),
            )
    }

    /// A finished job or batch: its picture, how it ended, how long it took and the time of day. A batch says how
    /// all its runs ended, whatever the filter shows.
    fn past_row(
        &mut self,
        row: Stateful<Div>,
        runs: &[usize],
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let items = self.history.items();
        let of: Vec<Arc<Past>> = runs.iter().filter_map(|&i| items.get(i).cloned()).collect();
        let Some(newest) = of.first() else { return row };
        let batch = newest.batch.as_ref().map(|b| self.history.batch(&b.key));
        let time = jobs_queue::clock(newest.finished);
        let file = of.iter().find_map(|p| p.files().next()).cloned();
        let image = file.and_then(|file| self.thumb(&file, cx));
        let row = row
            .child(picture(image, Icon::List, ColorRole::Faint).size(px_size(Size::StatusButton)))
            .child(rows::name(newest.title.clone()));
        let row = match batch {
            Some(batch) => {
                let stopped = self.stopped_at(&batch, cx);
                let words = batch_words(&batch, stopped.as_deref());
                let clean = batch.tally.failed + batch.tally.cancelled == 0;
                row.tooltip(move |window, cx| popup::tooltip(words.clone(), window, cx))
                    .child(muted(
                        stopped.unwrap_or_else(|| jobs_queue::runs_text(batch.count())),
                    ))
                    .child(tally_marks(batch.tally))
                    .children(batch.ms.filter(|_| clean).map(|ms| muted(span(ms))))
            }
            None => {
                let outcome = match newest.status.as_str() {
                    "failed" => "Failed".to_owned(),
                    "cancelled" => "Cancelled".to_owned(),
                    _ => duration_text(newest.ms.unwrap_or(0)),
                };
                let (glyph, ink) = mark(&newest.status);
                let words = if newest.failed() {
                    ink
                } else {
                    ColorRole::Muted
                };
                row.child(icon(glyph, Size::IconSmall, ink))
                    .child(muted(outcome).text_color(theme::color(words)))
            }
        };
        row.child(muted(time).text_color(theme::color(ColorRole::Faint)))
    }

    /// The running jobs over the list of the others. In a low panel the whole column scrolls.
    fn list(&mut self, cx: &mut Context<Self>) -> Stateful<Div> {
        let mut list = div()
            .id("queue-list")
            .role(Role::Tree)
            .aria_label("Runs")
            .size_full()
            .overflow_y_scroll()
            .flex()
            .flex_col();
        if let Some(pause) = self.bridge.read(cx).queue_pause() {
            list = list.child(paused_note(pause));
        }
        if !self.running.is_empty() {
            list = list.child(self.stage(Line::Running, "Running", cx));
            let open = self.is_open(&Line::Running);
            for jobs in self.going.iter().filter(|_| open) {
                let card = self.running_card(jobs, cx);
                list = list.children(card.map(|card| rows::inside(1, card)));
            }
        }
        let lines = uniform_list(
            "queue-lines",
            self.lines.len(),
            cx.processor(|this, range: std::ops::Range<usize>, _, cx| {
                let current = this.current();
                range
                    .map(|at| this.line(at, current.as_ref(), cx))
                    .collect::<Vec<_>>()
            }),
        )
        .track_scroll(&self.scroll)
        .size_full();
        list.child(
            div()
                .flex_1()
                .min_h(px_size(Size::QueueLinesMin))
                .child(lines),
        )
    }
}

/// Why nothing starts, said to the person at the window; the engine's own sentence is for agents and the command line too.
pub(crate) fn pause_words(pause: &graft_engine::QueuePause) -> String {
    use graft_engine::PauseReason::{Agent, DiskSpace, Fault, User};
    if let Some(fault) = crate::repair::of(pause) {
        return crate::repair::words(fault);
    }
    let who = match pause.reason {
        User => "You paused the queue.",
        Agent => "An agent paused the queue.",
        DiskSpace | Fault => return pause.message.clone(),
    };
    format!("{who} No new run starts until you press Resume.")
}

/// Why nothing starts, above the list.
fn paused_note(pause: &graft_engine::QueuePause) -> Div {
    let short = pause.reason == graft_engine::PauseReason::DiskSpace;
    let (glyph, id, label) = match short {
        true => (Icon::Warning, "paused-storage", "Storage settings…"),
        // Agents cannot end a pause of the person: this and the Run widget are where it ends.
        false => (Icon::Pause, "queue-resume", "Resume"),
    };
    let fault = crate::repair::of(pause);
    let glyph = if fault.is_some() {
        Icon::Warning
    } else {
        glyph
    };
    let other = |id, label, kind, action: Box<dyn Action>| {
        button(id, label, kind, true)
            .on_click(move |_, window, cx| window.dispatch_action(action.boxed_clone(), cx))
    };
    let python = fault.is_some_and(|f| f.worker.is_some());
    let repair = python.then(|| {
        let action = Box::new(actions::RepairPython);
        other("queue-repair", "Repair", ButtonKind::Primary, action)
    });
    let details = fault.map(|f| {
        let job = f.job.clone();
        let action = Box::new(actions::ShowRun { job });
        other("queue-fault", "Show Details", ButtonKind::Secondary, action)
    });
    let way_on = button(id, label, ButtonKind::Secondary, true).on_click(move |_, window, cx| {
        let action: Box<dyn Action> = match short {
            true => Box::new(actions::ShowPreferences {
                page: crate::prefs::Page::Storage,
            }),
            false => Box::new(actions::ResumeQueue),
        };
        window.dispatch_action(action, cx)
    });
    div()
        .debug_selector(|| "queue-paused".into())
        .flex_none()
        .m(rows::inset())
        .p(px_space(Space::S))
        .flex()
        .gap(px_space(Space::S))
        .rounded(px_radius(Radius::Small))
        .border_1()
        .border_color(theme::color(ColorRole::Border))
        .bg(theme::color(ColorRole::SurfaceSunken))
        .child(icon(glyph, Size::Icon, ColorRole::Foreground))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .items_start()
                .gap(px_space(Space::S))
                .child(pause_words(pause))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px_space(Space::S))
                        .children(repair)
                        .child(way_on)
                        .children(details),
                ),
        )
}

/// "300 runs: 100 done, 67 failed, 133 cancelled, in 1 h 12 min", or "Stopped at 3 of 12: 2 done, in 20 s".
pub(super) fn batch_words(batch: &Batch, stopped: Option<&str>) -> String {
    let runs = stopped.map_or_else(|| jobs_queue::runs_text(batch.count()), str::to_owned);
    let ended = jobs_queue::tally_text(batch.tally);
    let took = batch.ms.map(|ms| format!(", in {}", span(ms)));
    format!("{runs}: {ended}{}", took.unwrap_or_default())
}

/// Tab reaches an icon button too.
pub(super) fn by_keyboard(button: Stateful<Div>) -> Stateful<Div> {
    button
        .tab_index(0)
        .border_1()
        .border_color(gpui_kit::transparent_black())
        .focus_visible(|s| s.border_color(theme::color(ColorRole::Accent)))
}

/// "Bring Back 379 Runs", or "Resume 8 Runs" of those the Run widget offers to resume: one name for one thing.
pub(crate) fn back_words(count: usize, held: bool) -> String {
    let what = if held { "Resume" } else { "Bring Back" };
    match count {
        0 => format!("{what} Stopped Runs"),
        n => format!(
            "{what} {}",
            crate::display::title(&jobs_queue::runs_text(n))
        ),
    }
}

/// Queues what was stopped or cancelled last once more.
pub(crate) fn bring_back(id: &'static str, bridge: &EngineBridge) -> Stateful<Div> {
    let label = back_words(bridge.cancelled(), bridge.cancelled_held());
    text_button(id, label, false, true).on_click(|_, window, cx| {
        cx.stop_propagation();
        window.dispatch_action(Box::new(actions::BringBackRuns), cx)
    })
}

impl Render for QueuePanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.drawn = (self.drawn.1, self.asks);
        self.arrange(cx);
        let (width, view) = (self.width.clone(), cx.entity_id());
        // The layout follows the panel's own width: when it changed, draw once more with the new one.
        let measure = canvas(
            move |bounds, window, _| {
                if width.replace(bounds.size.width) != bounds.size.width {
                    window.on_next_frame(move |_, cx| cx.notify(view));
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0();
        let root = rows::body(&self.focus)
            .id(PanelKind::Queue.name())
            .relative()
            .key_context(ctx::QUEUE)
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                match event.keystroke.key.as_str() {
                    _ if event.keystroke.modifiers.modified() => return,
                    // Enter on one of the panel's buttons presses that button.
                    "enter" if !this.focus.is_focused(window) => return,
                    "up" => this.step(false, cx),
                    "down" => this.step(true, cx),
                    "enter" => this.enter(cx),
                    key @ ("left" | "right") if this.focus.is_focused(window) => this.turn(key, cx),
                    _ => return,
                }
                cx.stop_propagation();
            }))
            .child(measure);
        if self.running.is_empty() && self.lines.is_empty() {
            return root.child(message(
                Icon::Clock,
                "No jobs yet. Run a workflow with Ctrl+Enter.",
                ColorRole::Faint,
            ));
        }
        if self.narrow() {
            return match self.reading {
                true => root.child(self.details(cx)),
                false => root.child(self.list(cx)),
            };
        }
        let (list, details) = (self.list(cx), self.details(cx));
        root.child(
            h_resizable("queue-split")
                .with_state(&self.split)
                .child(
                    resizable_panel()
                        .size(px_size(Size::QueueListWidth))
                        .size_range(px_size(Size::QueueListMin)..Pixels::MAX)
                        .child(list),
                )
                .child(
                    resizable_panel()
                        .size_range(px_size(Size::PanelMinWidth)..Pixels::MAX)
                        .child(details),
                ),
        )
    }
}

impl Focusable for QueuePanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for QueuePanel {
    fn panel_name(&self) -> &'static str {
        PanelKind::Queue.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for QueuePanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(PanelKind::Queue.title().into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Queue.title()
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "queue_tests.rs"]
mod tests;
