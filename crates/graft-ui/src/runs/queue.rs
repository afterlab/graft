//! The Queue panel in three stages: the jobs running now (tall, with the node, its step, the time left and
//! Cancel), the jobs up next (numbered, to move or remove), and the history by day. A job is in one stage only
//! and a batch is one row in each. The selected job's details show beside the list, or over it in a narrow
//! panel (`details`); Up, Down and Enter work like a click.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::component::resizable::{ResizableState, h_resizable, resizable_panel};
use gpui_kit::*;
use graft_engine::{JobId, JobStatus, RunEvent};
use graft_tokens::{ColorRole, Radius, Size, Space, TypeRole};

use super::board::{BatchTag, JobRun};
use super::stages::{self, Line};
use super::status::running_text;
use crate::actions::{self, ctx};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::canvas::{CanvasView, duration_text};
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::panels::PanelKind;
use crate::queue::{self as jobs_queue, History, Past, PastBatch};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};
use crate::viewer::OutputsPanel;
use crate::widgets::{message, progress_bar, text_button};
use crate::{popup, rows};

/// Thumbnails kept before the next one clears the store.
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
    failed_only: bool,
    /// Finished jobs, also of earlier sessions.
    pub(super) history: History,
    /// When this panel was made: tells the batches of two sessions apart in the history.
    pub(super) session: u64,
    /// What the list shows, from the last draw.
    pub(super) running: Vec<JobId>,
    waiting: Vec<Vec<JobId>>,
    lines: Vec<Line>,
    scroll: UniformListScrollHandle,
    split: Entity<ResizableState>,
    /// The panel's width, from the last paint.
    width: Rc<Cell<Pixels>>,
    /// Small pictures of result files; none while one is read and for a file without one.
    thumbs: HashMap<PathBuf, Option<Arc<RenderImage>>>,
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
        let watch = cx.observe(&bridge, |_, _, cx| cx.notify());
        let events = cx.subscribe(&bridge, |this, bridge, event: &BridgeEvent, cx| {
            this.keep_finished(&bridge, event, cx)
        });
        let data_dir = bridge.read(cx).engine().map(|e| e.config.data_dir.clone());
        Self {
            history: History::load(data_dir.as_deref()),
            _events: events,
            focus: cx.focus_handle(),
            bridge,
            canvas,
            outputs,
            selected: None,
            reading: false,
            failed_only: false,
            session: jobs_queue::now(),
            running: Vec::new(),
            waiting: Vec::new(),
            lines: Vec::new(),
            scroll: UniformListScrollHandle::new(),
            split: cx.new(|_| ResizableState::default()),
            width: Rc::new(Cell::new(Pixels::ZERO)),
            thumbs: HashMap::new(),
            gone: HashSet::new(),
            _watch: watch,
        }
    }

    /// Writes a job that just finished into the history file.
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
        let Some(run) = board.job(job) else { return };
        // A job taken out of the queue never ran: it only leaves the list.
        if run.status == JobStatus::Cancelled && run.started.is_none() {
            return;
        }
        let past = Past::of(run, outputs, self.session, |path| {
            self.title_of(job, path, cx).to_string()
        });
        for run in board.jobs().filter(|j| !j.live()) {
            if let Some(tag) = run.batch {
                self.history.tag(&run.id, PastBatch::new(tag, self.session));
            }
        }
        self.history.record(past);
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
        if let Some(thumb) = self.thumbs.get(path) {
            return thumb.clone();
        }
        if self.thumbs.len() >= KEEP_THUMBS {
            for image in self.thumbs.drain().filter_map(|(_, image)| image) {
                cx.drop_image(image, None);
            }
        }
        self.thumbs.insert(path.to_owned(), None);
        let path = path.to_owned();
        cx.spawn(async move |this, cx| {
            let file = path.clone();
            let read = async move { crate::viewer::thumb_of(file) };
            let image = cx.background_executor().spawn(read).await;
            this.update(cx, |panel, cx| {
                panel.thumbs.insert(path, image);
                cx.notify();
            })
            .ok();
        })
        .detach();
        None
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
        let idle = bridge.engine().is_some() && !board.jobs().any(|j| runs(&j));
        let mut live: Vec<&JobRun> = board.jobs().filter(|j| j.live()).collect();
        live.reverse();
        let (now, later): (Vec<&JobRun>, Vec<&JobRun>) = live
            .into_iter()
            .partition(|j| runs(j) || (idle && !queued.contains(&j.id)));
        self.running = now.iter().map(|j| j.id.clone()).collect();
        let unlisted = later
            .iter()
            .map(|j| &j.id)
            .filter(|id| !queued.contains(id));
        let listed = queued.iter().filter(|id| !self.running.contains(id));
        let order: Vec<JobId> = unlisted.chain(listed).cloned().collect();
        self.waiting = stages::waiting_groups(&order, |id| Some(board.job(id)?.batch?.id));
        let (now, zone) = (jobs_queue::now(), jiff::tz::TimeZone::system());
        self.lines = stages::lines(
            self.waiting.len(),
            self.history.items(),
            self.failed_only,
            |at| jobs_queue::day(at, now, &zone),
        );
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
        self.selected = Some(id);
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

    /// Up and Down: the row before or after the selected one.
    fn step(&mut self, down: bool, cx: &mut Context<Self>) {
        let running = self.running.iter().map(|id| (vec![id.clone()], None));
        let listed = self.lines.iter().enumerate();
        let listed = listed.map(|(i, line)| (self.jobs_of(line), Some(i)));
        let stops: Vec<(Vec<JobId>, Option<usize>)> = running
            .chain(listed)
            .filter(|(jobs, _)| !jobs.is_empty())
            .collect();
        let now = self.current();
        let at = now.and_then(|id| stops.iter().position(|(jobs, _)| jobs.contains(&id)));
        let next = match at {
            Some(at) if down => (at + 1).min(stops.len() - 1),
            Some(at) => at.saturating_sub(1),
            None => 0,
        };
        let Some((jobs, line)) = stops.get(next) else {
            return;
        };
        self.selected = match line {
            Some(line) => self.opens(&self.lines[*line]),
            None => jobs.first().cloned(),
        };
        if let Some(line) = line {
            self.scroll.scroll_to_item(*line, ScrollStrategy::Nearest);
        }
        cx.notify();
    }

    /// Enter: the details in a narrow panel, then (and in a wide one) the workflow of a finished job.
    fn enter(&mut self, cx: &mut Context<Self>) {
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

/// "portrait: 3 of 10", or "portrait: run 3" for Run Until Cancelled.
pub(super) fn batch_title(title: &str, batch: Option<&PastBatch>) -> String {
    match batch {
        Some(b) => {
            let tag = BatchTag {
                id: 0,
                index: b.index,
                total: b.total,
            };
            format!("{title}: {}", tag.progress())
        }
        None => title.to_owned(),
    }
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
    /// A running job: what runs, the node with its step, the time left, the progress and Cancel.
    fn running_card(&self, id: &JobId, cx: &Context<Self>) -> Stateful<Div> {
        let board = self.bridge.read(cx).board();
        let job = board.job(id);
        let title = job
            .map(|j| j.title.as_str())
            .filter(|t| !t.is_empty())
            .unwrap_or("Workflow");
        let batch = job.and_then(|j| j.batch);
        let title = match batch {
            Some(tag) => format!("{title}: {}", tag.progress()),
            None => title.to_owned(),
        };
        let now = job.and_then(JobRun::running);
        let text = match &now {
            Some(r) => running_text(r, &self.title_of(id, &r.node, cx)),
            None => "Starting".to_owned(),
        };
        let done = now
            .as_ref()
            .filter(|r| r.total > 0)
            .map_or(0.0, |r| r.step as f32 / r.total as f32);
        let left = now.and_then(|r| r.eta_ms);
        let ran = job.and_then(JobRun::elapsed_ms).map(duration_text);
        let selected = self.current().as_ref() == Some(id);
        let fill = if selected {
            theme::hsla(graft_tokens::selection_wash())
        } else {
            theme::color(ColorRole::SurfaceRaised)
        };
        let open = id.clone();
        div()
            .id(SharedString::from(format!("running-{}", id.0)))
            .role(Role::ListItem)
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
                div()
                    .flex()
                    .items_center()
                    .gap(px_space(Space::S))
                    .child(icon(Icon::Play, Size::Icon, ColorRole::AccentHover))
                    .child(rows::name(title).type_role(TypeRole::Title))
                    .child(
                        text_button(format!("cancel-{}", id.0), "Cancel", false, true).on_click(
                            |_, window, cx| {
                                cx.stop_propagation();
                                window.dispatch_action(Box::new(actions::CancelRun), cx)
                            },
                        ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px_space(Space::S))
                    .child(rows::name(text).text_color(theme::color(ColorRole::Muted)))
                    .children(match left {
                        Some(ms) => Some(muted(format!("~{} left", duration_text(ms)))),
                        None => ran.map(muted),
                    }),
            )
            .child(progress_bar(done, ColorRole::AccentHover))
            .on_click(cx.listener(move |this, _, _, cx| this.select(open.clone(), cx)))
    }

    /// One line of the list; all are as tall as each other, so a long history draws only what shows.
    fn line(&mut self, at: usize, current: Option<&JobId>, cx: &mut Context<Self>) -> AnyElement {
        let Some(line) = self.lines.get(at).cloned() else {
            return div().into_any_element();
        };
        let jobs = self.jobs_of(&line);
        let selected = current.is_some_and(|id| jobs.contains(id));
        let opens = self.opens(&line);
        let row = |id: String| {
            rows::row(SharedString::from(id), selected)
                .h(px_size(Size::ListRow))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if let Some(id) = opens.clone() {
                        this.select(id, cx)
                    }
                }))
        };
        match line {
            Line::UpNext => {
                let runs = self.waiting.iter().map(Vec::len).sum::<usize>();
                stage_heading(format!("Up next ({runs})")).into_any_element()
            }
            Line::Waiting(at) => {
                let row = row(format!("waiting-{}", jobs[0].0));
                self.waiting_row(row, at, &jobs, cx).into_any_element()
            }
            Line::History => self.history_heading(cx).into_any_element(),
            Line::Day(day) => rows::heading(day)
                .h(px_size(Size::ListRow))
                .text_color(theme::color(ColorRole::Faint))
                .into_any_element(),
            Line::Past(runs) => {
                let row = row(format!("past-{}", jobs[0].0));
                self.past_row(row, &runs, cx).into_any_element()
            }
            Line::NoHistory => rows::heading("No run failed.")
                .h(px_size(Size::ListRow))
                .type_role(TypeRole::Ui)
                .into_any_element(),
        }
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
        let title = match (job.and_then(|j| j.batch), jobs.len()) {
            (Some(tag), 1) => format!("{title}: {}", tag.progress()),
            (_, 1) => title.to_owned(),
            (_, runs) => format!("{title}: {runs} runs"),
        };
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
            icon_button((label, at), glyph, false, true)
                .aria_label(label)
                .tooltip(move |window, cx| popup::tooltip(label, window, cx))
        };
        let gone = jobs.to_vec();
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
        .children((at > 1).then(|| {
            let next = text_button(("Run next", at), "Run next", false, true);
            shift(next, 0)
        }))
        .children((at > 0).then(|| shift(arrow(Icon::CaretUp, "Up"), at - 1)))
        .children(
            (at + 1 < self.waiting.len()).then(|| shift(arrow(Icon::CaretDown, "Down"), at + 1)),
        )
        .child(
            icon_button(("Remove", at), Icon::Close, false, true)
                .aria_label("Remove")
                .tooltip(|window, cx| popup::tooltip("Remove from the queue", window, cx))
                .on_click(cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    let engine = this.bridge.read(cx).engine().cloned();
                    for id in &gone {
                        jobs_queue::remove_job(engine.as_ref(), id);
                    }
                    cx.notify();
                })),
        )
    }

    /// "History" with its filter and Clear.
    fn history_heading(&self, cx: &Context<Self>) -> Div {
        let filter = |label: &'static str, failed: bool| {
            text_button(label, label, self.failed_only == failed, true).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.failed_only = failed;
                    cx.notify();
                },
            ))
        };
        stage_heading("History")
            .gap(px_space(Space::Xxs))
            .child(div().flex_1())
            .child(filter("All", false))
            .child(filter("Failed", true))
            .child(
                text_button("Clear", "Clear", false, true).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.history.clear();
                        cx.notify();
                    },
                )),
            )
    }

    /// A finished job or batch: its picture, how it ended, how long it took and the time of day.
    fn past_row(
        &mut self,
        row: Stateful<Div>,
        runs: &[usize],
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let items = self.history.items();
        let of: Vec<&Past> = runs.iter().filter_map(|&i| items.get(i)).collect();
        let Some(newest) = of.first() else { return row };
        let failed = of.iter().filter(|p| p.failed()).count();
        let status = match failed {
            0 => newest.status.clone(),
            _ => "failed".to_owned(),
        };
        // The furthest run that ended: a batch stopped at run 2 of 10 keeps saying "2 of 10".
        let furthest = of.iter().filter_map(|p| p.batch.as_ref());
        let title = batch_title(&newest.title, furthest.max_by_key(|b| b.index));
        let outcome = match status.as_str() {
            "failed" if of.len() > 1 => format!("{failed} failed"),
            "failed" => "Failed".to_owned(),
            "cancelled" => "Cancelled".to_owned(),
            _ => duration_text(of.iter().filter_map(|p| p.ms).sum()),
        };
        let time = jobs_queue::clock(newest.finished);
        let file = of.iter().find_map(|p| p.files().next()).cloned();
        let image = file.and_then(|file| self.thumb(&file, cx));
        let (glyph, ink) = mark(&status);
        let words = if status == "failed" {
            ink
        } else {
            ColorRole::Muted
        };
        row.child(picture(image, Icon::List, ColorRole::Faint).size(px_size(Size::StatusButton)))
            .child(rows::name(title))
            .child(icon(glyph, Size::IconSmall, ink))
            .child(muted(outcome).text_color(theme::color(words)))
            .child(muted(time).text_color(theme::color(ColorRole::Faint)))
    }

    /// The running jobs over the list of the others. In a low panel the whole column scrolls.
    fn list(&mut self, cx: &mut Context<Self>) -> Stateful<Div> {
        let mut list = div()
            .id("queue-list")
            .size_full()
            .overflow_y_scroll()
            .flex()
            .flex_col();
        if let Some(pause) = self.bridge.read(cx).queue_pause() {
            list = list.child(paused_note(&pause.message));
        }
        if !self.running.is_empty() {
            list = list.child(stage_heading("Running"));
            for id in &self.running {
                list = list.child(self.running_card(id, cx));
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

/// Why nothing starts, above the list.
fn paused_note(why: &str) -> Div {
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
        .child(icon(Icon::Warning, Size::Icon, ColorRole::Foreground))
        .child(div().flex_1().min_w_0().child(why.to_owned()))
}

/// The heading of a stage: brighter than the days under it.
fn stage_heading(text: impl Into<SharedString>) -> Div {
    rows::heading(text)
        .h(px_size(Size::ListRow))
        .text_color(theme::color(ColorRole::Foreground))
}

impl Render for QueuePanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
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
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                match event.keystroke.key.as_str() {
                    _ if event.keystroke.modifiers.modified() => return,
                    "up" => this.step(false, cx),
                    "down" => this.step(true, cx),
                    "enter" => this.enter(cx),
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
