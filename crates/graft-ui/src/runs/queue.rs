//! The Queue panel: the node running now with its step, a progress bar, ETA and Cancel, then the
//! jobs newest first, each with its status and (for the open one) a per-node timeline. The runs of a
//! batch sit under one row ("title: 3 of 10"), newest first. Clicking a node's name pans the canvas to it.

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::*;
use graft_engine::{JobId, JobStatus, NodeRunState, QueueMove, RunEvent};
use graft_tokens::activity::{self as act, ActivityPhase};
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::board::{BatchTag, JobRun, NodeEntry, RunBoard};
use super::status::running_text;
use crate::actions::{self, ctx};
use crate::bridge::{BridgeEvent, EngineBridge};
use crate::canvas::{CanvasView, duration_text};
use crate::icons::{Icon, icon};
use crate::panels::PanelKind;
use crate::queue::{self as jobs_queue, History, Past};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

pub struct QueuePanel {
    focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    canvas: Entity<CanvasView>,
    /// The job whose timeline shows (the running one, else the newest, until one is clicked).
    open: Option<JobId>,
    /// Batches whose run rows are folded away.
    folded: std::collections::HashSet<u64>,
    /// Finished jobs kept between sessions.
    history: History,
    _watch: Subscription,
    _events: Subscription,
}

impl EventEmitter<PanelEvent> for QueuePanel {}

impl QueuePanel {
    pub fn new(
        bridge: Entity<EngineBridge>,
        canvas: Entity<CanvasView>,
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
            open: None,
            folded: Default::default(),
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
        let graft_core::EngineEvent::Run {
            run:
                RunEvent::JobFinished {
                    job,
                    status,
                    outputs,
                    error,
                },
        } = &*event.0
        else {
            return;
        };
        let board = bridge.read(cx).board();
        let run = board.job(job);
        let title = run
            .map(|j| j.title.as_str())
            .filter(|t| !t.is_empty())
            .unwrap_or("Workflow");
        let ms = run.and_then(|j| j.elapsed_ms());
        let past = Past::new(
            job,
            title,
            *status,
            ms,
            error.as_ref().map(|e| e.message.clone()),
            outputs,
        );
        self.history.record(past);
        cx.notify();
    }

    /// Opens the workflow of a job as a new tab, or says there is none to open.
    fn recall(&self, job: &JobId, cx: &mut Context<Self>) {
        let outputs = self
            .history
            .find(&job.0)
            .map(|p| p.outputs.clone())
            .unwrap_or_default();
        let engine = self.bridge.read(cx).engine().cloned();
        let canvas = self.canvas.clone();
        if !jobs_queue::recall(&canvas, engine.as_ref(), job, &outputs, cx) {
            self.bridge.update(cx, |b, cx| {
                b.note(
                    crate::bridge::Severity::Info,
                    "queue",
                    "That run kept no workflow to recall.",
                    cx,
                )
            });
        }
    }

    fn title_of(&self, job: &JobId, path: &str, cx: &App) -> SharedString {
        self.canvas
            .read(cx)
            .job_node_title(job, path)
            .unwrap_or_else(|| path.to_owned().into())
    }

    /// Pans to the node (and to the workflow its job runs, when that is another tab).
    fn reveal(&self, job: JobId, path: String, cx: &mut Context<Self>) {
        self.canvas
            .update(cx, |c, cx| c.reveal_job_node(&job, &path, cx));
    }
}

fn phase_of(state: &NodeRunState) -> ActivityPhase {
    match state {
        NodeRunState::Queued => ActivityPhase::Queued,
        NodeRunState::Cached => ActivityPhase::Cached,
        NodeRunState::Running { .. } => ActivityPhase::Running,
        NodeRunState::Done { .. } => ActivityPhase::Done,
        NodeRunState::Failed { .. } => ActivityPhase::Failed,
        NodeRunState::Cancelled => ActivityPhase::Cancelled,
        NodeRunState::Skipped => ActivityPhase::Skipped,
    }
}

fn job_phase(status: JobStatus) -> ActivityPhase {
    match status {
        JobStatus::Queued | JobStatus::Compiling => ActivityPhase::Queued,
        JobStatus::Running => ActivityPhase::Running,
        JobStatus::Succeeded => ActivityPhase::Done,
        JobStatus::Failed => ActivityPhase::Failed,
        JobStatus::Cancelled => ActivityPhase::Cancelled,
    }
}

/// A batch's state: running while a run runs, queued while runs wait, else failed, cancelled or done.
fn batch_status(runs: &[&JobRun]) -> JobStatus {
    let any = |s: &[JobStatus]| runs.iter().any(|j| s.contains(&j.status));
    if any(&[JobStatus::Running]) {
        JobStatus::Running
    } else if any(&[JobStatus::Queued, JobStatus::Compiling]) {
        JobStatus::Queued
    } else if any(&[JobStatus::Failed]) {
        JobStatus::Failed
    } else if any(&[JobStatus::Cancelled]) {
        JobStatus::Cancelled
    } else {
        JobStatus::Succeeded
    }
}

fn status_word(status: JobStatus) -> &'static str {
    match status {
        JobStatus::Queued => "queued",
        JobStatus::Compiling => "compiling",
        JobStatus::Running => "running",
        JobStatus::Succeeded => "done",
        JobStatus::Failed => "failed",
        JobStatus::Cancelled => "cancelled",
    }
}

fn state_text(state: &NodeRunState) -> String {
    match state {
        NodeRunState::Queued => "queued".into(),
        NodeRunState::Cached => "cached".into(),
        NodeRunState::Running {
            step,
            total,
            activity,
        } => crate::runs::running_words(*step, *total, activity),
        NodeRunState::Done { ms } => duration_text(*ms),
        NodeRunState::Failed { message } => message.clone(),
        NodeRunState::Skipped => "not run".into(),
        NodeRunState::Cancelled => "cancelled".into(),
    }
}

fn chip(phase: ActivityPhase) -> Div {
    let d = px_size(Size::NodeSocketDot);
    div()
        .flex_none()
        .size(d)
        .rounded(d)
        .bg(theme::color(act::phase_role(phase)))
}

fn muted(text: impl Into<SharedString>) -> Div {
    div()
        .type_role(TypeRole::Value)
        .text_color(theme::color(ColorRole::Muted))
        .child(text.into())
}

fn button(id: impl Into<ElementId>, label: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .h(px_size(Size::NodeControl))
        .flex_none()
        .flex()
        .items_center()
        .px(px_space(Space::S))
        .rounded(px_radius(Radius::Small))
        .bg(theme::color(ColorRole::Field))
        .text_color(theme::color(ColorRole::Foreground))
        .type_role(TypeRole::Ui)
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
        .child(label)
}

impl QueuePanel {
    /// The running node: name (click to pan), step, bar, ETA and Cancel.
    fn now_card(&self, board: &RunBoard, cx: &Context<Self>) -> Div {
        let card = div()
            .flex()
            .flex_col()
            .gap(px_space(Space::S))
            .p(px_space(Space::M))
            .border_b_1()
            .border_color(theme::color(ColorRole::Border));
        let Some(r) = board.running() else {
            let live = board.live();
            let text = if live > 0 {
                format!(
                    "{live} job{} waiting for the engine",
                    if live == 1 { "" } else { "s" }
                )
            } else {
                "Nothing is running.".to_owned()
            };
            return card.child(
                div()
                    .type_role(TypeRole::Ui)
                    .text_color(theme::color(ColorRole::Faint))
                    .child(text),
            );
        };
        let title = self.title_of(&r.job, &r.node, cx);
        let frac = if r.total > 0 {
            (r.step as f32 / r.total as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let accent = theme::color(act::phase_role(ActivityPhase::Running));
        let (path, job) = (r.node.clone(), r.job.clone());
        let bar = div()
            .w_full()
            .h(px_size(Size::ProgressTrack))
            .rounded(px_radius(Radius::Small))
            .bg(accent.opacity(act::PROGRESS_TRACK_ALPHA))
            .child(
                div()
                    .h_full()
                    .w(relative(frac))
                    .rounded(px_radius(Radius::Small))
                    .bg(accent),
            );
        card.child(
            div()
                .flex()
                .items_center()
                .gap(px_space(Space::S))
                .child(chip(ActivityPhase::Running))
                .child(
                    div()
                        .id("queue-now")
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .cursor_pointer()
                        .type_role(TypeRole::Title)
                        .child(running_text(&r, &title))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.reveal(job.clone(), path.clone(), cx)
                        })),
                )
                .children(
                    r.eta_ms
                        .map(|ms| muted(format!("~{} left", duration_text(ms)))),
                )
                .child(button("queue-cancel", "Cancel").on_click(|_, window, cx| {
                    window.dispatch_action(Box::new(actions::CancelRun), cx)
                })),
        )
        .child(bar)
    }

    /// A batch: "title: 3 of 10" (or "title: run 3, until cancelled"), the runs done, and its state; a click
    /// folds its run rows.
    fn batch_row(&self, runs: &[&JobRun], board: &RunBoard, cx: &Context<Self>) -> Stateful<Div> {
        let Some(tag) = runs.first().and_then(|j| j.batch) else {
            return div().id("batch-none");
        };
        let title = runs
            .iter()
            .map(|j| j.title.as_str())
            .find(|t| !t.is_empty())
            .unwrap_or("Workflow");
        // The furthest run that started: a batch stopped at run 2 of 10 keeps saying "2 of 10".
        let reached = runs
            .iter()
            .filter(|j| j.started.is_some())
            .filter_map(|j| j.batch)
            .map(|t| t.index)
            .max()
            .unwrap_or(0)
            .max(1);
        let progress = BatchTag {
            index: reached,
            ..tag
        };
        let label = match tag.total {
            Some(_) => format!("{title}: {}", progress.progress()),
            None => format!("{title}: {}, until cancelled", progress.progress()),
        };
        let done = board.batch_done(tag.id);
        let status = batch_status(runs);
        let folded = self.folded.contains(&tag.id);
        let caret = if folded {
            Icon::CaretRight
        } else {
            Icon::CaretDown
        };
        div()
            .id(SharedString::from(format!("batch-{}", tag.id)))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .h(px_size(Size::ListRow))
            .px(px_space(Space::M))
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Hover))))
            .child(icon(caret, Size::IconSmall, ColorRole::Muted))
            .child(chip(job_phase(status)))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .type_role(TypeRole::Title)
                    .child(label),
            )
            .child(muted(format!("{done} done")))
            .child(
                div()
                    .w(px_size(Size::QueueStatusColumn))
                    .type_role(TypeRole::Ui)
                    .text_color(theme::color(act::phase_role(job_phase(status))))
                    .child(status_word(status)),
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                if !this.folded.remove(&tag.id) {
                    this.folded.insert(tag.id);
                }
                cx.notify();
            }))
    }

    /// The jobs still waiting in the queue, in the order they run, each with Run next, earlier, later and Remove.
    fn waiting_rows(&self, board: &RunBoard, order: &[JobId], cx: &Context<Self>) -> Div {
        let mut col = div()
            .flex()
            .flex_col()
            .border_b_1()
            .border_color(theme::color(ColorRole::Border));
        col = col.child(
            div()
                .h(px_size(Size::ListRow))
                .px(px_space(Space::M))
                .flex()
                .items_center()
                .type_role(TypeRole::Title)
                .child(format!("Up next ({})", order.len())),
        );
        let last = order.len().saturating_sub(1);
        for (at, id) in order.iter().enumerate() {
            let title = board
                .job(id)
                .map(|j| j.title.as_str())
                .filter(|t| !t.is_empty())
                .unwrap_or("Workflow")
                .to_owned();
            let act = |label: &'static str, key: &'static str, to: Option<QueueMove>| {
                let id = id.clone();
                button(SharedString::from(format!("{key}-{}", id.0)), label).on_click(cx.listener(
                    move |this, _, _, cx| {
                        let engine = this.bridge.read(cx).engine().cloned();
                        match to {
                            Some(to) => {
                                jobs_queue::move_job(engine.as_ref(), &id, to);
                            }
                            None => jobs_queue::remove_job(engine.as_ref(), &id),
                        }
                        cx.notify();
                    },
                ))
            };
            let mut row = div()
                .flex()
                .items_center()
                .gap(px_space(Space::S))
                .h(px_size(Size::ListRow))
                .px(px_space(Space::M))
                .child(chip(ActivityPhase::Queued))
                .child(muted(format!("{}", at + 1)))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .type_role(TypeRole::Ui)
                        .child(title),
                );
            if at > 0 {
                row = row
                    .child(act("Run next", "next", Some(QueueMove::Front)))
                    .child(act("Up", "up", Some(QueueMove::Up)));
            }
            if at < last {
                row = row.child(act("Down", "down", Some(QueueMove::Down)));
            }
            col = col.child(row.child(act("Remove", "remove", None)));
        }
        col
    }

    /// Finished jobs of earlier sessions, from the history file, each with Recall.
    fn past_rows(&self, board: &RunBoard, cx: &Context<Self>) -> Div {
        let items: Vec<&Past> = self
            .history
            .items()
            .iter()
            .filter(|p| board.job(&JobId(p.id.clone())).is_none())
            .collect();
        let mut col = div().flex().flex_col();
        if items.is_empty() {
            return col;
        }
        col = col.child(
            div()
                .h(px_size(Size::ListRow))
                .px(px_space(Space::M))
                .flex()
                .items_center()
                .gap(px_space(Space::S))
                .type_role(TypeRole::Title)
                .child(div().flex_1().child("Earlier"))
                .child(
                    button("history-clear", "Clear").on_click(cx.listener(|this, _, _, cx| {
                        this.history.clear();
                        cx.notify();
                    })),
                ),
        );
        for p in items {
            let phase = match p.status.as_str() {
                "succeeded" => ActivityPhase::Done,
                "cancelled" => ActivityPhase::Cancelled,
                _ => ActivityPhase::Failed,
            };
            let id = JobId(p.id.clone());
            let time = p.ms.map(duration_text).unwrap_or_default();
            col = col.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px_space(Space::S))
                    .h(px_size(Size::ListRow))
                    .px(px_space(Space::M))
                    .child(chip(phase))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .type_role(TypeRole::Ui)
                            .child(p.title.clone()),
                    )
                    .child(muted(time))
                    .child(
                        div()
                            .w(px_size(Size::QueueStatusColumn))
                            .type_role(TypeRole::Ui)
                            .text_color(theme::color(act::phase_role(phase)))
                            .child(p.status.clone()),
                    )
                    .child(
                        button(SharedString::from(format!("recall-{}", p.id)), "Recall")
                            .on_click(cx.listener(move |this, _, _, cx| this.recall(&id, cx))),
                    ),
            );
        }
        col
    }

    /// A job's row, and its node timeline and failure when it is the open one.
    fn job_rows(
        &self,
        mut list: Stateful<Div>,
        job: &JobRun,
        open: &Option<JobId>,
        cx: &Context<Self>,
    ) -> Stateful<Div> {
        let is_open = open.as_ref() == Some(&job.id);
        list = list.child(self.job_row(job, is_open, cx));
        if is_open {
            let total = job.elapsed_ms().unwrap_or(1).max(1) as f32;
            for n in &job.nodes {
                list = list.child(self.node_row(job, n, total, cx));
            }
            if let Some(e) = &job.error {
                list = list.child(
                    div()
                        .pl(px_space(Space::Xl))
                        .pr(px_space(Space::M))
                        .py(px_space(Space::S))
                        .type_role(TypeRole::Ui)
                        .text_color(theme::color(ColorRole::Error))
                        .child(e.message.clone()),
                );
            }
        }
        list
    }

    fn job_row(&self, job: &JobRun, open: bool, cx: &Context<Self>) -> Stateful<Div> {
        let id = job.id.clone();
        // A run of a batch is "Run 3" under the batch's row.
        let title = match (job.batch, job.title.is_empty()) {
            (Some(tag), _) => format!("Run {}", tag.index),
            (None, true) => "Workflow".to_owned(),
            (None, false) => job.title.clone(),
        };
        let counts = format!("{}/{} nodes", job.done_count(), job.nodes.len());
        let time = job
            .elapsed_ms()
            .map(duration_text)
            .unwrap_or_else(|| "waiting".into());
        let caret = if open {
            Icon::CaretDown
        } else {
            Icon::CaretRight
        };
        div()
            .id(SharedString::from(format!("job-{}", job.id.0)))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .h(px_size(Size::ListRow))
            .pl(if job.batch.is_some() {
                px_space(Space::Xl)
            } else {
                px_space(Space::M)
            })
            .pr(px_space(Space::M))
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Hover))))
            .child(icon(caret, Size::IconSmall, ColorRole::Muted))
            .child(chip(job_phase(job.status)))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .type_role(TypeRole::Ui)
                    .child(title),
            )
            .child(muted(counts))
            .child(muted(time))
            .child(
                div()
                    .w(px_size(Size::QueueStatusColumn))
                    .type_role(TypeRole::Ui)
                    .text_color(theme::color(act::phase_role(job_phase(job.status))))
                    .child(status_word(job.status)),
            )
            .children((!job.live()).then(|| {
                let id = id.clone();
                button(SharedString::from(format!("recall-{}", job.id.0)), "Recall")
                    .on_click(cx.listener(move |this, _, _, cx| this.recall(&id, cx)))
            }))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.open = if this.open.as_ref() == Some(&id) {
                    None
                } else {
                    Some(id.clone())
                };
                cx.notify();
            }))
    }

    /// One node of the open job: its state, and a bar placed on the job's time line.
    fn node_row(
        &self,
        job: &JobRun,
        n: &NodeEntry,
        total_ms: f32,
        cx: &Context<Self>,
    ) -> Stateful<Div> {
        let phase = phase_of(&n.state);
        let colour = theme::color(act::phase_role(phase));
        let at = match (job.started, n.started) {
            (Some(job), Some(node)) => node.duration_since(job).as_millis() as f32 / total_ms,
            _ => 0.0,
        };
        let len =
            n.ms.map(|ms| ms as f32 / total_ms)
                .or_else(|| n.started.map(|s| s.elapsed().as_millis() as f32 / total_ms))
                .unwrap_or(0.0);
        let (at, len) = (
            at.clamp(0.0, 1.0),
            len.clamp(0.0, 1.0 - at.clamp(0.0, 1.0)).max(0.004),
        );
        let (path, job_id) = (n.node.clone(), job.id.clone());
        let bar = div()
            .flex_1()
            .h(px_size(Size::ProgressTrack))
            .rounded(px_radius(Radius::Small))
            .bg(theme::color(ColorRole::SurfaceSunken))
            .child(
                div()
                    .h_full()
                    .ml(relative(at))
                    .w(relative(len))
                    .rounded(px_radius(Radius::Small))
                    .bg(colour),
            );
        div()
            .id(SharedString::from(format!("node-{}-{}", job.id.0, n.node)))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .h(px_size(Size::PropertyRow))
            .pl(px_space(Space::Xl))
            .pr(px_space(Space::M))
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Hover))))
            .child(chip(phase))
            .child(
                div()
                    .w(px_size(Size::QueueNodeColumn))
                    .truncate()
                    .type_role(TypeRole::Ui)
                    .child(self.title_of(&job.id, &n.node, cx)),
            )
            .child(bar)
            .child(
                div()
                    .w(px_size(Size::QueueStateColumn))
                    .truncate()
                    .type_role(TypeRole::Value)
                    .text_color(colour)
                    .child(state_text(&n.state)),
            )
            .on_click(
                cx.listener(move |this, _, _, cx| this.reveal(job_id.clone(), path.clone(), cx)),
            )
    }
}

impl Render for QueuePanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bridge = self.bridge.clone();
        let board = bridge.read(cx).board();
        let root = div()
            .id(PanelKind::Queue.name())
            .key_context(ctx::QUEUE)
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(ColorRole::Surface))
            .text_color(theme::color(ColorRole::Foreground));
        let mut list = div()
            .id("queue-jobs")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col();
        // An empty queue says so once, in the middle; the running-node card comes with the first job.
        if board.jobs().next().is_none()
            && board.running().is_none()
            && board.live() == 0
            && self.history.items().is_empty()
        {
            return root.child(
                div()
                    .flex_1()
                    .flex()
                    .items_center()
                    .justify_center()
                    .type_role(TypeRole::Ui)
                    .text_color(theme::color(ColorRole::Faint))
                    .child("No jobs yet. Run a workflow with Ctrl+Enter."),
            );
        }
        let engine = bridge.read(cx).engine().cloned();
        let order = jobs_queue::waiting(engine.as_ref());
        let mut root = root.child(self.now_card(board, cx));
        if !order.is_empty() {
            root = root.child(self.waiting_rows(board, &order, cx));
        }
        let jobs: Vec<&JobRun> = board.jobs().collect();
        let running = board.running().map(|r| r.job);
        let open = self
            .open
            .clone()
            .or(running)
            .or_else(|| jobs.first().map(|j| j.id.clone()));
        let mut shown = std::collections::HashSet::new();
        for job in &jobs {
            let Some(tag) = job.batch else {
                list = self.job_rows(list, job, &open, cx);
                continue;
            };
            // A batch shows once, where its newest run is, with its runs under it, newest first.
            if !shown.insert(tag.id) {
                continue;
            }
            let mut runs: Vec<&JobRun> = jobs
                .iter()
                .copied()
                .filter(|j| j.batch.map(|t| t.id) == Some(tag.id))
                .collect();
            runs.sort_by_key(|j| std::cmp::Reverse(j.batch.map(|t| t.index)));
            list = list.child(self.batch_row(&runs, board, cx));
            if !self.folded.contains(&tag.id) {
                for run in runs {
                    list = self.job_rows(list, run, &open, cx);
                }
            }
        }
        root.child(list.child(self.past_rows(board, cx)))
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
