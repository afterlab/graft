//! The Queue panel: the node running now with its step, a progress bar, ETA and Cancel, then the
//! jobs newest first, each with its status and (for the open one) a per-node timeline. Clicking a
//! node's name pans the canvas to it.

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::*;
use graft_engine::{JobId, JobStatus, NodeRunState};
use graft_tokens::activity::{self as act, ActivityPhase};
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::board::{JobRun, NodeEntry, RunBoard};
use super::status::running_text;
use crate::actions::{self, ctx};
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasView, duration_text};
use crate::icons::{Icon, icon};
use crate::panels::PanelKind;
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

pub struct QueuePanel {
    focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    canvas: Entity<CanvasView>,
    /// The job whose timeline shows (the newest until one is clicked).
    open: Option<JobId>,
    _watch: Subscription,
}

impl EventEmitter<PanelEvent> for QueuePanel {}

impl QueuePanel {
    pub fn new(
        bridge: Entity<EngineBridge>,
        canvas: Entity<CanvasView>,
        cx: &mut Context<Self>,
    ) -> Self {
        let watch = cx.observe(&bridge, |_, _, cx| cx.notify());
        Self {
            focus: cx.focus_handle(),
            bridge,
            canvas,
            open: None,
            _watch: watch,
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

fn button(id: &'static str, label: &'static str) -> Stateful<Div> {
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

    fn job_row(&self, job: &JobRun, open: bool, cx: &Context<Self>) -> Stateful<Div> {
        let id = job.id.clone();
        let title = if job.title.is_empty() {
            "Workflow".to_owned()
        } else {
            job.title.clone()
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
            .px(px_space(Space::M))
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
        if board.jobs().next().is_none() && board.running().is_none() && board.live() == 0 {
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
        let root = root.child(self.now_card(board, cx));
        let newest = board.jobs().next().map(|j| j.id.clone());
        let open = self.open.clone().or(newest);
        for job in board.jobs() {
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
        }
        root.child(list)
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
