//! The node hover card: what the node is (title, category, type, description), what the last run
//! did with it (state, timings, cache hits) and every issue in full. It appears after the pointer
//! rests on a node's title or body for a moment, beside the node, and never while a gesture, a
//! menu or a text field is active.

use gpui_kit::*;
use leaxer_engine::NodeRunState;
use leaxer_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};

use super::gesture::Gesture;
use super::geometry;
use super::runinfo::{NodeRun, duration_text};
use super::view::CanvasView;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

impl CanvasView {
    /// Starts, keeps or ends the dwell timer for the node under the pointer; arms the redraw that
    /// shows the card once the delay has passed.
    pub(super) fn track_dwell(&mut self, cx: &mut Context<Self>) {
        let quiet = matches!(self.gesture, Gesture::Idle) && self.menu.is_none() && self.context.is_none() && self.palette.is_none() && self.rename.is_none();
        let target = self.hover.card.filter(|_| quiet);
        match (target, self.dwell) {
            (Some(n), Some((m, _))) if n == m => {}
            (Some(n), _) => {
                self.dwell = Some((n, std::time::Instant::now()));
                cx.spawn(async move |this, cx| {
                    cx.background_executor().timer(tk::timing::HOVER_CARD_DELAY).await;
                    this.update(cx, |_, cx| cx.notify()).ok();
                })
                .detach();
            }
            (None, _) => self.dwell = None,
        }
    }

    /// An engine run event: remembered per node for the hover card.
    pub fn on_run_event(&mut self, event: &leaxer_engine::RunEvent, cx: &mut Context<Self>) {
        let failures = self.runs.failures().len();
        self.runs.apply(event);
        if matches!(event, leaxer_engine::RunEvent::JobStarted { .. }) && self.editor.scope().is_root() {
            let pending = self.pending_nodes();
            self.runs.queue(pending);
        }
        // A failure joins (or leaves) the node's issue band, which changes the node's rows.
        if self.runs.failures().len() != failures || matches!(event, leaxer_engine::RunEvent::JobFinished { error: Some(_), .. }) {
            self.refresh(cx);
        }
        cx.notify();
    }

    fn card_node(&self) -> Option<u32> {
        let (ix, since) = self.dwell?;
        (since.elapsed() >= tk::timing::HOVER_CARD_DELAY && Some(ix) == self.hover.card).then_some(ix)
    }

    pub(super) fn hover_card_element(&self) -> Option<AnyElement> {
        let ix = self.card_node()?;
        let canvas = self.shared.bounds.get()?;
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(ix as usize).filter(|n| !super::project::is_fixed(&n.id))?;
        let r = self.viewport.rect_to_screen(geometry::node_bounds(node), canvas);
        let width = px_size(Size::TooltipMaxWidth);
        let gap = px_space(Space::M);
        // Right of the node, or left of it when there is no room.
        let right = r.right() + gap;
        let x = if right + width <= canvas.right() { right } else { (r.origin.x - gap - width).max(canvas.origin.x) };
        let y = r.origin.y.max(canvas.origin.y);
        let run = self.runs.get(&node.id);
        let (inputs, linked) = (node.inputs.len(), node.inputs.iter().filter(|r| r.linked).count());
        let body = div()
            .flex()
            .flex_col()
            .gap(px_space(Space::S))
            .child(
                div()
                    .flex()
                    .items_baseline()
                    .justify_between()
                    .gap(px_space(Space::S))
                    .child(div().type_role(TypeRole::Title).child(node.title.clone()))
                    .child(div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(node.category.clone())),
            )
            .child(div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Faint)).child(node.type_id.clone()))
            .children((!node.summary.is_empty()).then(|| div().type_role(TypeRole::Ui).text_color(theme::color(ColorRole::Muted)).child(node.summary.clone())))
            .child(run_section(run))
            .children(node.issues.iter().map(issue_line))
            .child(
                div()
                    .type_role(TypeRole::UiSmall)
                    .text_color(theme::color(ColorRole::Faint))
                    .child(format!("{inputs} inputs, {linked} linked, {} outputs", node.outputs.len())),
            );
        Some(
            div()
                .id("hover-card")
                .absolute()
                .left(x - canvas.origin.x)
                .top(y - canvas.origin.y)
                .w(width)
                .p(px_space(Space::M))
                .rounded(px_radius(Radius::Medium))
                .border_1()
                .border_color(theme::color(ColorRole::BorderHover))
                .bg(theme::color(ColorRole::SurfaceRaised))
                .elevation(Elevation::Popup)
                .text_color(theme::color(ColorRole::Foreground))
                .occlude()
                .child(body)
                .into_any_element(),
        )
    }
}

fn row(name: &str, value: String, ink: ColorRole) -> Div {
    div()
        .flex()
        .justify_between()
        .gap(px_space(Space::S))
        .type_role(TypeRole::Ui)
        .child(div().text_color(theme::color(ColorRole::Muted)).child(name.to_owned()))
        .child(div().text_color(theme::color(ink)).type_role(TypeRole::Value).child(value))
}

/// State, timings and cache hits of the last runs of this node.
fn run_section(run: Option<&NodeRun>) -> Div {
    let section = div().flex().flex_col().gap(px_space(Space::Xxs)).pt(px_space(Space::Xs));
    let Some(run) = run else {
        return section.child(row("Run", "not run yet".into(), ColorRole::Faint));
    };
    let (state, ink) = match &run.state {
        Some(NodeRunState::Queued) => ("queued".to_owned(), ColorRole::Muted),
        Some(NodeRunState::Cached) => ("cached".to_owned(), ColorRole::Ok),
        Some(NodeRunState::Running { step, total, activity }) => (format!("{activity} {step}/{total}"), ColorRole::Accent),
        Some(NodeRunState::Done { ms }) => (format!("done in {}", duration_text(*ms)), ColorRole::Ok),
        Some(NodeRunState::Failed { message }) => (message.clone(), ColorRole::Error),
        Some(NodeRunState::Skipped) => ("skipped".to_owned(), ColorRole::Faint),
        None => ("not run yet".to_owned(), ColorRole::Faint),
    };
    let mut section = section.child(row("Run", state, ink));
    if run.runs > 0 || run.cache_hits > 0 {
        section = section.child(row("Executed", format!("{} times, {} total", run.runs, duration_text(run.total_ms)), ColorRole::Foreground));
        section = section.child(row("Cache hits", run.cache_hits.to_string(), ColorRole::Foreground));
    }
    section
}

fn issue_line(issue: &super::model::Issue) -> Div {
    let (glyph, ink) = if issue.error { (Icon::ErrorCircle, ColorRole::Error) } else { (Icon::Warning, ColorRole::Warn) };
    div()
        .flex()
        .gap(px_space(Space::Xs))
        .type_role(TypeRole::Ui)
        .child(icon(glyph, Size::IconSmall, ink).mt(px_space(Space::Xxs)))
        .child(div().flex_1().min_w_0().child(issue.message.clone()))
}
