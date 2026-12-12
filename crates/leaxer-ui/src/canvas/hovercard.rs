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

/// Marks a dwell key as a wire (a node's key is its index).
const LINK: u64 = 1 << 32;

impl CanvasView {
    /// Starts, keeps or ends the dwell timer for the node under the pointer; arms the redraw that
    /// shows the card once the delay has passed.
    pub(super) fn track_dwell(&mut self, cx: &mut Context<Self>) {
        let quiet = matches!(self.gesture, Gesture::Idle)
            && self.menu.is_none()
            && self.context.is_none()
            && self.palette.is_none()
            && self.rename.is_none();
        let target = self
            .hover
            .card
            .map(u64::from)
            .or(self.hover.link.map(|w| LINK | u64::from(w)))
            .filter(|_| quiet);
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

    fn card_node(&self) -> Option<u32> {
        let (ix, since) = self.dwell?;
        (since.elapsed() >= tk::timing::HOVER_CARD_DELAY
            && Some(ix) == self.hover.card.map(u64::from))
        .then_some(ix as u32)
    }

    /// The wire whose source card shows now (pointer rests on the wire or on the linked socket).
    fn card_link(&self) -> Option<u32> {
        let (key, since) = self.dwell?;
        let w = self.hover.link?;
        (since.elapsed() >= tk::timing::HOVER_CARD_DELAY && key == LINK | u64::from(w)).then_some(w)
    }

    fn link_card_element(&self, w: u32) -> Option<AnyElement> {
        let canvas = self.shared.bounds.get()?;
        let graph = self.shared.graph.borrow();
        let wire = graph.wires.get(w as usize)?;
        let from = &graph.nodes[wire.from.0 as usize];
        let to = &graph.nodes[wire.to.0 as usize];
        let at = self.pointer;
        let line = |name: &str, value: String| row(name, value, ColorRole::Foreground);
        let body = div()
            .flex()
            .flex_col()
            .gap(px_space(Space::Xxs))
            .child(line(
                "From",
                format!(
                    "{} · {}",
                    from.title, from.outputs[wire.from.1 as usize].label
                ),
            ))
            .child(line(
                "To",
                format!(
                    "{} · {}",
                    to.title, to.inputs[wire.to.1 as usize].port.label
                ),
            ));
        let x = (at.x + px_space(Space::L))
            .min(canvas.right() - px_size(Size::TooltipMaxWidth))
            .max(canvas.origin.x);
        Some(
            div()
                .id("link-card")
                .absolute()
                .left(x - canvas.origin.x)
                .top(at.y + px_space(Space::L) - canvas.origin.y)
                .w(px_size(Size::TooltipMaxWidth))
                .p(px_space(Space::M))
                .rounded(px_radius(Radius::Medium))
                .border_1()
                .border_color(theme::color(ColorRole::BorderHover))
                .bg(theme::color(ColorRole::SurfaceRaised))
                .elevation(Elevation::Popup)
                .text_color(theme::color(ColorRole::Foreground))
                .child(body)
                .into_any_element(),
        )
    }

    pub(super) fn hover_card_element(&self) -> Option<AnyElement> {
        if let Some(w) = self.card_link() {
            return self.link_card_element(w);
        }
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
        let run = self.node_run(&node.id);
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
            .child(run_section(run.as_ref()))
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
