//! The node hover card: what the node is (title, category, type, description), what the last run
//! did with it (state, timings, cache hits) and every issue in full. It appears after the pointer
//! rests on a node's title or body for a moment, beside the node, and never while a gesture, a
//! menu or a text field is active.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_engine::NodeRunState;
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};

use super::gesture::Gesture;
use super::geometry;
use super::labels::plural;
use super::runinfo::{NodeRun, duration_text};
use super::view::CanvasView;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// Marks a dwell key as a wire (a node's key is its index).
const LINK: u64 = 1 << 32;
/// Marks a dwell key as an input socket with no value or link (`node << 16 | input` below it).
const MISSING: u64 = 1 << 33;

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
            .or(self.missing_socket().map(|(n, i)| MISSING | u64::from(n) << 16 | u64::from(i)))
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

    /// The input socket under the pointer when it is a required input with no value or link.
    fn missing_socket(&self) -> Option<(u32, u16)> {
        let s = self.hover.socket.filter(|s| s.side == super::model::Side::Input)?;
        let graph = self.shared.graph.borrow();
        let row = graph.nodes.get(s.node as usize)?.inputs.get(s.index as usize)?;
        (row.missing && graph.input_link(s.node, s.index).is_none()).then_some((s.node, s.index))
    }

    /// The card of a missing input: what it lacks and when that matters.
    fn missing_card_element(&self) -> Option<AnyElement> {
        let (key, since) = self.dwell?;
        let (node, input) = self.missing_socket()?;
        if since.elapsed() < tk::timing::HOVER_CARD_DELAY || key != MISSING | u64::from(node) << 16 | u64::from(input) {
            return None;
        }
        let canvas = self.shared.bounds.get()?;
        let graph = self.shared.graph.borrow();
        let n = &graph.nodes[node as usize];
        let row = &n.inputs[input as usize];
        let message = n.issues.iter().find(|i| i.port.as_ref() == Some(&row.port.name)).map_or_else(|| format!("{} is not connected", row.port.label), |i| i.message.to_string());
        let body = div()
            .flex()
            .flex_col()
            .gap(px_space(Space::Xxs))
            .child(div().type_role(TypeRole::Ui).child(message))
            .child(div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(format!("Needed to run {}.", n.title)));
        Some(popup("missing-card", self.pointer, canvas, body))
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

    pub(super) fn hover_card_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let card = self.node_card_element(cx);
        if card.is_none() {
            self.card_hot.set(false);
            self.card_rect.set(None);
        }
        card
    }

    fn node_card_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if let Some(w) = self.card_link() {
            return self.link_card_element(w);
        }
        if let Some(card) = self.missing_card_element() {
            return Some(card);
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
        let low = y > canvas.origin.y + canvas.size.height / 2.0;
        let run = self.node_run(&node.id);
        let (inputs, linked) = (node.inputs.iter().filter(|r| r.port.adds().is_none()).count(), node.inputs.iter().filter(|r| r.linked).count());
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
            // A node that reports run info shows that instead of its description, so the info stays on the card.
            .children((!node.summary.is_empty() && !run.as_ref().is_some_and(|r| r.info.is_some())).then(|| div().type_role(TypeRole::Ui).text_color(theme::color(ColorRole::Muted)).child(node.summary.clone())))
            .children(node.inputs.iter().filter_map(folder_row))
            .child(run_section(run.as_ref()))
            .children(run.as_ref().and_then(|r| r.info.as_ref()).and_then(info_section))
            .children(node.issues.iter().enumerate().map(|(n, issue)| issue_block(ix, n, issue, cx)))
            .child(
                div()
                    .type_role(TypeRole::UiSmall)
                    .text_color(theme::color(ColorRole::Faint))
                    .child(format!("{}, {linked} linked, {}", plural(inputs, "input"), plural(node.outputs.len(), "output"))),
            );
        Some(
            div()
                .id("hover-card")
                .absolute()
                .left(x - canvas.origin.x)
                // Low in the canvas the card grows upwards from the node's bottom edge, so a tall card
                // (a node that reports run info) is not cut off by the dock.
                .when(!low, |d| d.top(y - canvas.origin.y))
                .when(low, |d| d.bottom((canvas.bottom() - r.bottom().min(canvas.bottom())).max(Pixels::ZERO)))
                .w(width)
                .max_h(canvas.size.height)
                .overflow_hidden()
                .p(px_space(Space::M))
                .rounded(px_radius(Radius::Medium))
                .border_1()
                .border_color(theme::color(ColorRole::BorderHover))
                .bg(theme::color(ColorRole::SurfaceRaised))
                .elevation(Elevation::Popup)
                .text_color(theme::color(ColorRole::Foreground))
                .occlude()
                // The pointer may travel onto the card to press its buttons (Download, Locate, Install).
                .on_hover({
                    let hot = self.card_hot.clone();
                    move |over, _, _| hot.set(*over)
                })
                .child(body)
                .child({
                    let rect = self.card_rect.clone();
                    gpui_kit::canvas(move |bounds, _, _| rect.set(Some(bounds)), |_, _, _, _| {}).absolute().inset_0()
                })
                .into_any_element(),
        )
    }
}

/// A label and a value in words (the Ui face).
fn row(name: &str, value: String, ink: ColorRole) -> Div {
    div()
        .flex()
        .justify_between()
        .gap(px_space(Space::S))
        .type_role(TypeRole::Ui)
        .child(div().flex_none().text_color(theme::color(ColorRole::Muted)).child(name.to_owned()))
        .child(div().min_w_0().text_color(theme::color(ink)).child(value))
}

/// A label and a number (the mono face is for numbers only).
fn num_row(name: &str, value: String, ink: ColorRole) -> Div {
    div()
        .flex()
        .justify_between()
        .gap(px_space(Space::S))
        .type_role(TypeRole::Ui)
        .child(div().flex_none().text_color(theme::color(ColorRole::Muted)).child(name.to_owned()))
        .child(div().text_color(theme::color(ink)).type_role(TypeRole::Value).child(value))
}

/// The folder of the file or model an input names (the card shows only the file's name).
fn folder_row(input: &super::model::InputRow) -> Option<Div> {
    use super::model::{Value, WidgetKind};
    if let (Some(WidgetKind::Folder { usual }), Value::Text(path), false) = (&input.widget, &input.value, input.linked) {
        return Some(row(&input.port.label, if path.is_empty() { usual } else { path }.to_string(), ColorRole::Muted));
    }
    let (Some(WidgetKind::File { .. } | WidgetKind::Model { .. }), Value::Text(path), false) = (&input.widget, &input.value, input.linked) else { return None };
    let (folder, _) = path.rsplit_once(['/', '\\'])?;
    Some(row(&input.port.label, format!("{folder}/"), ColorRole::Muted))
}

/// A label with a list of model names, one per line: file names without their folder, cut to the card.
fn list_row(name: &str, items: &[&str], ink: ColorRole) -> Div {
    let names: Vec<String> = items.iter().map(|i| i.rsplit('/').next().unwrap_or(i).to_owned()).collect();
    div()
        .flex()
        .justify_between()
        .gap(px_space(Space::S))
        .type_role(TypeRole::Ui)
        .child(div().flex_none().text_color(theme::color(ColorRole::Muted)).child(name.to_owned()))
        .child(
            div()
                .min_w_0()
                .flex()
                .flex_col()
                .items_end()
                .text_color(theme::color(ink))
                .children(if names.is_empty() { vec!["nothing".to_owned()] } else { names }.into_iter().map(|n| div().max_w_full().truncate().child(n))),
        )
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
        Some(NodeRunState::Running { step, total, activity }) => (crate::runs::running_words(*step, *total, activity), ColorRole::Accent),
        Some(NodeRunState::Done { ms }) => (format!("done in {}", duration_text(*ms)), ColorRole::Ok),
        // The message itself is the issue line below ("Failed: ..."), wrapped to the card.
        Some(NodeRunState::Failed { .. }) => ("failed".to_owned(), ColorRole::Error),
        Some(NodeRunState::Skipped) => ("skipped".to_owned(), ColorRole::Faint),
        Some(NodeRunState::Cancelled) => ("cancelled".to_owned(), ColorRole::Warn),
        None => ("not run yet".to_owned(), ColorRole::Faint),
    };
    let mut section = section.child(row("Run", state, ink));
    if run.runs > 0 || run.cache_hits > 0 {
        let times = if run.runs == 1 { "once".to_owned() } else { format!("{} times", run.runs) };
        section = section.child(row("Executed", format!("{times}, {} total", duration_text(run.total_ms)), ColorRole::Foreground));
        section = section.child(num_row("Cache hits", run.cache_hits.to_string(), ColorRole::Foreground));
    }
    section
}

/// What a memory node reported: Free VRAM's freed and remaining VRAM, Unload model's unloaded models.
fn info_section(info: &serde_json::Value) -> Option<Div> {
    let gib = |v: Option<u64>| v.map(|b| format!("{:.1} GB", b as f64 / 1e9));
    let bytes = |key: &str| info.get(key).and_then(serde_json::Value::as_u64);
    let section = div().flex().flex_col().gap(px_space(Space::Xxs)).pt(px_space(Space::Xs));
    match info.get("kind")?.as_str()? {
        "free_vram" => {
            let mode = match info.get("mode").and_then(serde_json::Value::as_str) {
                Some("unload") => "unload completely",
                Some("trim") => "trim to a target",
                _ => "offload to RAM",
            };
            let moved: Vec<&str> = info.get("moved").and_then(serde_json::Value::as_array).map(|a| a.iter().filter_map(serde_json::Value::as_str).collect()).unwrap_or_default();
            let free = match (gib(bytes("vram_free_bytes")), gib(bytes("vram_total_bytes"))) {
                (Some(f), Some(t)) => format!("{f} of {t}"),
                (Some(f), None) => f,
                _ => "unknown".to_owned(),
            };
            Some(
                section
                    .child(row("Free VRAM", mode.to_owned(), ColorRole::Foreground))
                    .child(num_row("Freed", gib(bytes("freed_bytes")).unwrap_or_default(), ColorRole::Ok))
                    .child(num_row("VRAM free after", free, ColorRole::Foreground))
                    .child(list_row("Moved", &moved, ColorRole::Muted)),
            )
        }
        "unload_model" => {
            let done: Vec<&str> = info.get("unloaded").and_then(serde_json::Value::as_array).map(|a| a.iter().filter_map(serde_json::Value::as_str).collect()).unwrap_or_default();
            Some(
                section
                    .child(list_row("Unloaded", &done, ColorRole::Foreground))
                    .child(num_row("VRAM free after", gib(bytes("vram_free_bytes")).unwrap_or_default(), ColorRole::Foreground)),
            )
        }
        _ => None,
    }
}

/// An issue with the actions it offers: its one-click fix, Download or Locate for a model that is not installed, Install
/// for a node of a plugin that is not installed.
fn issue_block(ix: u32, n: usize, issue: &super::model::Issue, cx: &mut Context<CanvasView>) -> Div {
    use super::controls::RowAct;
    use super::model::IssueKind;
    let key = |k: u64| ElementId::NamedInteger("card-issue".into(), (u64::from(ix) << 16) | ((n as u64) << 4) | k);
    let button = |id: ElementId, text: SharedString, primary: bool| {
        let (fill, ink) = if primary { (ColorRole::Accent, ColorRole::OnAccent) } else { (ColorRole::Field, ColorRole::Foreground) };
        div().id(id).h(px_size(Size::Control)).flex_none().flex().items_center().px(px_space(Space::S)).rounded(px_radius(Radius::Small)).bg(theme::color(fill)).text_color(theme::color(ink)).cursor_pointer().type_role(TypeRole::UiSmall).child(text)
    };
    let mut actions = div().flex().gap(px_space(Space::Xs)).pt(px_space(Space::Xxs));
    let mut any = false;
    if let Some((label, _)) = &issue.fix {
        any = true;
        actions = actions.child(button(key(0), label.clone(), true).on_click(cx.listener(move |this, _, _, cx| this.apply_fix(ix, n, cx))));
    }
    if issue.kind == IssueKind::Unavailable {
        if issue.download.is_some() {
            any = true;
            actions = actions.child(button(key(1), "Download…".into(), true).on_click(cx.listener(move |this, _, window, cx| this.row_act(RowAct::Download(ix, n), window, cx))));
        }
        if issue.locate.is_some() {
            any = true;
            actions = actions.child(button(key(2), "Locate…".into(), issue.download.is_none()).on_click(cx.listener(move |this, _, window, cx| this.row_act(RowAct::Locate(ix, n), window, cx))));
        }
        if issue.install {
            any = true;
            actions = actions.child(button(key(3), "Install plugin…".into(), true).on_click(cx.listener(|_, _, _, cx| cx.emit(super::events::CanvasEvent::InstallPlugins))));
        }
    }
    if issue.kind == IssueKind::Runtime && crate::panels::PanelKind::Assistant.enabled() {
        any = true;
        actions = actions.child(button(key(4), "Ask the Assistant".into(), false).on_click(cx.listener(move |this, _, window, cx| this.ask_assistant_about(ix, window, cx))));
    }
    div().flex().flex_col().child(issue_line(issue)).children(any.then_some(actions))
}

/// One issue in full: a run failure with "Failed:", a missing input calmly.
fn issue_line(issue: &super::model::Issue) -> Div {
    use super::model::IssueKind;
    let (glyph, ink) = match issue.kind {
        IssueKind::Missing | IssueKind::Unavailable => (Icon::Info, ColorRole::Muted),
        _ if issue.error => (Icon::ErrorCircle, ColorRole::Error),
        _ => (Icon::Warning, ColorRole::Warn),
    };
    let text = match issue.kind {
        IssueKind::Runtime => format!("Failed: {}", issue.message),
        _ => issue.message.to_string(),
    };
    div()
        .flex()
        .gap(px_space(Space::Xs))
        .type_role(TypeRole::Ui)
        .child(icon(glyph, Size::IconSmall, ink).mt(px_space(Space::Xxs)))
        .child(div().flex_1().min_w_0().flex().flex_col().child(text))
}

/// A small card beside the pointer (the wire and missing-input cards).
fn popup(id: &'static str, at: Point<Pixels>, canvas: Bounds<Pixels>, body: Div) -> AnyElement {
    let x = (at.x + px_space(Space::L)).min(canvas.right() - px_size(Size::TooltipMaxWidth)).max(canvas.origin.x);
    div()
        .id(id)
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
        .into_any_element()
}
