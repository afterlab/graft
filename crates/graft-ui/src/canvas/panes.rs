//! Canvas chrome: the breadcrumb (the graph and each open group), the notice toast and the
//! history list (the session's undo stack, one row per transaction, newest last; View > Undo History or Ctrl+H).

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_graph::Origin;
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};

use super::view::CanvasView;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

fn origin_tag(o: &Origin) -> &'static str {
    match o {
        Origin::Ui => "ui",
        Origin::Mcp { .. } => "agent",
        Origin::Cli => "cli",
        Origin::Undo | Origin::Redo | Origin::System => "system",
    }
}

/// A floating panel over the canvas; it takes the pointer, so presses on it start no gesture.
pub(super) fn panel() -> Div {
    div()
        .occlude()
        .p(px_space(Space::Xxs))
        .rounded(px_radius(Radius::Medium))
        .bg(theme::color(ColorRole::SurfaceRaised))
        .border_1()
        .border_color(theme::color(ColorRole::Border))
        .elevation(Elevation::Popup)
        .text_color(theme::color(ColorRole::Foreground))
}

/// The notice toast, centred at the bottom of its container and `bottom` above its edge (the shell shows it
/// over the start screen too). Painted deferred, above the side cards (the model downloads card in a small window),
/// below menus.
pub(crate) fn notice_toast(text: SharedString, bottom: Pixels) -> AnyElement {
    deferred(toast_body(text, bottom)).with_priority(7).into_any_element()
}

fn toast_body(text: SharedString, bottom: Pixels) -> Div {
    div()
        .absolute()
        .left_0()
        .right_0()
        .bottom(bottom)
        .px(px_space(Space::M))
        .flex()
        .justify_center()
        // A long notice (the Free VRAM report names models) wraps inside the canvas instead of running off both sides.
        .child(panel().max_w_full().px(px_space(Space::M)).py(px_space(Space::Xs)).flex().items_center().gap(px_space(Space::S)).type_role(TypeRole::Ui).child(div().flex_none().child(icon(Icon::Info, Size::Icon, ColorRole::Muted))).child(div().min_w_0().child(text)))
}

impl CanvasView {
    /// The scopes the breadcrumb shows: the workflow, then each open group down to the one on screen.
    /// Nothing deeper than the current scope (going up leaves no crumbs behind), and nothing at the root.
    pub(super) fn crumbs(&self) -> Vec<graft_graph::Scope> {
        let tabs = self.editor.tabs();
        let current = self.editor.scope();
        match tabs.iter().position(|s| s == current) {
            Some(at) if !current.is_root() => tabs[..=at].to_vec(),
            _ => Vec::new(),
        }
    }

    /// The breadcrumb at the canvas's top left (sdxl-vpred-full > Detail pass): the workflow by its tab
    /// name, then the open groups down to the current one, which is lit. Only shown inside a group; the tab
    /// row above the canvas holds workflows, and Fit keeps the content clear of the breadcrumb.
    pub(super) fn tabs_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let tabs = self.crumbs();
        if tabs.is_empty() {
            return None;
        }
        let current = self.editor.scope().clone();
        let mut crumbs: Vec<AnyElement> = Vec::new();
        for (i, scope) in tabs.iter().enumerate() {
            if i > 0 {
                crumbs.push(icon(Icon::CaretRight, Size::IconSmall, ColorRole::Faint).into_any_element());
            }
            let active = *scope == current;
            let open = scope.clone();
            let name = if scope.is_root() { super::workflows::title_of(&self.editor) } else { self.editor.scope_title(scope) };
            crumbs.push(
                div()
                    .id(ElementId::NamedInteger("scope-tab".into(), i as u64))
                    .h(px_size(Size::Control))
                    .px(px_space(Space::S))
                    .flex()
                    .items_center()
                    .gap(px_space(Space::Xs))
                    .rounded(px_radius(Radius::Small))
                    .cursor_pointer()
                    .type_role(TypeRole::Ui)
                    .text_color(theme::color(if active { ColorRole::Foreground } else { ColorRole::Muted }))
                    .when(active, |d| d.bg(theme::hsla(tk::selection_wash())))
                    .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
                    .child(name)
                    .on_click(cx.listener(move |this, _, _, cx| this.show_scope(open.clone(), cx)))
                    .into_any_element(),
            );
        }
        Some(div().absolute().top(px_space(Space::S)).left(px_space(Space::S)).child(panel().flex().items_center().gap(px_space(Space::Xxs)).children(crumbs)).into_any_element())
    }

    /// The edit history list (View > Undo History, Ctrl+H): the session's undo stack, one row per transaction, newest
    /// last, then what was undone (dim). Clicking a row steps back or forward to just after that edit.
    pub(super) fn history_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if !self.history_open {
            return None;
        }
        let h = self.editor.history();
        let done = h.labels();
        let first = done.len().saturating_sub(tk::canvas::HISTORY_ROWS);
        let row = |id: usize, n: String, label: String, tag: &'static str, ink: ColorRole, undo: bool, steps: usize, cx: &mut Context<Self>| {
            div()
                .id(ElementId::NamedInteger("history-row".into(), id as u64))
                .h(px_size(Size::PropertyRow))
                .px(px_space(Space::S))
                .flex()
                .items_center()
                .gap(px_space(Space::S))
                .rounded(px_radius(Radius::Small))
                .cursor_pointer()
                .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
                .on_click(cx.listener(move |this, _, _, cx| this.history_jump(undo, steps, cx)))
                .child(div().w(px_size(Size::IconLarge)).flex_none().type_role(TypeRole::Value).text_color(theme::color(ColorRole::Faint)).child(n))
                .child(div().flex_1().min_w_0().truncate().type_role(TypeRole::Ui).text_color(theme::color(ink)).child(label))
                .child(div().flex_none().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(tag))
        };
        let total = done.len();
        let mut rows: Vec<Stateful<Div>> = Vec::new();
        for (i, (label, origin)) in done.iter().enumerate().skip(first) {
            rows.push(row(i, (i + 1).to_string(), (*label).to_owned(), origin_tag(origin), ColorRole::Foreground, true, total - 1 - i, cx));
        }
        let redo: Vec<_> = h.redo.iter().rev().map(|e| (e.label.clone(), origin_tag(&e.origin))).collect();
        for (j, (label, tag)) in redo.into_iter().enumerate() {
            rows.push(row(total + j, "↺".into(), label, tag, ColorRole::Faint, false, j + 1, cx));
        }
        let header = format!("History · {} done, {} undone", total, h.redo.len());
        Some(
            div()
                .absolute()
                .top(px_space(Space::S))
                .right(px_space(Space::S))
                .w(px_size(Size::PanelMinWidth))
                .child(
                    panel()
                        .flex()
                        .flex_col()
                        .child(div().px(px_space(Space::S)).py(px_space(Space::Xs)).type_role(TypeRole::UiSmallStrong).child(header))
                        .children(rows),
                )
                .into_any_element(),
        )
    }

    pub(super) fn notice_element(&self) -> Option<AnyElement> {
        Some(notice_toast(self.notice.clone()?, self.notice_lift()))
    }

}
