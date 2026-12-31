//! The full view: the selected output over the whole window under the menu row, with everything the panel's view can do,
//! the way through the list below it, and Keep and Reject. It draws the panel's own state, so what is chosen, zoomed or
//! compared here is so in the panel too. Space or Esc closes it.

use gpui_kit::*;
use graft_core::OutputMark;
use graft_tokens as tk;

use super::manifest_diff;
use super::panel::{OutputsPanel, Step, ViewMode};
use super::render::{facts_of, prompt_line};
use super::ui::icon_text_button;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::popup;
use crate::rows;
use crate::theme::{self, StyledExt};

/// Draws the panel over the window: a view of its own, so the window redraws only this.
pub struct FullView {
    panel: WeakEntity<OutputsPanel>,
    _changes: Subscription,
}

impl Render for FullView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = self.panel.update(cx, |panel, cx| panel.full_view(window, cx)).ok();
        div().size_full().children(view)
    }
}

impl OutputsPanel {
    /// The full view for the shell to draw, while it is open.
    pub fn full(&self) -> Option<Entity<FullView>> {
        self.full.clone()
    }

    /// Opens the selected output over the window. Nothing to show, nothing opens.
    pub fn open_full(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(a) = self.a.filter(|_| self.full.is_none()) else { return };
        let panel = cx.entity();
        self.full = Some(cx.new(|cx| FullView { panel: panel.downgrade(), _changes: cx.observe(&panel, |_, _, cx| cx.notify()) }));
        self.scroll_to(a);
        window.focus(&self.focus, cx);
        cx.refresh_windows();
        cx.notify();
    }

    /// Back to the panel; false when it was not open.
    pub fn close_full(&mut self, cx: &mut Context<Self>) -> bool {
        let open = self.full.take().is_some();
        if open {
            self.a.into_iter().for_each(|a| self.scroll_to(a));
            cx.refresh_windows();
            cx.notify();
        }
        open
    }

    fn full_view(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Stateful<Div> {
        self.scale = window.scale_factor();
        self.sharpen(cx);
        let body = self.body(window, cx);
        let stage = div()
            .relative()
            .flex_1()
            .min_h_0()
            .w_full()
            .bg(theme::color(tk::ColorRole::Canvas))
            .child(body)
            .children(self.new_output_button(cx));
        let root = rows::body(&self.focus)
            .id("outputs-full")
            .debug_selector(|| "outputs-full".into())
            .role(Role::Group)
            .aria_label("Outputs, full view");
        let strip = if self.mode == ViewMode::Mask { None } else { self.strip(cx) };
        Self::with_keys(root, cx)
            .child(self.full_bar(cx))
            .children(self.mode_row(cx))
            .children(self.overlay_row(cx))
            .child(stage)
            .children(self.confirm(cx))
            .children(self.working_line())
            .children(self.notice_line(cx))
            .children(self.review_bar(cx))
            .children(strip.map(|s| s.mb(theme::px_space(tk::Space::S))))
    }

    /// Where one is in the list, the name, the zoom, the menu and the way back.
    fn full_bar(&mut self, cx: &mut Context<Self>) -> Div {
        let order = self.shelf().order;
        let at = self.a.and_then(|a| order.iter().position(|(_, id)| *id == a));
        let place = at.map(|at| format!("{} of {}", at + 1, order.len()));
        let name = self.selected(self.a).map(|i| i.name.clone()).unwrap_or_default();
        let step = |id: &'static str, glyph: Icon, said: &'static str, by: isize, enabled: bool, cx: &mut Context<Self>| {
            let button = icon_button(id, glyph, false, enabled).aria_label(said).tooltip(move |window, cx| popup::tooltip(said, window, cx));
            self.button(button).on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.step_selection(Step::By(by), cx)))
        };
        let last = order.len().saturating_sub(1);
        div()
            .flex_none()
            .w_full()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .px(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xs))
            .child(step("full-previous", Icon::CaretLeft, "Previous (Left)", -1, at.is_some_and(|at| at > 0), cx))
            .child(step("full-next", Icon::CaretRight, "Next (Right)", 1, at.is_some_and(|at| at < last), cx))
            .children(place.map(|p| rows::note(p).px(theme::px_space(tk::Space::Xs))))
            .child(div().flex_1().min_w_0().overflow_hidden().whitespace_nowrap().text_ellipsis_middle().child(name))
            .children(self.zoom_buttons(true, cx))
            .children(self.a.map(|a| self.more_button(a, cx)))
            .child(
                self.button(icon_button("full-close", Icon::Shrink, false, true))
                    .aria_label("Close the Full View")
                    .tooltip(|window, cx| popup::tooltip("Close the Full View (Esc)", window, cx))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.close_full(cx);
                    })),
            )
    }

    /// What is known of the output, Reject and Keep in the middle, and how far one is.
    fn review_bar(&self, cx: &mut Context<Self>) -> Option<Div> {
        let item = self.selected(self.a).filter(|_| self.mode != ViewMode::Mask)?;
        let button = |id: &'static str, glyph: Icon, label: &'static str, mark: OutputMark, ink: tk::ColorRole, cx: &mut Context<Self>| {
            let on = item.mark == Some(mark);
            let button = icon_text_button(id, glyph, label, true).aria_toggled(if on { Toggled::True } else { Toggled::False });
            let button = if on { button.bg(theme::hsla(tk::selection_wash())).text_color(theme::color(ink)) } else { button };
            self.button(button).border_color(theme::color(if on { ink } else { tk::ColorRole::Border })).on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.mark(Some(mark), cx)))
        };
        let facts = div()
            .flex_1()
            .min_w_0()
            .child(div().px(theme::px_space(tk::Space::S)).text_color(theme::color(tk::ColorRole::Muted)).type_role(tk::TypeRole::UiSmall).truncate().child(facts_of(item).join("  ")))
            .children(item.manifest().and_then(|m| manifest_diff::prompt(&m.graph)).map(|p| prompt_line(p).pb(Pixels::ZERO)));
        let t = self.tally();
        let tally = format!("{} kept, {} rejected, {} to go", t.kept, t.rejected, t.unmarked);
        Some(
            div()
                .flex_none()
                .w_full()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .px(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::S))
                .child(facts)
                .child(button("full-reject", Icon::Close, "Reject  X", OutputMark::Reject, tk::ColorRole::Error, cx))
                .child(button("full-keep", Icon::Check, "Keep  K", OutputMark::Keep, tk::ColorRole::Ok, cx))
                .child(div().flex_1().min_w_0().flex().justify_end().child(rows::note(tally))),
        )
    }
}
