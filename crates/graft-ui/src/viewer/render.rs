//! The panel's frame: header with the mode buttons, the body of the current mode, the strip with
//! the selected output's facts and actions, the notice line and the gallery.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

use super::keys::*;
use super::panel::{OutputsPanel, ViewMode};
use super::ui::{icon_text_button, tag, text_button};
use graft_types::fs_util::size_label;
use crate::actions::ctx;
use crate::bridge::Severity;
use crate::chrome::bar;
use crate::icons::Icon;
use crate::theme::{self, StyledExt};

/// Seed buttons shown for one output; the rest are one click away in the settings diff.
const SEED_BUTTONS: usize = 3;
/// A panel narrower than this many minimum panel widths lays out compactly.
const COMPACT_PANEL_WIDTHS: f32 = 2.2;

impl OutputsPanel {
    fn header(&self, cx: &mut Context<Self>) -> Div {
        let mut modes = bar(true).flex_wrap().py(theme::px_space(tk::Space::Xs)).gap(theme::px_space(tk::Space::Xxs));
        // The compare modes appear once a second output is selected as B.
        let has_b = self.b.is_some();
        for mode in ViewMode::ALL.into_iter().filter(|m| has_b || !m.needs_b()) {
            let enabled = mode != ViewMode::Mask || self.selected(self.a).is_some_and(|i| i.viewable());
            modes = modes.child(
                text_button(("mode", mode as usize), if mode == ViewMode::Manifest && !has_b { "Settings" } else { mode.label() }, self.mode == mode, enabled).on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                    window.focus(&this.focus, cx);
                    if enabled {
                        this.set_mode(mode, cx);
                    }
                })),
            );
        }
        if !has_b && self.items.len() > 1 {
            modes = modes.child(div().px(theme::px_space(tk::Space::S)).type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Faint)).child("Ctrl+click or right-click a second output to compare"));
        }
        let viewing = matches!(self.mode, ViewMode::Single | ViewMode::Side | ViewMode::Wipe | ViewMode::Difference | ViewMode::Mask);
        let mut tools = div().flex().items_center().gap(theme::px_space(tk::Space::Xxs));
        if self.mode == ViewMode::Difference {
            tools = tools.child(text_button("gain", format!("Gain {}", self.gain.label()), false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.cycle_gain(cx))));
        }
        if viewing {
            tools = tools
                .child(text_button("fit", "Fit", false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.fit(cx))))
                .child(text_button("actual", "1:1", false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.actual_size(cx))));
        }
        if viewing {
            tools = tools.child(super::guides::toggle(cx));
            if self.mode == ViewMode::Single {
                tools = tools.child(super::scopes::toggle(cx));
            }
        }
        tools = tools.child(icon_text_button("open", Icon::FolderOpen, "Open", true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.open_dialog(cx))));
        modes.child(div().flex_1()).child(tools)
    }

    fn info_strip(&self, cx: &mut Context<Self>) -> Option<Div> {
        let item = self.selected(self.a)?;
        let id = item.id;
        // The full path first (where the file is); the job id is for the curious, in the tooltip.
        let facts: Vec<String> = [Some(item.path.display().to_string()), Some(item.dims_label()).filter(|d| !d.is_empty()), Some(size_label(item.bytes))].into_iter().flatten().collect();
        let job: Option<SharedString> = item.job.clone().map(|j| format!("Job {j}").into());
        let mut actions = div().flex().flex_wrap().items_center().gap(theme::px_space(tk::Space::Xxs));
        if let Some(manifest) = item.manifest() {
            for (n, (node, seed)) in manifest.seeds.iter().take(SEED_BUTTONS).enumerate() {
                let (node, seed) = (node.clone(), *seed);
                actions = actions.child(
                    icon_text_button(("seed", n), Icon::Undo, format!("Reuse seed {seed} ({})", item.node_title(&node)), true)
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.reuse_seed(id, node.clone(), seed, cx))),
                );
            }
        }
        if item.graph.is_some() {
            actions = actions.child(icon_text_button("restore", Icon::Graph, "Restore graph", true).on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.restore_graph(id, cx))));
        }
        actions = actions.child(icon_text_button("reveal", Icon::FolderOpen, "Show in folder", true).on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.show_in_folder(id, cx))));
        actions = actions.child(icon_text_button("external", Icon::OpenExternal, "Open with system app", true).on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.open_external(id, cx))));
        Some(
            div()
                .w_full()
                .flex_none()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .px(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xs))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .bg(theme::color(tk::ColorRole::Surface))
                .child(tag("A", tk::ColorRole::Accent))
                .child(
                    div()
                        .id("output-facts")
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .type_role(tk::TypeRole::Value)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(facts.join("  \u{b7}  "))
                        .when_some(job, |d, job| d.tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(job.clone()).build(window, cx))),
                )
                .child(actions),
        )
    }

    fn notice_line(&self, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let notice = self.notice.as_ref()?;
        let (glyph, ink) = match notice.severity {
            Severity::Info | Severity::Debug => (Icon::Info, tk::ColorRole::Muted),
            Severity::Warn => (Icon::Warning, tk::ColorRole::Warn),
            Severity::Error => (Icon::ErrorCircle, tk::ColorRole::Error),
        };
        Some(
            div()
                .id("notice")
                .w_full()
                .flex_none()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .px(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xs))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .text_color(theme::color(ink))
                .type_role(tk::TypeRole::Ui)
                .cursor_pointer()
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.notice = None;
                    cx.notify();
                }))
                .child(crate::icons::icon(glyph, tk::Size::Icon, ink))
                .child(notice.text.clone()),
        )
    }
}

impl Render for OutputsPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body = self.body(cx);
        let header = self.header(cx);
        let guide_row = if matches!(self.mode, ViewMode::Single | ViewMode::Side | ViewMode::Wipe | ViewMode::Difference | ViewMode::Mask) { super::guides::controls(cx) } else { None };
        let scope_row = if self.mode == ViewMode::Single { super::scopes::controls(cx) } else { None };
        // Guide and scope choices share one line that scrolls sideways, so a narrow panel keeps the image's height.
        let tools: Vec<Div> = guide_row.into_iter().chain(scope_row).collect();
        let tool_row = (!tools.is_empty()).then(|| {
            div()
                .id("viewer-tools")
                .w_full()
                .flex_none()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::M))
                .overflow_x_scroll()
                .px(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xxs))
                .border_b_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .children(tools)
        });
        let info = self.info_strip(cx);
        let notice = self.notice_line(cx);
        let gallery = self.gallery(cx);
        let (frame, view) = (self.frame.clone(), cx.entity());
        let measure = canvas(
            |bounds, _, _| bounds,
            move |bounds, _, _, cx| {
                frame.set(bounds);
                let compact = bounds.size.width < theme::px_size(tk::Size::PanelMinWidth) * COMPACT_PANEL_WIDTHS;
                view.update(cx, |panel, cx| {
                    if panel.compact != compact {
                        panel.compact = compact;
                        cx.notify();
                    }
                });
            },
        )
        .absolute()
        .top_0()
        .left_0()
        .size_full();
        div()
            .id("outputs")
            .relative()
            .key_context(ctx::OUTPUTS)
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .on_action(cx.listener(|this, _: &PreviousOutput, _, cx| this.step_selection(-1, cx)))
            .on_action(cx.listener(|this, _: &NextOutput, _, cx| this.step_selection(1, cx)))
            .on_action(cx.listener(|this, _: &CycleViewMode, _, cx| this.cycle_mode(cx)))
            .on_action(cx.listener(|this, _: &FitOutput, _, cx| this.fit(cx)))
            .on_action(cx.listener(|this, _: &ActualSize, _, cx| this.actual_size(cx)))
            .on_action(cx.listener(|this, _: &BrushSmaller, _, cx| this.mask_edit(|m| m.resize_brush(false), cx)))
            .on_action(cx.listener(|this, _: &BrushLarger, _, cx| this.mask_edit(|m| m.resize_brush(true), cx)))
            .on_action(cx.listener(|this, _: &ToggleErase, _, cx| this.mask_edit(|m| m.erase = !m.erase, cx)))
            .child(measure)
            .child(header)
            .children(tool_row)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .when(self.compact, |d| d.flex_col())
                    .child(div().flex_1().min_w_0().min_h_0().flex().flex_col().child(div().flex_1().min_h_0().child(body)).children(info).children(notice))
                    .child(gallery),
            )
    }
}
