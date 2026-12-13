//! Drawing the log console: filter bar, the virtual list of lines.

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_tokens as tk;

use super::panel::{LEVELS, LogPanel, clock, level_ink, level_name, source_ink};
use crate::actions::ctx;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{icon_text_button, message, text_button};

/// How many source tags the filter bar lists (the busiest first).
const SOURCE_TAGS: usize = 8;

impl LogPanel {
    fn render_bar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let search = self.search_state(window, cx);
        let mut levels = div().flex().gap(theme::px_space(tk::Space::Xxs));
        for (ix, level) in LEVELS.into_iter().enumerate() {
            levels = levels.child(
                text_button(
                    ("log-level", ix),
                    format!("{} {}", level_name(level), self.counts[ix]),
                    self.levels[ix],
                    true,
                )
                .on_click(cx.listener(move |this, _, _, cx| this.toggle_level(ix, cx))),
            );
        }
        let mut sources = div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(
                text_button("log-source-all", "All sources", self.source.is_none(), true)
                    .on_click(cx.listener(|this, _, _, cx| this.set_source(None, cx))),
            );
        let bridge = self.bridge.read(cx);
        let labels: Vec<String> = self
            .sources
            .iter()
            .take(SOURCE_TAGS)
            .map(|(s, _)| bridge.source_name(s))
            .collect();
        for (ix, ((source, count), label)) in self.sources.iter().zip(labels).enumerate() {
            let name = source.clone();
            sources = sources.child(
                text_button(
                    ("log-source", ix),
                    format!("{label} {count}"),
                    self.source.as_ref() == Some(source),
                    true,
                )
                .on_click(
                    cx.listener(move |this, _, _, cx| this.set_source(Some(name.clone()), cx)),
                ),
            );
        }
        div()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::S))
            .border_b_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(levels)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .h(theme::px_size(tk::Size::Control))
                            .child(Input::new(&search).h_full().prefix(icon(
                                Icon::Search,
                                tk::Size::IconSmall,
                                tk::ColorRole::Faint,
                            ))),
                    )
                    .child(
                        icon_text_button(
                            "log-follow",
                            if self.follow { Icon::Pause } else { Icon::Play },
                            if self.follow { "Pause" } else { "Follow" },
                            true,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            let follow = !this.follow;
                            this.set_follow(follow, cx);
                        })),
                    )
                    .child(
                        icon_text_button(
                            "log-copy",
                            Icon::OpenExternal,
                            "Copy",
                            !self.shown.is_empty(),
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.copy_shown(cx))),
                    ),
            )
            .child(sources)
    }

    fn render_line(&self, ix: usize, cx: &App) -> Stateful<Div> {
        let bridge = self.bridge.read(cx);
        let line = self.shown.get(ix).and_then(|&i| bridge.log_line(i));
        let Some(line) = line else {
            return div().id(("log-line", ix));
        };
        div()
            .id(("log-line", ix))
            .w_full()
            .h(theme::px_size(tk::Size::Control))
            .px(theme::px_space(tk::Space::S))
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .type_role(tk::TypeRole::Value)
            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            .child(
                div()
                    .flex_none()
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child(clock(line.at)),
            )
            .child(
                div()
                    .w(theme::px_size(tk::Size::LogLevelColumn))
                    .flex_none()
                    .text_color(theme::color(level_ink(line.severity)))
                    .child(level_name(line.severity)),
            )
            .child(
                div()
                    .w(theme::px_size(tk::Size::PropertiesLabelWidth))
                    .flex_none()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .text_color(theme::color(source_ink(&line.source)))
                    .child(bridge.source_name(&line.source)),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .text_color(theme::color(message_ink(line.severity)))
                    .child(line.message.clone()),
            )
    }
}

/// Message text is the foreground unless the line is a warning or an error.
fn message_ink(severity: crate::bridge::Severity) -> tk::ColorRole {
    match severity {
        crate::bridge::Severity::Warn | crate::bridge::Severity::Error => level_ink(severity),
        _ => tk::ColorRole::Foreground,
    }
}

impl Render for LogPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bar = self.render_bar(window, cx);
        let body: AnyElement = if self.shown.is_empty() {
            message(
                Icon::Terminal,
                "No log lines match the filters.",
                tk::ColorRole::Faint,
            )
            .into_any_element()
        } else {
            uniform_list(
                "log-list",
                self.shown.len(),
                cx.processor(|this, range: std::ops::Range<usize>, _, cx| {
                    range.map(|ix| this.render_line(ix, cx)).collect::<Vec<_>>()
                }),
            )
            .track_scroll(&self.scroll)
            .size_full()
            .into_any_element()
        };
        let notice = self.notice.clone().map(|text| {
            div()
                .flex_none()
                .px(theme::px_space(tk::Space::S))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text)
        });
        div()
            .id("log-panel")
            .key_context(ctx::LOG)
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(bar)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .on_scroll(cx.listener(|this, event: &ScrollEvent, window, cx| {
                        // Scrolling up leaves the newest line; "Follow" comes back to it.
                        if this.follow
                            && event.delta.pixel_delta(window.line_height()).y > Pixels::ZERO
                        {
                            this.set_follow(false, cx);
                        }
                    }))
                    .child(body),
            )
            .children(notice)
    }
}
