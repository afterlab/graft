//! Drawing the log console: filter bar, the virtual list of lines.

use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;
use graft_tokens as tk;

use super::panel::{LEVELS, LogPanel, clock, level_ink, level_name, plain};
use crate::actions::ctx;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::popup::{self, Item};
use crate::rows;
use crate::theme::{self, StyledExt};
use crate::widgets::{message, text_button};

/// How many source tags the source menu lists (the busiest first).
const SOURCE_TAGS: usize = 8;

impl LogPanel {
    /// The region header's buttons: stop at the line you read (or follow the newest again), copy.
    pub fn header_actions(panel: &Entity<Self>, cx: &App) -> Vec<AnyElement> {
        let (follow, some) = {
            let log = panel.read(cx);
            (log.follow, !log.shown.is_empty())
        };
        let (glyph, label) = if follow {
            (Icon::Pause, "Pause: stop following the newest line")
        } else {
            (Icon::Play, "Follow the newest line")
        };
        let (toggle, copy) = (panel.clone(), panel.clone());
        vec![
            icon_button("log-follow", glyph, false, true)
                .aria_label(label)
                .tooltip(move |window, cx| Tooltip::new(label).build(window, cx))
                .on_click(move |_, _, cx| toggle.update(cx, |p, cx| p.set_follow(!follow, cx)))
                .into_any_element(),
            icon_button("log-copy", Icon::Copy, false, some)
                .aria_label("Copy the shown lines")
                .tooltip(|window, cx| Tooltip::new("Copy the shown lines").build(window, cx))
                .on_click(move |_, _, cx| copy.update(cx, |p, cx| p.copy_shown(cx)))
                .into_any_element(),
        ]
    }

    /// One row of filters: the search, the levels, and the sources in a menu.
    fn render_bar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let search = self.search_state(window, cx);
        let mut levels = div()
            .flex_none()
            .flex()
            .gap(theme::px_space(tk::Space::Xxs));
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
        let bridge = self.bridge.read(cx);
        let sources: Vec<(String, String)> = self
            .sources
            .iter()
            .take(SOURCE_TAGS)
            .map(|(tag, count)| (tag.clone(), format!("{} {count}", bridge.source_name(tag))))
            .collect();
        let now = match &self.source {
            Some(tag) => bridge.source_name(tag),
            None => "All sources".to_owned(),
        };
        let (me, on) = (cx.entity(), self.source.clone());
        let source = text_button("log-source", now, self.source.is_some(), true)
            .flex_none()
            .child(icon(
                Icon::CaretDown,
                tk::Size::IconSmall,
                tk::ColorRole::Muted,
            ))
            .on_click(move |e, window, cx| {
                let row = |label: String, tag: Option<String>| {
                    let (me, checked) = (me.clone(), tag == on);
                    Item::new(label, move |_, cx| {
                        me.update(cx, |p, cx| p.set_source(tag.clone(), cx))
                    })
                    .checked(checked)
                };
                let items = std::iter::once(row("All sources".into(), None))
                    .chain(
                        sources
                            .iter()
                            .map(|(tag, label)| row(label.clone(), Some(tag.clone()))),
                    )
                    .collect();
                popup::open(items, e.position(), window, cx);
            });
        rows::search(&search)
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(levels)
            .child(source)
    }

    fn render_line(&self, ix: usize, cx: &Context<Self>) -> Stateful<Div> {
        let bridge = self.bridge.read(cx);
        let line = self.shown.get(ix).and_then(|&i| bridge.log_line(i));
        let Some(line) = line else {
            return div().id(("log-line", ix));
        };
        let (whole, open) = (
            line.clone(),
            self.opened.as_ref().map(|o| o.id) == Some(line.id),
        );
        div()
            .id(("log-line", ix))
            .debug_selector(move || format!("log-line {ix}"))
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _, cx| this.open_line(whole.clone(), cx)))
            .bg(if open {
                theme::hsla(tk::selection_wash())
            } else {
                gpui_kit::transparent_black()
            })
            .w_full()
            .h(rows::height())
            .px(rows::inset())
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
                    .text_color(theme::color(tk::ColorRole::Muted))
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

impl LogPanel {
    /// The clicked line, whole: its text wraps and can be copied, and a failed run can be shown in the Queue.
    fn render_opened(&self, cx: &Context<Self>) -> Option<Div> {
        let line = self.opened.as_ref()?;
        let bridge = self.bridge.read(cx);
        let head = format!(
            "{} · {} · {}",
            clock(line.at),
            level_name(line.severity),
            bridge.source_name(&line.source)
        );
        let text = plain(bridge, line);
        let show = line.job.clone().map(|job| {
            text_button("log-show-run", "Show the Run", false, true).on_click(
                move |_, window, cx| {
                    let job = job.clone();
                    window.dispatch_action(Box::new(crate::actions::ShowRun { job }), cx)
                },
            )
        });
        let button = |id: &'static str, label: &'static str| text_button(id, label, false, true);
        Some(
            div()
                .flex_none()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .px(rows::inset())
                .py(theme::px_space(tk::Space::S))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(rows::name(head).text_color(theme::color(tk::ColorRole::Muted)))
                        .children(show)
                        .child(
                            button("log-copy-line", "Copy Line").on_click(move |_, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(text.clone()))
                            }),
                        )
                        .child(button("log-close-line", "Close").on_click(cx.listener(
                            |this, _, _, cx| {
                                this.opened = None;
                                cx.notify();
                            },
                        ))),
                )
                .child(
                    div()
                        .id("log-opened")
                        .w_full()
                        .max_h(theme::px_size(tk::Size::QueueRunsMax))
                        .overflow_y_scroll()
                        .type_role(tk::TypeRole::Value)
                        .text_color(theme::color(message_ink(line.severity)))
                        .child(line.message.clone()),
                ),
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
                .px(rows::inset())
                .py(theme::px_space(tk::Space::Xxs))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text)
        });
        rows::body(&self.focus)
            .id("log-panel")
            .key_context(ctx::LOG)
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
            .children(self.render_opened(cx))
            .children(notice)
    }
}
