//! The details of the selected job: a failure first, then the result pictures, then the timeline with a ruler
//! and one bar per node. The same for a running job, a finished one and one of an earlier session.

use gpui_kit::*;
use graft_engine::JobId;
use graft_tokens::{ColorRole, Radius, Size, Space, TypeRole};

use super::queue::{QueuePanel, batch_title, mark, muted, picture};
use super::stages::{tick_text, ticks};
use crate::actions;
use crate::canvas::duration_text;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::queue::{self as jobs_queue, Past, PastNode};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};
use crate::widgets::{icon_text_button, text_button};
use crate::{popup, rows};

/// Result pictures shown before "and 12 more".
const PICTURES: usize = 24;

/// One line of the timeline: the name column, the track and the duration column.
fn lane(name: Div, track: Div, end: Div) -> Div {
    div()
        .w_full()
        .h(rows::height())
        .flex_none()
        .flex()
        .items_center()
        .gap(px_space(Space::S))
        .px(rows::inset())
        .child(
            name.w(relative(0.35))
                .max_w(px_size(Size::QueueNodeColumn))
                .flex_none()
                .flex()
                .items_center()
                .gap(px_space(Space::S)),
        )
        .child(track.relative().flex_1().min_w_0().h_full())
        .child(
            end.w(px_size(Size::QueueTimeColumn))
                .flex_none()
                .truncate()
                .type_role(TypeRole::Value),
        )
}

/// The colour of a node's bar.
fn bar_ink(node: &PastNode, slowest: bool) -> ColorRole {
    match node.state.as_str() {
        "failed" => ColorRole::Error,
        "cancelled" | "not run" => ColorRole::Faint,
        "done" if !slowest => ColorRole::Muted,
        _ => ColorRole::AccentHover,
    }
}

impl QueuePanel {
    /// The selected job: as the history keeps it, or as it is now when it has not ended.
    pub(super) fn shown(&self, cx: &App) -> Option<Past> {
        let id = self.current()?;
        if let Some(past) = self.history.find(&id.0) {
            return Some(past.clone());
        }
        let run = self.bridge.read(cx).board().job(&id)?;
        let mut now = Past::of(run, &[], self.session, |path| {
            self.title_of(&id, path, cx).to_string()
        });
        if self.running.contains(&id) {
            now.status = "running".to_owned();
        }
        Some(now)
    }

    pub(super) fn details(&mut self, cx: &mut Context<Self>) -> Div {
        let pane = div().size_full().flex().flex_col();
        let Some(past) = self.shown(cx) else {
            return pane;
        };
        let body = div()
            .id(SharedString::from(format!("details-{}", past.id)))
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px_space(Space::M))
            .pb(px_space(Space::M))
            .children(self.batch_runs(&past, cx))
            .children(past.failed().then(|| self.failure(&past, cx)))
            .children(self.pictures(&past, cx))
            .children(timeline(&past, cx));
        pane.child(self.details_header(&past, cx)).child(body)
    }

    /// The job's name and how it went, with Open Workflow (or Cancel while it runs).
    fn details_header(&self, past: &Past, cx: &Context<Self>) -> Div {
        let id = JobId(past.id.clone());
        let ended = !matches!(past.status.as_str(), "running" | "queued");
        let mut facts = vec![match past.status.as_str() {
            "succeeded" => "Done".to_owned(),
            "failed" => "Failed".to_owned(),
            "cancelled" => "Cancelled".to_owned(),
            "running" => "Running".to_owned(),
            _ => "Waiting".to_owned(),
        }];
        if ended {
            let zone = jiff::tz::TimeZone::system();
            let day = jobs_queue::day(past.finished, jobs_queue::now(), &zone);
            facts.push(format!("{day} {}", jobs_queue::clock(past.finished)));
        }
        facts.extend(past.ms.map(duration_text));
        let (glyph, ink) = mark(&past.status);
        // A run of this session has its graph in the engine, an older one in the pictures it saved.
        let opens =
            ended && (!past.outputs.is_empty() || self.bridge.read(cx).board().job(&id).is_some());
        let back = self.narrow().then(|| {
            icon_button("queue-back", Icon::Back, false, true)
                .aria_label("Back to the list")
                .tooltip(|window, cx| popup::tooltip("Back to the list", window, cx))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.reading = false;
                    cx.notify();
                }))
        });
        let act =
            if past.status == "running" {
                let cancel = text_button("details-cancel", "Cancel", false, true);
                Some(cancel.on_click(|_, window, cx| {
                    window.dispatch_action(Box::new(actions::CancelRun), cx)
                }))
            } else {
                opens.then(|| {
                    icon_text_button("details-open", Icon::OpenExternal, "Open Workflow", true)
                        .on_click(cx.listener(move |this, _, _, cx| this.open_workflow(&id, cx)))
                })
            };
        div()
            .w_full()
            .flex_none()
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .px(rows::inset())
            .py(px_space(Space::S))
            .children(back)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .truncate()
                            .type_role(TypeRole::Title)
                            .child(batch_title(&past.title, past.batch.as_ref())),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px_space(Space::Xs))
                            .child(icon(glyph, Size::IconSmall, ink))
                            .child(muted(facts.join(" · "))),
                    ),
            )
            .children(act)
    }

    /// The runs of the job's batch that started, by number: a click shows that run.
    fn batch_runs(&self, past: &Past, cx: &Context<Self>) -> Option<Div> {
        let key = &past.batch.as_ref()?.key;
        let of_batch = |p: &&Past| p.batch.as_ref().is_some_and(|b| b.key == *key);
        let mut runs: Vec<&Past> = self.history.items().iter().filter(of_batch).collect();
        // The run that goes now is not in the history yet.
        if !runs.iter().any(|p| p.id == past.id) {
            runs.push(past);
        }
        if runs.len() < 2 {
            return None;
        }
        runs.sort_by_key(|p| p.batch.as_ref().map(|b| b.index));
        let buttons = runs.into_iter().map(|run| {
            let id = JobId(run.id.clone());
            let number = run.batch.as_ref().map_or(0, |b| b.index);
            let button = text_button(
                SharedString::from(format!("run-{}", run.id)),
                number.to_string(),
                run.id == past.id,
                true,
            );
            let failed = icon(Icon::ErrorCircle, Size::IconSmall, ColorRole::Error);
            button
                .children(run.failed().then_some(failed))
                .on_click(cx.listener(move |this, _, _, cx| this.select(id.clone(), cx)))
        });
        Some(
            div()
                .w_full()
                .flex_none()
                .flex()
                .flex_wrap()
                .items_center()
                .px(rows::inset())
                .child(rows::note("Runs").pr(px_space(Space::S)))
                .children(buttons),
        )
    }

    /// What went wrong: the node, the message, the way to the node and the full text to copy.
    fn failure(&self, past: &Past, cx: &Context<Self>) -> Div {
        let message = past.error.clone();
        let node = past.failed_title().unwrap_or("The run failed");
        let text = past.error_text();
        let place = past.failed_node.clone().map(|path| {
            let id = JobId(past.id.clone());
            text_button("error-node", "Show on Canvas", false, true)
                .on_click(cx.listener(move |this, _, _, cx| this.reveal(&id, &path, cx)))
        });
        // "ISEKAI_KEY is not set": the way to Preferences > Variables with that name ready to add.
        let add = graft_core::variables::not_set_name(&text).map(|name| {
            let name = name.to_owned();
            text_button(
                "error-add-variable",
                format!("Add {name} in Preferences…"),
                false,
                true,
            )
            .on_click(move |_, window, cx| {
                window.dispatch_action(
                    Box::new(crate::actions::AddVariable { name: name.clone() }),
                    cx,
                )
            })
        });
        // "Why did it fail?" in the Assistant's box; the node is named when it is one of the workflow on screen.
        let ask = crate::panels::PanelKind::Assistant.enabled().then(|| {
            let (title, text) = (node.to_owned(), past.error_text());
            let id = past.failed_node.clone().filter(|p| !p.contains('/'));
            icon_text_button("error-ask", Icon::Chat, "Ask the Assistant", true).on_click(
                move |_, window, cx| {
                    let ask = crate::assistant::Ask::about_error(id.as_deref(), &title, &text);
                    crate::assistant::ask(ask, window, cx)
                },
            )
        });
        let copy =
            icon_text_button("error-copy", Icon::Copy, "Copy", true).on_click(move |_, _, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(text.clone()))
            });
        div()
            .flex_none()
            .mx(rows::inset())
            .p(px_space(Space::S))
            .flex()
            .flex_col()
            .gap(px_space(Space::Xs))
            .rounded(px_radius(Radius::Small))
            .border_1()
            .border_color(theme::color(ColorRole::Error))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px_space(Space::S))
                    .child(icon(Icon::ErrorCircle, Size::Icon, ColorRole::Error))
                    .child(rows::name(node.to_owned()).type_role(TypeRole::Title)),
            )
            .children(message.map(|m| div().w_full().child(m)))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px_space(Space::Xs))
                    .children(place)
                    .children(add)
                    .children(ask)
                    .child(copy),
            )
    }

    /// The result files; a click shows one in Outputs.
    fn pictures(&mut self, past: &Past, cx: &mut Context<Self>) -> Option<Div> {
        let count = past.files().count();
        if count == 0 {
            return None;
        }
        let mut tiles = div()
            .flex_none()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px_space(Space::S))
            .px(rows::inset());
        for (i, path) in past.files().take(PICTURES).cloned().enumerate() {
            let image = self.thumb(&path, cx);
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
            let mut name = name.unwrap_or_default();
            let kept = !self.gone.contains(&path);
            if !kept {
                name = format!("{name}: {}", graft_core::NO_LONGER_KEPT);
            }
            let name = SharedString::from(name);
            let outputs = self.outputs.clone();
            let ink = if kept {
                ColorRole::Muted
            } else {
                ColorRole::Faint
            };
            tiles = tiles.child(
                picture(image, Icon::List, ink)
                    .size(px_size(Size::NodeImagePreview))
                    .id(("result", i))
                    .cursor_pointer()
                    .tooltip(move |window, cx| popup::tooltip(name.clone(), window, cx))
                    .on_click(move |_, window, cx| {
                        outputs.update(cx, |o, cx| o.show_file(path.clone(), cx));
                        window.dispatch_action(Box::new(actions::ShowOutputs), cx);
                    }),
            );
        }
        let more = count.saturating_sub(PICTURES);
        let gone = past.files().filter(|p| self.gone.contains(*p)).count();
        let gone = (gone > 0).then(|| {
            let text = match gone {
                1 => "1 preview is no longer kept".to_owned(),
                n => format!("{n} previews are no longer kept"),
            };
            rows::note(text).debug_selector(|| "previews-gone".into())
        });
        Some(
            tiles
                .children((more > 0).then(|| rows::note(format!("and {more} more"))))
                .children(gone),
        )
    }
}

/// One bar per node on a common ruler, the slowest marked; a click goes to the node on the canvas.
fn timeline(past: &Past, cx: &Context<QueuePanel>) -> Option<Div> {
    let list = div().flex_none().w_full().flex().flex_col();
    if past.nodes.is_empty() {
        let text = match past.status.as_str() {
            "queued" => "It starts when the jobs before it are done.",
            "running" => "Starting.",
            "succeeded" => "This run kept no timings.",
            _ => return None,
        };
        return Some(list.px(rows::inset()).child(rows::note(text)));
    }
    let ends = past.nodes.iter().filter_map(|n| Some(n.start? + n.ms?));
    let total = ends.chain(past.ms).max().unwrap_or(0).max(1);
    let at = move |ms: u64| relative(ms as f32 / total as f32);
    let marks = ticks(total);
    let lines = |labels: bool| {
        let line = move |&ms: &u64| {
            div()
                .absolute()
                .left(at(ms))
                .top_0()
                .h_full()
                .flex()
                .items_center()
                .whitespace_nowrap()
                .border_l_1()
                .border_color(theme::color(ColorRole::Border))
                .pl(px_space(Space::Xs))
                .type_role(TypeRole::UiSmall)
                .text_color(theme::color(ColorRole::Muted))
                .children(labels.then(|| tick_text(ms)))
        };
        div().children(marks.iter().map(line))
    };
    let heading = div()
        .type_role(TypeRole::UiSmallStrong)
        .text_color(theme::color(ColorRole::Muted))
        .child("Timeline");
    let mut list = list.child(lane(heading, lines(true), div()));
    let ended = !matches!(past.status.as_str(), "running" | "queued");
    let slowest = past.slowest().filter(|_| ended);
    for (i, node) in past.nodes.iter().enumerate() {
        let slow = slowest == Some(i);
        let bar = node.start.map(|start| {
            let took = node.ms.unwrap_or(0).min(total.saturating_sub(start));
            div()
                .absolute()
                .left(at(start))
                .w(at(took))
                .min_w(px_size(Size::SelectionEdge))
                .top_0()
                .h_full()
                .flex()
                .items_center()
                .child(
                    div()
                        .w_full()
                        .h(px_size(Size::IconSmall))
                        .rounded(px_size(Size::SelectionEdge))
                        .bg(theme::color(bar_ink(node, slow))),
                )
        });
        let end = match (node.state.as_str(), node.ms) {
            ("done", Some(ms)) => duration_text(ms),
            (state, _) => state.to_owned(),
        };
        let ink = match node.state.as_str() {
            "failed" => ColorRole::Error,
            "done" => ColorRole::Foreground,
            _ => ColorRole::Muted,
        };
        let name = div()
            .child(rows::name(node.title.clone()))
            .children(slow.then(|| rows::note("slowest")));
        let tip = match (node.start, node.ms) {
            (Some(start), Some(ms)) => format!(
                "{}: {} from {}",
                node.title,
                duration_text(ms),
                duration_text(start)
            ),
            _ => format!("{}: {}", node.title, node.state),
        };
        let (id, path) = (JobId(past.id.clone()), node.node.clone());
        let end = div().text_color(theme::color(ink)).child(end);
        list = list.child(
            lane(name, lines(false).children(bar), end)
                .id(("timeline", i))
                .cursor_pointer()
                .hover(|s| {
                    s.bg(theme::hsla(graft_tokens::surface(
                        2,
                        graft_tokens::State::Normal,
                    )))
                })
                .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                .on_click(cx.listener(move |this, _, _, cx| this.reveal(&id, &path, cx))),
        );
    }
    Some(list)
}
