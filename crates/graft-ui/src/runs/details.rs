//! The details of the selected job: how its batch is doing, a failure first, then the result pictures, the runs of
//! the batch, and the timeline with a ruler and one bar per node. The same for a running job, a finished one and one of an earlier session.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_engine::{JobId, JobStatus};
use graft_tokens::{ColorRole, Radius, Size, Space, TypeRole};
use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;

use super::board::JobRun;
use super::queue::{
    QueuePanel, batch_words, by_keyboard, mark, muted, picture, place, progress_words,
};
use super::stages::{tick_text, ticks};
use crate::actions;
use crate::canvas::duration_text;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::queue::{self as jobs_queue, Past, PastNode};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};
use crate::widgets::{icon_text_button, progress_bar, text_button};
use crate::{popup, rows};

/// Result pictures shown before "and 12 more".
const PICTURES: usize = 24;

/// How far the details of one run are scrolled, and where the timeline's lines start in them.
#[derive(Default)]
pub(super) struct DetailsScroll {
    of: String,
    at: ScrollHandle,
    top: Rc<Cell<Pixels>>,
}

/// Lines of the timeline drawn above and below those on screen.
const LINES_BESIDE: usize = 6;

impl DetailsScroll {
    /// The lines of `count` on screen, and a few beside them. Before the first draw the height is a guess.
    fn on_screen(&self, count: usize) -> Range<usize> {
        let tall = match self.at.bounds().size.height {
            Pixels::ZERO => px_size(Size::QueueRunsMax) * 4.0,
            tall => tall,
        };
        let above = -self.at.offset().y - self.top.get();
        let line = |y: Pixels| (y / rows::height()).max(0.0) as usize;
        let from = line(above).saturating_sub(LINES_BESIDE).min(count);
        from..(line(above + tall) + 1 + LINES_BESIDE).min(count)
    }

    /// Sees where the lines start; when that moved, they are drawn once more.
    fn measure(&self, cx: &Context<QueuePanel>) -> impl IntoElement + use<> {
        let (at, top, panel) = (self.at.clone(), self.top.clone(), cx.weak_entity());
        canvas(
            move |bounds, _, cx| {
                let now = bounds.top() - at.bounds().top() - at.offset().y;
                if (top.replace(now) - now).abs() > px(1.0) {
                    cx.defer(move |cx| {
                        panel.update(cx, |_, cx| cx.notify()).ok();
                    });
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0()
    }
}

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
        "cancelled" | "held" | "not run" => ColorRole::Faint,
        "done" if !slowest => ColorRole::Muted,
        _ => ColorRole::AccentHover,
    }
}

/// One run in the list of a batch's runs.
struct RunCell {
    index: u32,
    id: JobId,
    status: &'static str,
}

/// Its number with the mark of its state; one that ended well has the number alone.
/// `given`: the values that set it apart.
fn run_cell(
    run: &RunCell,
    current: bool,
    given: Option<String>,
    cx: &Context<QueuePanel>,
) -> Stateful<Div> {
    let id = run.id.clone();
    let (glyph, ink) = mark(run.status);
    let words = match run.status {
        "succeeded" => "done",
        "queued" => "waiting",
        status => status,
    };
    let quiet = matches!(run.status, "succeeded" | "queued");
    let button = SharedString::from(format!("run-{}", run.id.0));
    text_button(button, run.index.to_string(), current, true)
        .w(px_size(Size::QueueRunCell))
        .aria_label(match &given {
            Some(given) => format!("Run {}, {words}, with {given}", run.index),
            None => format!("Run {}, {words}", run.index),
        })
        .when_some(given, |b, given| {
            b.tooltip(move |window, cx| popup::tooltip(given.clone(), window, cx))
        })
        .when(run.status == "queued", |b| {
            b.text_color(theme::color(ColorRole::Faint))
        })
        .children((!quiet).then(|| icon(glyph, Size::IconSmall, ink)))
        .on_click(cx.listener(move |this, _, _, cx| this.select(id.clone(), cx)))
}

impl QueuePanel {
    /// The selected job: as the history keeps it, or as it is now when it has not ended.
    pub(super) fn shown(&self, cx: &App) -> Option<Past> {
        let id = self.current()?;
        if let Some(past) = self.history.find(&id.0) {
            return Some(past.clone());
        }
        let run = self.bridge.read(cx).board().job(&id)?;
        let now = Past::of(run, &[], self.session, |path| {
            self.title_of(&id, path, cx).to_string()
        });
        let mut now = self.in_its_batch(now, run);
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
        if self.details_scroll.of != past.id {
            self.details_scroll = DetailsScroll {
                of: past.id.clone(),
                ..Default::default()
            };
        }
        let body = div()
            .id(SharedString::from(format!("details-{}", past.id)))
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .track_scroll(&self.details_scroll.at)
            .flex()
            .flex_col()
            .gap(px_space(Space::M))
            .pb(px_space(Space::M))
            .children(past.failed().then(|| self.failure(&past, cx)))
            .children(self.pictures(&past, cx))
            .children(self.batch_runs(&past, cx))
            .children(timeline(
                &past,
                self.ruler_labels(),
                &self.details_scroll,
                cx,
            ));
        let width = self.details_width.clone();
        let measure = canvas(move |b, _, _| width.set(b.size.width), |_, _, _, _| {});
        pane.relative()
            .child(measure.absolute().inset_0())
            .child(self.details_header(&past, cx))
            .children(self.batch_bar(&past, cx))
            .child(body)
    }

    /// How many labels fit on the timeline's ruler.
    fn ruler_labels(&self) -> u64 {
        let width = self.details_width.get() - rows::inset() * 2.0 - px_space(Space::S) * 2.0;
        let names = (width * 0.35).min(px_size(Size::QueueNodeColumn));
        let track = width - names - px_size(Size::QueueTimeColumn);
        (track / px_size(Size::QueueRulerLabel)).max(0.0) as u64
    }

    /// The job's name and how it went, with Open Workflow (or Cancel while it runs).
    fn details_header(&self, past: &Past, cx: &Context<Self>) -> Div {
        let id = JobId(past.id.clone());
        let ended = !matches!(past.status.as_str(), "running" | "queued");
        let stopping = (self.bridge.read(cx).board().job(&id)).is_some_and(|j| j.stopping);
        let mut facts = vec![match past.status.as_str() {
            "succeeded" => "Done".to_owned(),
            "failed" => "Failed".to_owned(),
            "cancelled" => "Cancelled".to_owned(),
            "running" if stopping => "Stopping…".to_owned(),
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
            by_keyboard(icon_button("queue-back", Icon::Back, false, true))
                .aria_label("Back to the list")
                .tooltip(|window, cx| popup::tooltip("Back to the list", window, cx))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.reading = false;
                    cx.notify();
                }))
        });
        // Beside the list the run's card has the button; it has none for one of several runs at once.
        let on_card = !self.narrow() && self.going.iter().any(|jobs| *jobs == [id.clone()]);
        let act = if past.status == "running" && (stopping || on_card) {
            None
        } else if past.status == "running" {
            let label = if past.batch.is_some() {
                "Stop Run"
            } else {
                "Stop"
            };
            let cancel = text_button("details-cancel", label, false, true);
            Some(cancel.on_click(move |_, window, cx| {
                let jobs = vec![id.clone()];
                window.dispatch_action(Box::new(actions::CancelJobs { jobs }), cx)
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
                            .flex()
                            .items_center()
                            .gap(px_space(Space::S))
                            .child(
                                div()
                                    .min_w_0()
                                    .truncate()
                                    .type_role(TypeRole::Title)
                                    .child(past.title.clone()),
                            )
                            .children(past.batch.as_ref().map(|b| muted(place(b)))),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px_space(Space::Xs))
                            .child(icon(glyph, Size::IconSmall, ink))
                            .child(muted(facts.join(" · "))),
                    )
                    // What set this run apart from the others of its batch.
                    .children(self.given_to(&JobId(past.id.clone()), cx).map(muted)),
            )
            .children(act)
    }

    /// The batch the run belongs to as one thing: how far it is or how it ended, the way from one failed run to the
    /// next, and what can be done with all of it.
    fn batch_bar(&self, past: &Past, cx: &Context<Self>) -> Option<Div> {
        let key = &past.batch.as_ref()?.key;
        let batch = self.history.batch(key);
        let board = self.bridge.read(cx).board();
        let of_batch = |j: &&JobRun| {
            let tag = j.batch.as_ref();
            tag.is_some_and(|t| self.key(t.id) == *key)
        };
        let live = board.live_jobs().find(of_batch).and_then(|j| j.batch);
        let live = live.and_then(|tag| Some((tag.id, board.progress(tag.id)?)));
        if live.is_none() && batch.count() < 2 {
            return None;
        }
        let words = match &live {
            Some((_, now)) => progress_words(now).join(" · "),
            None => batch_words(&batch, self.stopped_at(&batch, cx).as_deref()),
        };
        let bar = live.as_ref().filter(|(_, now)| now.total.is_some());
        let bar = bar.map(|(_, now)| progress_bar(now.fraction(), ColorRole::AccentHover));

        let mut failed: Vec<(u32, JobId, bool)> = (self.history.items().iter())
            .filter(|p| p.failed())
            .filter_map(|p| Some((p, p.batch.as_ref()?)))
            .filter(|(_, b)| b.key == *key)
            .map(|(p, b)| (b.index, JobId(p.id.clone()), p.again.is_some()))
            .collect();
        failed.sort_by_key(|f| f.0);
        let here = past.batch.as_ref().map_or(0, |b| b.index);
        let before = failed
            .iter()
            .rev()
            .find(|f| f.0 < here)
            .map(|f| f.1.clone());
        let after = failed.iter().find(|f| f.0 > here).map(|f| f.1.clone());
        let go = |id: &'static str, label: &'static str, to: Option<JobId>| {
            let button = text_button(id, label, false, to.is_some());
            match to {
                Some(to) => {
                    button.on_click(cx.listener(move |this, _, _, cx| this.select(to.clone(), cx)))
                }
                None => button,
            }
        };
        let steps = (!failed.is_empty()).then(|| {
            [
                go("failed-before", "Previous Failed", before),
                go("failed-after", "Next Failed", after),
            ]
        });
        let again: Vec<JobId> = failed.into_iter().filter(|f| f.2).map(|f| f.1).collect();
        let again = (!again.is_empty()).then(|| {
            let label = match again.len() {
                1 => "Run the Failed One Again".to_owned(),
                n => format!("Run {n} Failed Again"),
            };
            text_button("failed-again", label, false, true)
                .tooltip(|window, cx| {
                    let text = "The same workflow, inputs and seeds, as a new batch";
                    popup::tooltip(text, window, cx)
                })
                .on_click(move |_, window, cx| {
                    let jobs = again.clone();
                    window.dispatch_action(Box::new(actions::RunAgain { jobs }), cx)
                })
        });
        let on_card = |id: u64| {
            let of = |job: &JobId| board.job(job).and_then(|j| j.batch).map(|tag| tag.id);
            !self.narrow() && self.going.iter().flatten().any(|job| of(job) == Some(id))
        };
        let cancel = live.as_ref().filter(|(id, p)| !p.stopping && !on_card(*id));
        let cancel = cancel.map(|(id, _)| {
            let batch = *id;
            text_button("details-cancel-batch", "Stop Batch", false, true).on_click(
                move |_, window, cx| {
                    window.dispatch_action(Box::new(actions::CancelBatch { batch }), cx)
                },
            )
        });
        let buttons = steps.is_some() || again.is_some() || cancel.is_some();
        let buttons = buttons.then(|| {
            div()
                .flex()
                .flex_wrap()
                .gap(px_space(Space::Xs))
                .children(steps.into_iter().flatten())
                .children(again)
                .children(cancel)
        });
        Some(
            div()
                .w_full()
                .flex_none()
                .flex()
                .flex_col()
                .gap(px_space(Space::Xs))
                .px(rows::inset())
                .pb(px_space(Space::S))
                .child(div().w_full().child(words))
                .children(bar)
                .children(buttons),
        )
    }

    /// The runs of the job's batch by number, also those that wait: a click shows one. Only the lines on screen are
    /// drawn, and a long batch scrolls in its own place.
    fn batch_runs(&self, past: &Past, cx: &Context<Self>) -> Option<Div> {
        let key = past.batch.as_ref()?.key.clone();
        let mut runs = self.runs_of(&key, cx);
        if runs.len() < 2 {
            return None;
        }
        let only = self.failed_only;
        runs.retain(|r| !only || r.status == "failed");
        let width = self.details_width.get() - rows::inset() * 2.0;
        let across = ((width / px_size(Size::QueueRunCell)) as usize).max(1);
        let lines = runs.len().div_ceil(across);
        let current = past.id.clone();
        let list = uniform_list(
            "batch-runs",
            lines,
            cx.processor(move |this, range: std::ops::Range<usize>, _, cx| {
                let line = |at: usize| {
                    let cells = runs.iter().skip(at * across).take(across);
                    div()
                        .h(rows::height())
                        .flex()
                        .items_center()
                        .children(cells.map(|run| {
                            let given = this.given_to(&run.id, cx);
                            run_cell(run, run.id.0 == current, given, cx)
                        }))
                };
                range.map(line).collect::<Vec<_>>()
            }),
        );
        let filter = |id: &'static str, label: &'static str, failed: bool| {
            text_button(id, label, only == failed, true).on_click(cx.listener(
                move |this, _, _, cx| {
                    this.failed_only = failed;
                    cx.notify();
                },
            ))
        };
        let tall = (rows::height() * lines as f32).min(px_size(Size::QueueRunsMax));
        Some(
            div()
                .w_full()
                .flex_none()
                .px(rows::inset())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px_space(Space::Xxs))
                        .child(rows::note("Runs").pr(px_space(Space::S)))
                        .child(filter("runs-all", "All", false))
                        .child(filter("runs-failed", "Failed", true)),
                )
                .child(match lines {
                    0 => div().child(rows::note("No run failed.")),
                    _ => div().h(tall).child(list.size_full()),
                }),
        )
    }

    /// The runs of a batch that are listed: those of the history, and those that wait or go now.
    fn runs_of(&self, key: &str, cx: &App) -> Vec<RunCell> {
        let past = self.history.items().iter().filter_map(|p| {
            let batch = p.batch.as_ref().filter(|b| b.key == key)?;
            let status = match p.status.as_str() {
                "failed" => "failed",
                "cancelled" => "cancelled",
                _ => "succeeded",
            };
            Some(RunCell {
                index: batch.index,
                id: JobId(p.id.clone()),
                status,
            })
        });
        let live = self.bridge.read(cx).board().live_jobs().filter_map(|j| {
            let tag = j.batch?;
            let of = self.key(tag.id) == key;
            of.then(|| RunCell {
                index: tag.index,
                id: j.id.clone(),
                status: match j.status {
                    JobStatus::Running => "running",
                    _ => "queued",
                },
            })
        });
        let mut runs: Vec<RunCell> = past.chain(live).collect();
        runs.sort_by_key(|r| r.index);
        runs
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
        let again = past.again.is_some().then(|| {
            let id = JobId(past.id.clone());
            text_button("error-again", "Run Again", false, true)
                .tooltip(|window, cx| {
                    let text = "This run once more, with its inputs and seeds";
                    popup::tooltip(text, window, cx)
                })
                .on_click(move |_, window, cx| {
                    let jobs = vec![id.clone()];
                    window.dispatch_action(Box::new(actions::RunAgain { jobs }), cx)
                })
        });
        let copy =
            icon_text_button("error-copy", Icon::Copy, "Copy", true).on_click(move |_, _, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(text.clone()))
            });
        div()
            .debug_selector(|| "run-failure".into())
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
                    .children(again)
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
            let tile = picture(image, Icon::List, ink)
                .size(px_size(Size::NodeImagePreview))
                .id(("result", i))
                .role(Role::Button)
                .aria_label(name.clone())
                .tab_index(0)
                .border_1()
                .border_color(transparent_black())
                .focus_visible(|s| s.border_color(theme::color(ColorRole::Accent)))
                .debug_selector(move || format!("result-{i}"))
                .cursor_pointer()
                .tooltip(move |window, cx| popup::tooltip(name.clone(), window, cx))
                .on_click({
                    let path = path.clone();
                    move |e: &ClickEvent, window: &mut Window, cx: &mut App| {
                        // The first click shows it at once; the second of a double click opens it in its own app.
                        if crate::opener::double(e) {
                            return crate::opener::open(&path, cx);
                        } else if e.click_count() > 1 {
                            return;
                        }
                        outputs.update(cx, |o, cx| o.show_file(path.clone(), cx));
                        window.dispatch_action(Box::new(actions::ShowOutputs), cx);
                    }
                });
            tiles = tiles.child(match kept {
                true => crate::assets_tab::from::offer(tile, vec![path]),
                false => tile,
            });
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
/// Only the lines on screen are made: a workflow of a thousand nodes costs what one of fifty does.
fn timeline(
    past: &Past,
    labels: u64,
    scroll: &DetailsScroll,
    cx: &Context<QueuePanel>,
) -> Option<Div> {
    let list = div().flex_none().w_full().flex().flex_col();
    if past.nodes.is_empty() {
        let text = match past.status.as_str() {
            "queued" => "It has not started yet.",
            "running" => "Starting.",
            "succeeded" => "The times of its nodes are not kept for older runs.",
            _ => return None,
        };
        return Some(list.px(rows::inset()).child(rows::note(text)));
    }
    let ends = past.nodes.iter().filter_map(|n| Some(n.start? + n.ms?));
    let total = ends.chain(past.ms).max().unwrap_or(0).max(1);
    let at = move |ms: u64| relative(ms as f32 / total as f32);
    let marks = ticks(total, labels);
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
    let list = list.child(lane(heading, lines(true), div()));
    let shown = scroll.on_screen(past.nodes.len());
    let mut nodes = div()
        .absolute()
        .top(rows::height() * shown.start as f32)
        .left_0()
        .w_full()
        .flex()
        .flex_col();
    let ended = !matches!(past.status.as_str(), "running" | "queued");
    let slowest = past.slowest().filter(|_| ended);
    for (i, node) in past
        .nodes
        .iter()
        .enumerate()
        .take(shown.end)
        .skip(shown.start)
    {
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
            _ => match &node.held {
                Some(why) => format!("{}: held. {why}", node.title),
                None => format!("{}: {}", node.title, node.state),
            },
        };
        let (id, path) = (JobId(past.id.clone()), node.node.clone());
        let end = div().text_color(theme::color(ink)).child(end);
        nodes = nodes.child(
            lane(name, lines(false).children(bar), end)
                .id(("timeline", i))
                .role(Role::ListItem)
                .aria_label(tip.clone())
                .debug_selector(move || format!("timeline-{i}"))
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
    let all = div()
        .relative()
        .flex_none()
        .w_full()
        .h(rows::height() * past.nodes.len() as f32)
        .child(scroll.measure(cx))
        .child(nodes);
    Some(list.child(all))
}
