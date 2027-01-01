//! The first screen: what the user sees in the Assistant when no model can answer yet. One card, one question:
//! the recommended model for this card and, where Python is not set up yet, Graft's Python parts in the same breath, then
//! one bar for both. A PC without an NVIDIA card is told so, and offered Claude Agent or Codex.

use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::models::{Choice, Model, NO_CARD, Pc};
use graft_assistant::outside::Agent;
use graft_tokens as tk;

use super::hub::{Dl, Hub, Python};
use super::words;
use crate::assistant::panel::AssistantPanel;
use crate::assistant::transcript;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};
use crate::widgets::{chip, progress_bar};

type Cx<'a> = Context<'a, AssistantPanel>;

/// What is being fetched, as the card lists it.
struct Part {
    name: String,
    done: u64,
    total: u64,
}

pub(in crate::assistant) fn first_screen(
    panel: &AssistantPanel,
    why: &str,
    cx: &mut Cx,
) -> AnyElement {
    let hub = panel.hub.clone();
    let state = hub.read(cx);
    // Said of the model on this PC only: a program's messages leave it.
    let says = match (&state.pc, state.target()) {
        (Some(_), None) => "Choose who answers",
        _ => "Runs on this PC, nothing is sent anywhere.",
    };
    let card = match (&state.pc, state.target()) {
        (None, _) => waiting_card(),
        (Some(pc), None) => no_card(&hub, state, pc, why, cx),
        (Some(pc), Some(model)) => model_card(&hub, state, pc, model, cx),
    };
    let inside = div()
        .w_full()
        .flex()
        .flex_col()
        .items_center()
        .gap(theme::px_space(tk::Space::M))
        .child(icon(Icon::Chat, tk::Size::IconLarge, tk::ColorRole::Muted))
        .child(
            div()
                .type_role(tk::TypeRole::Title)
                .text_center()
                .child("Ask for changes in plain words"),
        )
        .child(
            div()
                .type_role(tk::TypeRole::Read)
                .text_center()
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(says),
        )
        .child(
            div()
                .w_full()
                .max_w(theme::px_size(tk::Size::PanelMinWidth))
                .pt(theme::px_space(tk::Space::S))
                .child(card),
        );
    transcript::centred("assistant-first", inside)
}

fn frame() -> Div {
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .p(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .type_role(tk::TypeRole::Ui)
}

fn muted(text: impl Into<SharedString>) -> Div {
    div()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(text.into())
}

/// While the PC and the folders are being asked: the shape of the card.
fn waiting_card() -> AnyElement {
    let bone = |share: f32, high: tk::Size| {
        Skeleton::new()
            .w(relative(share))
            .h(theme::px_size(high))
            .rounded(theme::px_radius(tk::Radius::Small))
    };
    frame()
        .child(bone(0.5, tk::Size::IconSmall))
        .child(bone(0.9, tk::Size::IconSmall))
        .child(bone(0.4, tk::Size::ControlRoomy).rounded(theme::px_radius(tk::Radius::Medium)))
        .into_any_element()
}

/// The other ways in, under the card.
fn others(hub: &Entity<Hub>) -> Div {
    let (more, file) = (hub.clone(), hub.clone());
    div()
        .flex()
        .flex_wrap()
        .justify_center()
        .gap(theme::px_space(tk::Space::S))
        .child(
            transcript::words("assistant-first-others", "Other models").on_click(
                move |_, window, cx| {
                    more.update(cx, |h, cx| h.open_picker(window, cx));
                },
            ),
        )
        .child(
            transcript::words("assistant-first-file", "Choose a file…").on_click(
                move |_, _, cx| {
                    file.update(cx, |h, cx| h.choose_file(cx));
                },
            ),
        )
}

/// No NVIDIA card (or one under 6 GB): the sentence, and what works instead.
fn no_card(hub: &Entity<Hub>, state: &Hub, pc: &Pc, why: &str, cx: &App) -> AnyElement {
    let _ = (pc, cx);
    let mut card = frame()
        .child(div().child(
            "The assistant needs an NVIDIA graphics card with 6 GB or more. Claude Code, Codex and other agents can work with Graft on this PC.",
        ))
        .children((why != NO_CARD && !why.is_empty()).then(|| muted(why.to_owned())));
    for (ix, row) in state.programs().iter().enumerate() {
        let (agent, hub) = (row.agent, hub.clone());
        card = card
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .child(div().child(row.title))
                    .child(muted(row.about))
                    .child(muted(row.notice.clone()))
                    .children(
                        row.download
                            .clone()
                            .map(|d| muted(format!("Needs a download of {d}"))),
                    ),
            )
            .child(
                transcript::words(("assistant-first-program", ix), "Use it").on_click(
                    move |_, _, cx| {
                        hub.update(cx, |h, cx| h.use_choice(Choice::Outside(agent), cx));
                    },
                ),
            );
    }
    if state.programs().is_empty() {
        // Nothing of theirs is installed: where to get one.
        let steps = Agent::Claude.install();
        card = card
            .child(muted("Install Claude Code or Codex, then come back."))
            .child(muted(format!("Claude Code: {}", steps.command)));
    }
    card = card.child(
        transcript::words("assistant-first-agents", "Agents in Preferences").on_click(
            |_, window, cx| {
                window.dispatch_action(
                    Box::new(crate::actions::ShowPreferences {
                        page: crate::prefs::Page::Agents,
                    }),
                    cx,
                )
            },
        ),
    );
    card.into_any_element()
}

fn parts(hub: &Hub, model: &Model, dl: &Dl) -> Vec<Part> {
    let mut parts = Vec::new();
    if let Python::Running { done, total } = &hub.python {
        parts.push(Part {
            name: "Python parts".into(),
            done: *done,
            total: (*total).max(*done),
        });
    }
    let (done, total) = match dl {
        Dl::Running { done, total, .. } | Dl::Paused { done, total } => (*done, *total),
        _ => (0, model.size()),
    };
    parts.push(Part {
        name: model.title.clone(),
        done,
        total,
    });
    parts
}

/// Whether the model the first screen offers is the one this PC is recommended: a model the user chose from the list is
/// offered too, without the word.
pub(super) fn recommended_here(pc: &Pc, model: &Model) -> bool {
    pc.recommended().is_some_and(|r| r.id == model.id)
}

/// The model to start (the recommended one, or the one chosen from the list): to start, being set up, paused, or failed.
fn model_card(
    hub: &Entity<Hub>,
    state: &Hub,
    pc: &Pc,
    model: &'static Model,
    cx: &App,
) -> AnyElement {
    let id = model.id.clone();
    let dl = state.dl(&id, cx);
    let python = state.python.clone();
    let card_name = pc.card.as_ref().map(|c| c.name.as_str());
    let fit = words::fit(model.fit(pc), card_name);
    // Paused, also after Graft was closed in the middle of it: the same card, with Resume.
    let busy = matches!(
        dl,
        Dl::Running { .. } | Dl::Starting | Dl::Waiting | Dl::Paused { .. }
    ) || matches!(python, Python::Running { .. });
    let failed = match (&python, &dl) {
        (Python::Failed { title, hint }, _) => Some(format!("{title}. {hint}")),
        (_, Dl::Failed(why)) => Some(why.clone()),
        _ => None,
    };
    let python_bytes = state.python_bytes();
    let needs_python = matches!(python, Python::Needed(_) | Python::Failed { .. });
    if busy || (state.starting().is_some() && failed.is_none()) {
        return working(hub, state, model, &dl, cx);
    }
    let (start, retry) = (hub.clone(), hub.clone());
    let label = if needs_python {
        "Set up and start"
    } else {
        "Download and start"
    };
    let total = model.size() + if needs_python { python_bytes } else { 0 };
    let id_start = id.clone();
    let mut card = frame()
        .child(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().min_w_0().truncate().child(model.title.clone()))
                .when(recommended_here(pc, model), |head| {
                    head.child(chip("Recommended", tk::ColorRole::Accent))
                }),
        )
        .child(muted(format!(
            "{} · {} · {fit}",
            model.good_at,
            words::size(model.size())
        )));
    // After a failure the size of the parts is not known any more: the failure says what is wrong.
    if needs_python && python_bytes > 0 {
        card = card.child(muted(format!(
            "Graft's Python parts, once · {}",
            words::size(python_bytes)
        )));
        card = card.child(muted(format!("Together {}", words::size(total))));
    }
    if let Some(problem) = &failed {
        card = card.child(
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Error))
                .child(problem.clone()),
        );
    }
    if let Some(found) = state
        .found
        .iter()
        .find(|f| matches!(f.fit, graft_assistant::models::Fit::Card { .. }))
    {
        let (own, path) = (hub.clone(), found.path.clone());
        card = card
            .child(muted(format!(
                "You already have {} on this PC.",
                found.title
            )))
            .child(
                transcript::words("assistant-first-own", "Use it").on_click(move |_, _, cx| {
                    own.update(cx, |h, cx| h.use_choice(Choice::File(path.clone()), cx));
                }),
            );
    }
    let go = match failed {
        Some(_) => transcript::words("assistant-first-retry", "Retry").on_click(move |_, _, cx| {
            let id = id.clone();
            retry.update(cx, |h, cx| h.retry(&id, cx));
        }),
        None => transcript::words("assistant-first-start", label).on_click(move |_, _, cx| {
            let id = id_start.clone();
            start.update(cx, |h, cx| h.set_up_and_start(&id, cx));
        }),
    };
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::M))
        .child(card.child(div().flex().child(go)))
        .child(others(hub))
        .into_any_element()
}

/// The card while it goes: one bar for everything, Pause and Cancel, the two parts behind Details.
fn working(hub: &Entity<Hub>, state: &Hub, model: &Model, dl: &Dl, cx: &App) -> AnyElement {
    let _ = cx;
    let parts = parts(state, model, dl);
    let (done, total) = parts
        .iter()
        .fold((0u64, 0u64), |(d, t), p| (d + p.done, t + p.total));
    let rate = match dl {
        Dl::Running { rate, .. } => *rate,
        _ => 0,
    };
    let says = match dl {
        Dl::Waiting => "Waits for the download before it".to_owned(),
        Dl::Starting => "Starting".to_owned(),
        Dl::Paused { done, total } => words::paused(*done, *total),
        _ if total == 0 => "Starting".to_owned(),
        _ => words::progress(done, total, rate),
    };
    let heading = match state.python {
        Python::Running { .. } => "Setting up the assistant",
        _ => "Getting the assistant",
    };
    let (pause, cancel, toggle) = (hub.clone(), hub.clone(), hub.clone());
    let (id_pause, id_cancel) = (model.id.clone(), model.id.clone());
    let downloading = matches!(dl, Dl::Running { .. } | Dl::Starting | Dl::Waiting);
    let mut card = frame()
        .child(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_1().min_w_0().truncate().child(heading))
                .children(downloading.then(|| {
                    transcript::press("assistant-first-pause", Icon::Pause, "Pause").on_click(
                        move |_, _, cx| {
                            let id = id_pause.clone();
                            pause.update(cx, |h, cx| h.pause(&id, cx));
                        },
                    )
                }))
                .child(
                    transcript::press("assistant-first-cancel", Icon::Close, "Cancel").on_click(
                        move |_, _, cx| {
                            let id = id_cancel.clone();
                            cancel.update(cx, |h, cx| h.cancel(&id, cx));
                        },
                    ),
                ),
        )
        .child(progress_bar(
            done as f32 / total.max(1) as f32,
            tk::ColorRole::Accent,
        ))
        .child(muted(says));
    if parts.len() > 1 {
        let open = state.details;
        card = card.child(
            crate::rows::fold_heading("assistant-first-details", "Details", open, 0)
                .aria_label("Details")
                .px(Pixels::ZERO)
                .tab_index(1)
                .rounded(theme::px_radius(tk::Radius::Small))
                .focus_visible(|s| s.bg(theme::color(tk::ColorRole::Field)))
                .on_key_down({
                    let toggle = toggle.clone();
                    move |e: &KeyDownEvent, _, cx| {
                        let open = match crate::rows::turn(&e.keystroke.key, Some(open)) {
                            Some(crate::rows::Turn::Open) => true,
                            Some(crate::rows::Turn::Close) => false,
                            _ => return,
                        };
                        cx.stop_propagation();
                        toggle.update(cx, |h, cx| {
                            h.details = open;
                            cx.notify();
                        });
                    }
                })
                .on_click(move |_, _, cx| {
                    toggle.update(cx, |h, cx| {
                        h.details = !h.details;
                        cx.notify();
                    });
                }),
        );
        if open {
            card = card.children(parts.iter().map(|p| {
                let part = div()
                    .flex()
                    .justify_between()
                    .gap(theme::px_space(tk::Space::S))
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(p.name.clone())
                    .child(words::progress(p.done, p.total, 0));
                crate::rows::inside_of(Pixels::ZERO, 1, part)
            }));
        }
    }
    if matches!(dl, Dl::Paused { .. }) {
        let (resume, id) = (hub.clone(), model.id.clone());
        card = card.child(div().flex().child(
            transcript::words("assistant-first-resume", "Resume").on_click(move |_, _, cx| {
                let id = id.clone();
                resume.update(cx, |h, cx| h.download(&id, cx));
            }),
        ));
    }
    card.into_any_element()
}
