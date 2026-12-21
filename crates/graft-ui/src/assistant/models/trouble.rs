//! What a failed turn offers, in one card with one sentence and one or two buttons (state 20 of the plan): try again, a
//! smaller model where memory ran out, choose a model where the file is gone, set up Python, or what to do in the program
//! of another vendor (a command to copy and its page).

use gpui_kit::*;
use graft_assistant::chats::{Failure, Help};
use graft_assistant::models::{Fit, MODELS, Model, Pc};
use graft_tokens as tk;

use super::hub::{Hub, Python};
use super::words;
use crate::assistant::panel::AssistantPanel;
use crate::assistant::transcript;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};
use crate::widgets::progress_bar;

type Cx<'a> = Context<'a, AssistantPanel>;

/// The next model of the list that needs less than `current` and runs well here: where memory ran out.
pub fn smaller<'a>(pc: &Pc, current: Option<&str>) -> Option<&'a Model> {
    let at = MODELS.iter().position(|m| Some(m.id.as_str()) == current);
    // The list is the best first, so what follows the current one needs less; a file of the user's own starts anew.
    let after = MODELS.iter().skip(at.map_or(0, |i| i + 1));
    let mut fits = after.filter(|m| matches!(m.fit(pc), Fit::Card { .. }));
    fits.next()
}

pub(in crate::assistant) fn trouble(
    panel: &AssistantPanel,
    failure: &Failure,
    cx: &mut Cx,
) -> AnyElement {
    let hub = panel.hub.clone();
    let state = hub.read(cx);
    let try_again = || {
        transcript::words("assistant-try-again", "Try again")
            .on_click(cx.listener(|this, _, window, cx| this.go_on(window, cx)))
    };
    let mut card = transcript::card()
        .child(icon(
            Icon::ErrorCircle,
            tk::Size::ChatIcon,
            tk::ColorRole::Error,
        ))
        .child(transcript::card_text(failure.message.clone()));
    match failure.help {
        Help::SmallerModel => {
            let now = panel
                .model
                .as_ref()
                .and_then(|m| m.as_ref().ok())
                .map(|m| m.id.clone());
            let other = state.pc.as_ref().and_then(|pc| smaller(pc, now.as_deref()));
            card = match other {
                Some(model) => {
                    let (hub, choice) = (
                        hub.clone(),
                        graft_assistant::models::Choice::Listed(model.id.clone()),
                    );
                    // The label is the model's own name.
                    let label: SharedString = format!("Use {}", model.title).into();
                    card.child(words_button("assistant-smaller", label).on_click(
                        move |_, _, cx| hub.update(cx, |h, cx| h.use_choice(choice.clone(), cx)),
                    ))
                }
                None => card.child(choose(&hub)),
            };
            card = card.child(try_again());
        }
        Help::ChooseModel => card = card.child(choose(&hub)),
        Help::SetUp => return set_up(&hub, state, failure, try_again(), cx),
        Help::Install(_) | Help::SignIn(_) => return steps(failure, try_again(), cx),
        Help::TryAgain => card = card.child(try_again()),
    }
    card.into_any_element()
}

fn words_button(id: &'static str, label: SharedString) -> Stateful<Div> {
    // The same look as the other small buttons, with a label that is made at run time.
    div()
        .id(id)
        .role(Role::Button)
        .aria_label(label.clone())
        .tab_index(1)
        .h(theme::px_size(tk::Size::ChatAction))
        .flex_none()
        .flex()
        .items_center()
        .px(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(label)
}

fn choose(hub: &Entity<Hub>) -> Stateful<Div> {
    let hub = hub.clone();
    transcript::words("assistant-choose-model", "Choose a model").on_click(move |_, window, cx| {
        hub.update(cx, |h, cx| h.open_picker(window, cx));
    })
}

/// Python is not set up: here, with its own bar. Once it is, Try again.
fn set_up(
    hub: &Entity<Hub>,
    state: &Hub,
    failure: &Failure,
    again: Stateful<Div>,
    cx: &App,
) -> AnyElement {
    let _ = cx;
    let mut card = div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .py(theme::px_space(tk::Space::S))
        .px(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .type_role(tk::TypeRole::Ui);
    let say = |text: String, ink: tk::ColorRole| {
        div()
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(ink))
            .child(text)
    };
    // The sentence of the failure until the user acts; then what is going on.
    let title = match &state.python {
        Python::Running { .. } => "Setting up Graft's Python parts".to_owned(),
        Python::Ready => "Graft's Python parts are set up".to_owned(),
        _ => failure.message.clone(),
    };
    card = card.child(transcript::card_text(title));
    let go = hub.clone();
    card = match &state.python {
        Python::Ready => card
            .child(say("Python is ready.".into(), tk::ColorRole::Ok))
            .child(div().flex().child(again)),
        Python::Running { done, total } => card
            .child(progress_bar(
                *done as f32 / (*total).max(1) as f32,
                tk::ColorRole::Accent,
            ))
            .child(say(
                words::progress(*done, (*total).max(*done), 0),
                tk::ColorRole::Muted,
            )),
        Python::Failed { title, hint } => card
            .child(say(format!("{title}. {hint}"), tk::ColorRole::Error))
            .child(
                div().flex().child(
                    transcript::words("assistant-set-up", "Retry")
                        .on_click(move |_, _, cx| go.update(cx, |h, cx| h.setup_python(cx))),
                ),
            ),
        other => {
            let size = match other {
                Python::Needed(n) => {
                    format!("Graft's Python parts, once · {}", words::size(n.bytes))
                }
                _ => "Looking at what is needed".to_owned(),
            };
            card.child(say(size, tk::ColorRole::Muted)).child(
                div().flex().child(
                    transcript::words("assistant-set-up", "Set up")
                        .on_click(move |_, _, cx| go.update(cx, |h, cx| h.setup_python(cx))),
                ),
            )
        }
    };
    card.into_any_element()
}

/// Claude Code or Codex is missing or signed out: the vendor's own command, to copy, and its page.
fn steps(failure: &Failure, again: Stateful<Div>, cx: &App) -> AnyElement {
    let _ = cx;
    let Some(steps) = failure.help.steps() else {
        return div().into_any_element();
    };
    let (command, link) = (steps.command.clone(), steps.link.clone());
    let copied = command.clone();
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .py(theme::px_space(tk::Space::S))
        .px(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .type_role(tk::TypeRole::Ui)
        .child(transcript::card_text(failure.message.clone()))
        .child(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xs))
                .px(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Small))
                .bg(theme::color(tk::ColorRole::Field))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .type_role(tk::TypeRole::Value)
                        .child(command),
                )
                .child(
                    transcript::press("assistant-copy-command", Icon::Copy, "Copy the command")
                        .on_click(move |_, _, cx| {
                            cx.write_to_clipboard(ClipboardItem::new_string(copied.clone()))
                        }),
                ),
        )
        .child(
            div()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    transcript::words("assistant-open-steps", "Open the page")
                        .on_click(move |_, _, cx| cx.open_url(&link)),
                )
                .child(again),
        )
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;
    use graft_core::host::Card;

    fn pc(gib: u64) -> Pc {
        let card = Card {
            name: "NVIDIA GeForce RTX 4090".into(),
            total: gib << 30,
        };
        Pc::with(vec![card], 64 << 30)
    }

    #[test]
    fn where_memory_ran_out_the_next_model_that_runs_well_here_is_offered() {
        let id = |m: Option<&Model>| m.map(|m| m.id.clone());
        assert_eq!(
            id(smaller(&pc(24), Some("qwen3.8-27b"))),
            Some("qwen3.5-9b-q8".into())
        );
        assert_eq!(
            id(smaller(&pc(12), Some("qwen3.5-9b"))),
            Some("qwen3.5-4b".into())
        );
        // The smallest has none below it.
        assert_eq!(id(smaller(&pc(8), Some("qwen3.5-4b"))), None);
        // A file of the user's own: the best model of the list that runs well.
        assert!(smaller(&pc(24), None).is_some());
    }
}
