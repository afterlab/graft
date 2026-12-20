//! The places in the panel that other parts of the assistant fill. Each is one function over the panel, called by
//! the transcript or the box; what stands here works by itself until then.
//!
//! | Slot | Where | What stands here |
//! |---|---|---|
//! | [`model_button`] | under the box, left | the model's name; a skeleton until it is known |
//! | [`switch_model`] | beside "This model cannot see pictures." | nothing |
//! | [`first_screen`] | instead of the starters when no model can answer | the sentence that says why |
//! | [`question`] | a row of the transcript | a card (`cards`); the window's dialog stays away while it is shown |
//! | [`run_card`] | a row of the transcript | a run with its progress and results, or the progress of a preparation (`cards`) |
//! | [`trouble`] | a row of the transcript, after a failure | the sentence and one button |
//! | [`chats`] | the clock button in the header | the history of chats (`history`) |

use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::*;
use graft_assistant::chats::{Failure, Help, ToolUse};
use graft_tokens as tk;

use super::panel::AssistantPanel;
use super::rows::Row;
use super::{cards, transcript};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};

type Cx<'a> = Context<'a, AssistantPanel>;

/// The model that answers.
pub(super) fn model_button(panel: &AssistantPanel, _: &mut Cx) -> AnyElement {
    let name = match &panel.model {
        None => {
            return Skeleton::new()
                .w(theme::px_size(tk::Size::ChatDetailLabel))
                .h(theme::px_size(tk::Size::IconSmall))
                .rounded(theme::px_radius(tk::Radius::Small))
                .into_any_element();
        }
        Some(Ok(model)) => model.title.clone(),
        Some(Err(_)) => "No model yet".into(),
    };
    div()
        .min_w_0()
        .truncate()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(name)
        .into_any_element()
}

/// Offers a model that can see the pictures in the box.
pub(super) fn switch_model(_: &AssistantPanel, _: &mut Cx) -> Option<AnyElement> {
    None
}

/// No model can answer: `why` is the sentence of `Assistant::model`.
pub(super) fn first_screen(_: &AssistantPanel, why: &str, _: &mut Cx) -> AnyElement {
    div()
        .size_full()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(theme::px_space(tk::Space::M))
        .px(theme::px_space(tk::Space::Xl))
        .text_center()
        .child(icon(Icon::Chat, tk::Size::IconLarge, tk::ColorRole::Muted))
        .child(
            div()
                .type_role(tk::TypeRole::Title)
                .child("Ask for a workflow, or a change to this one"),
        )
        .child(
            div()
                .type_role(tk::TypeRole::Read)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(why.to_owned()),
        )
        .into_any_element()
}

/// The turn waits for the user's answer (`State::Question`; `Talk::answer`): a card in place of the next line.
pub(super) fn question(panel: &mut AssistantPanel, cx: &mut Cx) -> AnyElement {
    cards::question(panel, cx)
}

/// A run the assistant started, or the preparation of a workflow it began.
pub(super) fn run_card(
    panel: &mut AssistantPanel,
    row: &Row,
    run: &ToolUse,
    cx: &mut Cx,
) -> AnyElement {
    match &run.preparation {
        Some(id) => cards::progress(panel, id, cx),
        None => cards::run(panel, row, run, cx),
    }
}

/// The turn ended with a failure.
pub(super) fn trouble(_: &AssistantPanel, failure: &Failure, cx: &mut Cx) -> AnyElement {
    let button = match failure.help {
        Help::SetUp => {
            transcript::words("assistant-set-up", "Set up Python").on_click(|_, window, cx| {
                window.dispatch_action(Box::new(crate::actions::ShowSetup), cx)
            })
        }
        _ => transcript::words("assistant-try-again", "Try again")
            .on_click(cx.listener(|this, _, window, cx| this.go_on(window, cx))),
    };
    transcript::card()
        .child(icon(
            Icon::ErrorCircle,
            tk::Size::ChatIcon,
            tk::ColorRole::Error,
        ))
        .child(transcript::card_text(failure.message.clone()))
        .child(button)
        .into_any_element()
}

/// The clock button: the history of chats, over the transcript.
pub(super) fn chats(panel: &mut AssistantPanel, cx: &mut Cx) {
    panel.toggle_history(cx);
}
