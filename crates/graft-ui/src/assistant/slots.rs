//! The places in the panel that other parts of the assistant fill. Each is one function over the panel, called by
//! the transcript or the box; what stands here works by itself until then.
//!
//! | Slot | Where | What stands here |
//! |---|---|---|
//! | [`model_button`] | under the box, left | the model's name; a skeleton until it is known |
//! | [`switch_model`] | beside "This model cannot see pictures." | nothing |
//! | [`first_screen`] | instead of the starters when no model can answer | the sentence that says why |
//! | [`question`] | a row of the transcript | a line; the window's dialog asks |
//! | [`run_card`] | a row of the transcript | the run's line, and its pictures |
//! | [`trouble`] | a row of the transcript, after a failure | the sentence and one button |
//! | [`chats`] | the clock button in the header | a menu of the workflow's chats |

use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::chats::{Failure, Help, ToolState, ToolUse};
use graft_tokens as tk;

use super::panel::AssistantPanel;
use super::rows::Row;
use super::transcript;
use crate::icons::{Icon, icon};
use crate::popup::{self, Item};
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

/// The turn waits for the user's answer (`State::Question`; `Talk::answer`).
pub(super) fn question(_: &AssistantPanel, _: &mut Cx) -> AnyElement {
    transcript::line(Icon::Info, "Waiting for your answer", false).into_any_element()
}

/// A run the assistant started.
pub(super) fn run_card(
    panel: &AssistantPanel,
    row: &Row,
    run: &ToolUse,
    cx: &mut Cx,
) -> AnyElement {
    let side = theme::px_size(tk::Size::ChatPicture);
    let pictures = match run.state {
        ToolState::Done => panel.outputs.read(cx).pictures_of(&run.jobs),
        _ => Vec::new(),
    };
    let running = run.state == ToolState::Running;
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .child(panel.tool_line(row, run, cx))
        .when(running, |card| {
            // Where the first picture will be.
            let empty = Skeleton::new().size(side);
            card.child(empty.rounded(theme::px_radius(tk::Radius::Medium)))
        })
        .when(!pictures.is_empty(), |card| {
            card.child(transcript::picture_row(&pictures, &row.key.turn))
        })
        .into_any_element()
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

/// The chats of the workflow on screen, at `at`.
pub(super) fn chats(
    panel: &mut AssistantPanel,
    at: Point<Pixels>,
    window: &mut Window,
    cx: &mut Cx,
) {
    let (Some(assistant), Some(talk), Some(now)) = (&panel.assistant, &panel.talk, &panel.shown)
    else {
        return;
    };
    let (assistant, graph) = (assistant.clone(), now.chat.head.graph.clone());
    let (here, free) = (talk.chat_id(), !panel.running());
    // The list reads the first lines of many files.
    let read = crate::rt::spawn(async move {
        let mut all = assistant.chats(&graph);
        all.retain(|head| head.graph == graph);
        all
    });
    cx.spawn_in(window, async move |this, cx| {
        let Ok(mine) = read.recv().await else { return };
        let items = mine.into_iter().map(|head| {
            let (me, id) = (this.clone(), head.id.clone());
            let title = match head.title.is_empty() {
                true => "New chat".to_owned(),
                false => head.title,
            };
            Item::new(title, move |_, cx| {
                me.update(cx, |this, cx| this.open_chat(&id, cx)).ok();
            })
            .checked(head.id == here)
            .enabled(free)
        });
        let mut items: Vec<Item> = items.collect();
        if items.is_empty() {
            items.push(Item::new("No earlier chats", |_, _| {}).enabled(false));
        }
        cx.update(|window, cx| popup::open(items, at, window, cx))
            .ok();
    })
    .detach();
}
