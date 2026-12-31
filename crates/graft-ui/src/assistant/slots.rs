//! The places in the panel that other parts of the assistant fill. Each is one function over the panel, called by
//! the transcript or the box; what stands here works by itself until then.
//!
//! | Slot | Where | What stands here |
//! |---|---|---|
//! | [`model_button`] | under the box, left | the model's name and the picker (`models`); a skeleton until it is known |
//! | [`switch_model`] | beside "… cannot see pictures." | a model that is ready and can, else the picker |
//! | [`first_screen`] | instead of the starters when no model can answer | the recommended model and the Python parts in one card |
//! | [`question`] | a row of the transcript | a card (`cards`); the window's dialog stays away while it is shown |
//! | [`run_card`] | a row of the transcript | a run with its progress and results, or the progress of a preparation (`cards`) |
//! | [`trouble`] | a row of the transcript, after a failure | the sentence and the button that helps (`models`) |
//! | [`chats`] | the clock button in the header | the history of chats (`history`) |

use gpui_kit::*;
use graft_assistant::chats::{Failure, ToolUse};

use super::cards;
use super::models;
use super::panel::AssistantPanel;
use super::rows::Row;

type Cx<'a> = Context<'a, AssistantPanel>;

/// The model that answers, and the picker that opens from it (`models`).
pub(super) fn model_button(panel: &AssistantPanel, window: &Window, cx: &mut Cx) -> AnyElement {
    models::model_button(panel, window, cx)
}

/// Offers a model that can see the pictures in the box.
pub(super) fn switch_model(panel: &AssistantPanel, cx: &mut Cx) -> Option<AnyElement> {
    models::switch_model(panel, cx)
}

/// No model can answer: `why` is the sentence of `Assistant::model`. The recommended model and the Python parts in one
/// card, or what to do on a PC without an NVIDIA card (`models`).
pub(super) fn first_screen(panel: &AssistantPanel, why: &str, cx: &mut Cx) -> AnyElement {
    models::first_screen(panel, why, cx)
}

/// The turn waits for the user's answer (`State::Question`; `Talk::answer`): a card in place of the next line.
pub(super) fn question(panel: &mut AssistantPanel, window: &mut Window, cx: &mut Cx) -> AnyElement {
    cards::question(panel, window, cx)
}

/// A run the assistant started, or the preparation of a workflow it began.
pub(super) fn run_card(
    panel: &mut AssistantPanel,
    row: &Row,
    run: &ToolUse,
    window: &mut Window,
    cx: &mut Cx,
) -> AnyElement {
    if !run.assets.is_empty() {
        return cards::asset(panel, row, run, window, cx);
    }
    match &run.preparation {
        Some(id) => cards::progress(panel, id, cx),
        None => cards::run(panel, row, run, cx),
    }
}

/// The turn ended with a failure (`models`).
pub(super) fn trouble(panel: &AssistantPanel, failure: &Failure, cx: &mut Cx) -> AnyElement {
    models::trouble(panel, failure, cx)
}

/// The clock button: the history of chats, over the transcript.
pub(super) fn chats(panel: &mut AssistantPanel, cx: &mut Cx) {
    panel.toggle_history(cx);
}
