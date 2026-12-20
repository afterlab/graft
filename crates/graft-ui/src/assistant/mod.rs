//! The Assistant panel: the chat about the workflow on screen, on the surface of `graft_assistant`.
//!
//! | Module | Role |
//! |---|---|
//! | `panel` | the panel and its state: which talk it shows, what came of it, what a screen reader hears |
//! | `rows` | a chat as the rows of the transcript (pure) |
//! | `transcript` | how each row looks |
//! | `lines` | the words for what the assistant does and changed (pure) |
//! | `links` | node titles in an answer as links (pure) |
//! | `composer` | the message box: writing, pictures, "@", sending, changing a message |
//! | `slots` | the places other parts of the assistant fill: the model's button, the first screen, questions, run cards, chats |
//! | `models` | the model picker, the first screen, the sentences of a failure, the choice in the config (what the first four slots show) |

mod composer;
mod lines;
mod links;
mod models;
mod panel;
mod rows;
mod slots;
#[cfg(test)]
mod tests;
mod transcript;

pub use panel::AssistantPanel;

/// Development builds: the state of the downloads for a picture (`dev_app --assistant-demo SCENE`).
#[cfg(feature = "dev")]
pub use models::demo::set as demo_scene;

use gpui_kit::{App, Global};
use graft_assistant::{Assistant, models::Choice};
use graft_core::LocalEngine;
use std::sync::Arc;

/// The assistant of the app: there is one, whatever shows it.
struct Shared(Assistant);
impl Global for Shared {}

/// The app's assistant, made at the first call.
pub fn shared(engine: &Arc<LocalEngine>, cx: &mut App) -> Assistant {
    if let Some(there) = cx.try_global::<Shared>() {
        return there.0.clone();
    }
    let choice = Choice::from(&engine.config.assistant);
    let made = Assistant::new(engine.clone(), choice);
    share(made.clone(), cx);
    made
}

/// Uses this one from now on: a development build's recorded answers, a test's.
pub fn share(assistant: Assistant, cx: &mut App) {
    cx.set_global(Shared(assistant));
}
