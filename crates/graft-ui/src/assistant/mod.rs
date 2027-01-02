//! The Assistant panel: the chat about the workflow on screen, on the surface of `graft_assistant`.
//!
//! | Module | Role |
//! |---|---|
//! | `panel` | the panel and its state: which talk it shows, what came of it, what a screen reader hears |
//! | `rows` | a chat as the rows of the transcript (pure) |
//! | `transcript` | how each row looks |
//! | `lines` | the words for what the assistant does and changed (pure) |
//! | `links` | node titles in an answer as links (pure) |
//! | `room` | the room under the last message, the newest question at the top (pure) |
//! | `attach` | what can be attached, its tiles, the large view, the target of a drag |
//! | `composer` | the message box: writing, pictures, "@", sending, changing a message |
//! | `slots` | the places other parts of the assistant fill: the model's button, the first screen, questions, run cards, chats |
//! | `cards` | questions, the list of what a workflow needs and its progress, a run with its results |
//! | `history` | the list of earlier chats: open, rename, delete |
//! | `entry` | the ways into the chat from elsewhere: a node, an error, "install what this needs" |
//! | `models` | the model picker, the first screen, the sentences of a failure, the choice in the config (what the first four slots show) |

pub(crate) mod attach;
pub(crate) mod cards;
mod composer;
mod entry;
mod history;
mod lines;
mod links;
mod models;
mod named;
mod panel;
mod room;
mod rows;
mod slots;
#[cfg(test)]
mod tests;
mod transcript;

pub use attach::drop_results;
pub(crate) use cards::asset::pictures as asset_pictures;
pub use entry::{Ask, ask};
pub(crate) use lines::given;
pub use panel::AssistantPanel;

/// Development builds: the state of the downloads for a picture (`dev_app --assistant-demo SCENE`).
#[cfg(feature = "dev")]
pub use models::demo::set as demo_scene;

use gpui_kit::*;
use graft_assistant::{Assistant, models::Choice};
use graft_core::LocalEngine;
use std::sync::Arc;

/// The assistant of the app: there is one, whatever shows it.
struct Shared(Assistant);
impl Global for Shared {}

/// The workflow whose chat works now, whatever tab is on screen: its tab and the status bar's button show it.
pub struct Working(pub Option<graft_core::DocId>);
impl Global for Working {}

/// The workflow whose chat works now.
pub fn working(cx: &App) -> Option<graft_core::DocId> {
    cx.try_global::<Working>().and_then(|w| w.0.clone())
}

/// A mark that breathes while something goes on (still when the system asks for reduced motion).
pub fn pulse(mark: Svg, id: impl Into<ElementId>) -> impl IntoElement {
    let slow = graft_tokens::activity::PULSE_PERIOD;
    mark.with_animation(
        id,
        Animation::new(slow)
            .repeat()
            .with_easing(pulsating_between(0.35, 1.0)),
        |mark, level| mark.opacity(level),
    )
}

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
