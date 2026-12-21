//! Models and the first steps in the Assistant: the picker under the box, the first screen for a PC that has no model
//! yet (the Python parts and the model in one question), the sentences of a failure, and the choice written into the
//! config. The slots of `assistant::slots` call into here; the rest of the panel does not know of it.
//!
//! | Module | Role |
//! |---|---|
//! | `hub` | what this PC has, what downloads, how far the Python parts are, the choice (one per window) |
//! | `list` | the rows of the picker and their order (pure) |
//! | `words` | the sentences: fit, sizes, time left (pure) |
//! | `config` | the choice in `[assistant]` of the config file |
//! | `view` | the button under the box and the picker over it |
//! | `first` | the first screen |
//! | `trouble` | what a failed turn offers |

mod config;
#[cfg(feature = "dev")]
pub mod demo;
mod first;
mod hub;
mod list;
#[cfg(test)]
mod tests;
mod trouble;
mod view;
mod words;

pub(super) use first::first_screen;
pub(super) use hub::{Hub, HubEvent};
pub(super) use trouble::trouble;
pub(super) use view::{model_button, switch_model};
