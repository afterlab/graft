//! Window > Plugins and the missing-plugins prompt.
//!
//! The Plugins window lists every plugin (built-in, from plugin folders, installed by the user) with
//! its source, version and commit, and installs from git: paste a URL or git path, list its tags,
//! pick one, see repository, version and exact commit, then Install. Git plugins can be updated to
//! the newest version their request allows, pinned at a version, or removed. Opening a workflow whose
//! recorded plugins (`requires.plugins`) are missing or different shows one prompt listing them with
//! Install. Installing third-party code is always asked first; nothing installs on its own.
//!
//! Built so a fuller Plugins window can grow from it: [`PluginsWindow`] keeps the state and the
//! engine calls, `view` only draws, and sections are separate functions.

mod prompt;
mod reload;
mod review;
mod sections;
mod shell;
mod view;
mod window;

pub use prompt::{PluginPrompt, PromptEvent};

/// What an install or update tells the user when it restarted Python workers: their models are gone
/// from memory, so the next run loads them again.
pub(crate) fn unloaded_note(report: &graft_core::ReloadReport) -> &'static str {
    if report.restarted_workers.is_empty() {
        ""
    } else {
        " Models were unloaded to load the new plugin."
    }
}
pub use window::{PluginsEvent, PluginsWindow};
