//! Approval dialogs (A7). The app engine queues every risky action (downloads, installs, environment
//! syncs, side-effect nodes, pickle model files) and waits for the user. `ApprovalCenter` shows the
//! request as a modal that names who asked and the exact action, with Deny as the default; "Remember"
//! is written by the engine only for an approval. A second view lists what was remembered and lets the
//! user forget it. The center sits on top of the whole window.

mod center;
mod text;
mod view;

pub use center::ApprovalCenter;
pub use text::{ApprovalText, describe};
