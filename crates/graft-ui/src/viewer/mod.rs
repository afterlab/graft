//! The Outputs panel (right sidebar): the finished outputs and their manifests, the viewer with
//! compare modes (side by side, wipe, difference), manifest diff, PNG drop that restores
//! the graph, the mask painter, and "open with the system app" for outputs without a viewer.
//!
//! Outputs come from the engine's `OutputRecord`s (job-finished events), from the outputs folder, and
//! from files opened or dropped. The panel reports what the rest of the app must act on as
//! [`ViewerEvent`]s; it never edits a graph itself.

mod actions;
mod arrange;
mod clipboard;
mod full;
mod grid;
mod guides;
pub(crate) mod item;
mod keys;
pub(crate) mod manifest_diff;
mod mask;
mod options;
pub(crate) mod overlay;
pub(crate) mod route;
mod panel;
mod scopes;
mod split;
mod pixel_diff;
mod pixels;
pub mod png_meta;
mod render;
mod surface;
mod table;
mod thumbs;
mod transfer;
#[cfg(test)]
pub(crate) mod made_up;
pub(crate) mod trash;
pub(crate) mod ui;
mod views;

#[cfg(feature = "dev")]
pub use item::sidecar_of;
pub(crate) use item::thumb_of;
pub use keys::install_keys;
#[cfg(feature = "dev")]
pub use options::{ViewerOptions, configure};
pub use panel::{OutputsPanel, ViewerEvent};
#[cfg(feature = "dev")]
pub use panel::ViewMode;
