//! What a media entity tells the node or panel that hosts it (contract control-media.md §10).

use std::path::PathBuf;

use super::compare::CompareMode;

#[derive(Clone, Debug, PartialEq)]
pub enum MediaEvent {
    /// The user picked another compare mode in the mode switcher (the host sets the node's `mode` input).
    ModeChanged(CompareMode),
    /// A file was picked or dropped on a loader widget.
    FileChosen(PathBuf),
    /// Something the user should see went wrong (the viewer also says so itself).
    Error(String),
}
