//! What a media entity tells the node or panel that hosts it (contract control-media.md §10).

use std::path::PathBuf;

use super::{compare::CompareMode, stems::StemMix};

#[derive(Clone, Debug, PartialEq)]
pub enum MediaEvent {
    /// The user picked another compare mode in the mode switcher (the host sets the node's `mode` input).
    ModeChanged(CompareMode),
    /// A file was picked or dropped on a loader widget.
    FileChosen(PathBuf),
    /// A live take has been heard up to `position` (seconds); `playing`: it goes on.
    Heard { position: f64, playing: bool },
    /// Something is done that the user should read (a take was saved).
    Notice(String),
    /// Something the user should see went wrong (the viewer also says so itself).
    Error(String),
    /// The user dragged a region on an audio waveform (seconds): the host writes the node's
    /// `TimeRange` inputs or `AudioRange` view inputs, both in one edit.
    RangeChanged { start: f64, end: f64 },
    /// "Apply" in a stems view: the mix of the lanes that are heard, to be written as nodes.
    ApplyStems(Vec<StemMix>),
}
