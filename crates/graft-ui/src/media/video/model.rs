//! The player's plain data: what it plays, its state, where it sits and its present-time readings.

use std::{path::PathBuf, time::Instant};

use graft_tokens as tk;

/// A file to play, with the poster PNG the producer wrote next to it (`meta.poster`), if any.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoSource {
    pub path: PathBuf,
    pub poster: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayerState {
    /// Probing the file and decoding the poster.
    Loading,
    /// Probed; showing the poster or a still frame.
    Ready,
    /// Play was asked for but all decoders are busy: the poster stays until a permit frees up.
    Queued,
    Playing,
    Paused,
    /// Reached the end without looping.
    Ended,
    Failed,
}

/// Where the player sits: its width and tallest picture in design px, and the canvas zoom around it
/// (1 outside the canvas). Decodes run at `width × zoom × window scale` device pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerLayout {
    pub width: f32,
    pub max_height: f32,
    pub zoom: f32,
    /// The player's whole height when its node was sized by hand: the picture takes what the
    /// transport leaves, the frame letterboxed in it. `None`: the clip's aspect decides.
    pub fill: Option<f32>,
    /// In a panel (the Outputs viewer): the whole height the player fills. The picture is centred in
    /// what the transport leaves and the transport sits on the bottom edge. `None`: as tall as its parts.
    pub stage: Option<f32>,
}

impl PlayerLayout {
    /// The node-body size: a card's width less its padding, pictures up to the node preview height.
    pub fn node_body() -> Self {
        let inset = tk::space(tk::Space::S) * 2.0;
        Self {
            width: tk::size(tk::Size::NodeCardWidth) - inset,
            max_height: tk::size(tk::Size::NodePreviewMax),
            zoom: 1.0,
            fill: None,
            stage: None,
        }
    }

    /// The dock size: a panel's width less its padding, any picture height.
    pub fn dock() -> Self {
        let inset = tk::space(tk::Space::M) * 2.0;
        Self {
            width: crate::media::dock_width() - inset,
            max_height: f32::MAX,
            zoom: 1.0,
            fill: None,
            stage: None,
        }
    }
}

/// Present-time readings for the lab's playback log.
#[derive(Clone, Debug, Default)]
pub struct PresentStats {
    pub presented: u64,
    pub dropped: u64,
    pub loops: u64,
    pub last_present: Option<Instant>,
    /// Intervals between presents since the last [`super::VideoPlayer::take_intervals`] (seconds).
    pub intervals: Vec<f64>,
    /// While the audio output is the clock: audio position minus frame time at each present
    /// (seconds; positive = the picture is late), since the last [`super::VideoPlayer::take_drift`].
    pub drift: Vec<f64>,
}
