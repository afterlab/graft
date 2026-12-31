//! Media for the UI (contract control-media.md §7, §9, §10): ffmpeg discovery, bounded probes and the
//! video player. Decoding runs in child processes and threads, never on the UI thread; frames are
//! decoded at display size and shown as `RenderImage`s that are released with `drop_image`.

pub mod audio;
pub mod clock;
pub mod compare;
pub mod event;
pub mod ffmpeg;
pub mod kind;
pub mod material;
pub mod mesh;
pub mod node;
pub mod pool;
pub mod probe;
pub mod splat;
pub mod stems;
pub mod still;
pub mod svg;
pub mod video;
pub(crate) mod widgets;
pub use widgets::{RowExtra, dock_width};

pub use clock::PlaybackClock;
pub use compare::{CompareMedia, CompareMode, CompareView};
pub use event::MediaEvent;
pub use ffmpeg::{MediaConfig, ffmpeg};
pub use node::{FrameRange, LiveParts, MediaViewer, NodeMedia};
#[cfg(feature = "dev")]
pub use node::MediaHost;
pub use kind::{MediaKind, MediaSource};
pub(crate) use kind::{kind_for, mime_for_file};
pub use still::StillViewer;
#[cfg(feature = "dev")]
pub use still::StillLayout;
pub use probe::{VideoInfo, probe};

use std::fmt;

/// Every failure of the media layer, worded for the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MediaError {
    /// No ffmpeg (or ffprobe) binary was found; names the config key that sets it.
    Missing {
        tool: &'static str,
        config_key: &'static str,
    },
    /// The binary could not be started.
    Spawn { tool: &'static str, reason: String },
    /// ffmpeg / ffprobe ran but failed; carries the captured stderr.
    Failed { tool: &'static str, stderr: String },
    /// The file is not a media file this player accepts (no video stream, out of bounds).
    Unsupported(String),
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MediaError::Missing { tool, config_key } => write!(
                f,
                "{tool} was not found: set `{config_key}` in the config, the GRAFT_{} environment variable, or put {tool} on PATH",
                tool.to_ascii_uppercase()
            ),
            MediaError::Spawn { tool, reason } => {
                write!(f, "{tool} could not be started: {reason}")
            }
            MediaError::Failed { tool, stderr } => write!(f, "{tool} failed: {}", stderr.trim()),
            MediaError::Unsupported(why) => write!(f, "unsupported media: {why}"),
        }
    }
}

impl std::error::Error for MediaError {}
