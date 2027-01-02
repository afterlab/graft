//! One file in a still viewer: its source, what has been loaded and where the viewer sits.

use graft_tokens as tk;

use super::{image::Tex, json::JsonTree, text::TextData, value::ValueData};
use crate::media::kind::{MediaKind, MediaSource};

/// Where the viewer sits: its width and tallest picture in design px, and whether it is the dock size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StillLayout {
    pub width: f32,
    pub max_height: f32,
    pub dock: bool,
    /// The viewer's whole height when its node was sized by hand: the selected item takes what the
    /// caption and the strip leave, a picture letterboxed in it. `None`: heights follow the files.
    pub fill: Option<f32>,
}

impl StillLayout {
    /// The node-body size: a card's width less its padding, pictures up to the node preview height.
    pub fn node_body() -> Self {
        Self {
            width: tk::size(tk::Size::NodeCardWidth) - tk::space(tk::Space::S) * 2.0,
            max_height: tk::size(tk::Size::NodePreviewMax),
            dock: false,
            fill: None,
        }
    }

    /// The dock size: the right dock's default width less its padding, any picture height.
    pub fn dock() -> Self {
        Self {
            width: crate::media::dock_width() - tk::space(tk::Space::M) * 2.0,
            max_height: f32::MAX,
            dock: true,
            fill: None,
        }
    }

    /// Text lines or tree rows visible before the view scrolls.
    pub fn view_rows(&self) -> usize {
        if self.dock { 24 } else { 12 }
    }
}

/// The full view of an item.
pub enum Full {
    /// Not requested (or released: a hidden or compact viewer holds no full texture).
    Idle,
    Loading,
    Pic(Tex),
    Text(TextData),
    Json(JsonTree),
    Value(ValueData),
    /// It would not load (the reason is in the log).
    Failed,
}

/// The small picture of an item (compact level of detail, list tiles).
pub enum Poster {
    Idle,
    Loading,
    Ready(Tex),
    /// Decoding failed or the kind has none.
    Missing,
}

pub struct Item {
    pub source: MediaSource,
    pub kind: MediaKind,
    /// File size from the file system, to size a text view before it is read.
    pub bytes: u64,
    pub poster: Poster,
    pub full: Full,
    /// The picture drawn here before, until the poster or the full view of this file is read: another result, or the
    /// same one at another size.
    pub stale: Option<Tex>,
}

impl Item {
    pub fn new(source: MediaSource) -> Self {
        let bytes = std::fs::metadata(&source.path).map_or(0, |m| m.len());
        Self {
            kind: source.kind(),
            source,
            bytes,
            poster: Poster::Idle,
            full: Full::Idle,
            stale: None,
        }
    }

    /// Picture size: the file's metadata, else what the decoder reported.
    pub fn dims(&self) -> Option<(u32, u32)> {
        if let (Some(w), Some(h)) = (
            self.source.meta_u32("width"),
            self.source.meta_u32("height"),
        ) {
            return Some((w, h));
        }
        match (&self.full, &self.poster) {
            (Full::Pic(t), _) | (_, Poster::Ready(t)) => Some(t.original),
            _ => self.stale.as_ref().map(|t| t.original),
        }
    }

    /// Takes the picture that is drawn, to keep it on screen while another one is read.
    pub fn take_shown(&mut self) -> Option<Tex> {
        if let Full::Pic(t) = std::mem::replace(&mut self.full, Full::Idle) {
            return Some(t);
        }
        match std::mem::replace(&mut self.poster, Poster::Idle) {
            Poster::Ready(t) => Some(t),
            _ => self.stale.take(),
        }
    }

    /// The texture to draw at the current detail: the full one, else the poster.
    pub fn texture(&self, prefer_poster: bool) -> Option<&Tex> {
        let full = match &self.full {
            Full::Pic(t) => Some(t),
            _ => None,
        };
        let poster = match &self.poster {
            Poster::Ready(t) => Some(t),
            _ => None,
        };
        let now = if prefer_poster { poster.or(full) } else { full.or(poster) };
        now.or(self.stale.as_ref())
    }
}
