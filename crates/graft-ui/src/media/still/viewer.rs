//! The still viewer entity: one or a list of files shown by kind (picture, mask, latent preview, text,
//! JSON tree, value summary). Decoding and reading run on media workers; textures are released with
//! `drop_image` when replaced, hidden or at the compact level of detail.

use std::sync::Arc;

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    image::{self, Decoded, FULL_SIDE, POSTER_SIDE, Tex},
    item::{Full, Item, Poster, StillLayout},
    json, size, text, value,
};
use crate::canvas::viewport::Lod;
use crate::media::kind::{MediaKind, MediaSource};

/// Files of a list kept; the rest are counted.
pub const MAX_LIST: usize = 64;

enum Loaded {
    Pic(Decoded),
    Text(text::TextData),
    Json(json::JsonTree),
    Value(value::ValueData),
}

enum Event {
    Poster {
        generation: u64,
        index: usize,
        result: Result<Decoded, String>,
    },
    Full {
        generation: u64,
        index: usize,
        result: Result<Loaded, String>,
    },
}

pub struct StillViewer {
    pub(super) layout: StillLayout,
    pub(super) lod: Lod,
    visible: bool,
    pub(super) items: Vec<Item>,
    /// Files past `MAX_LIST` that are not shown.
    pub(super) omitted: usize,
    pub(super) selected: usize,
    generation: u64,
    /// The side posters are decoded at: the larger the node, the larger the poster (see `image::poster_side`).
    poster_side: u32,
    pub(super) retired: Vec<Arc<RenderImage>>,
    events: async_channel::Sender<Event>,
    _listen: Task<()>,
    _release: Subscription,
}

impl StillViewer {
    pub fn new(layout: StillLayout, cx: &mut Context<Self>) -> Self {
        let (events, rx) = async_channel::unbounded::<Event>();
        let listen = cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this.update(cx, |v, cx| v.on_event(event, cx)).is_err() {
                    break;
                }
            }
        });
        Self {
            layout,
            lod: Lod::Full,
            visible: true,
            items: Vec::new(),
            omitted: 0,
            selected: 0,
            generation: 0,
            poster_side: POSTER_SIDE,
            retired: Vec::new(),
            events,
            _listen: listen,
            _release: cx.on_release(|v, cx| {
                v.retire_all();
                for image in v.retired.drain(..) {
                    cx.drop_image(image, None);
                }
            }),
        }
    }

    /// Show these files (one: its viewer; several: a strip with the selected item large).
    pub fn set_sources(&mut self, sources: Vec<MediaSource>, cx: &mut Context<Self>) {
        self.retire_all();
        self.generation += 1;
        self.omitted = sources.len().saturating_sub(MAX_LIST);
        self.items = sources.into_iter().take(MAX_LIST).map(Item::new).collect();
        self.selected = 0;
        self.ensure_loaded();
        cx.notify();
    }

    pub fn set_lod(&mut self, lod: Lod, cx: &mut Context<Self>) {
        if self.lod != lod {
            self.lod = lod;
            self.ensure_loaded();
            cx.notify();
        }
    }

    /// The posters must be at least `side` wide where the files are: the ones held at a smaller side are decoded again.
    pub(super) fn want_poster_side(&mut self, side: u32) {
        if side <= self.poster_side {
            return;
        }
        self.poster_side = side;
        for item in &mut self.items {
            if let Poster::Ready(t) = std::mem::replace(&mut item.poster, Poster::Idle) {
                self.retired.push(t.image);
            }
        }
        self.ensure_loaded();
    }

    /// Hidden or culled viewers give their textures back; showing loads them again.
    pub fn set_visible(&mut self, visible: bool, cx: &mut Context<Self>) {
        if self.visible != visible {
            self.visible = visible;
            self.ensure_loaded();
            cx.notify();
        }
    }

    #[cfg(feature = "dev")]
    pub fn visible(&self) -> bool {
        self.visible
    }

    pub fn select(&mut self, index: usize, cx: &mut Context<Self>) {
        if index < self.items.len() && index != self.selected {
            self.selected = index;
            self.ensure_loaded();
            cx.notify();
        }
    }

    #[cfg(any(test, feature = "dev"))]
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// Textures this viewer holds: (full-size, posters). A hidden or compact viewer holds no full-size one.
    #[cfg(feature = "dev")]
    pub fn held_textures(&self) -> (usize, usize) {
        let full = self
            .items
            .iter()
            .filter(|i| matches!(i.full, Full::Pic(_)))
            .count();
        let poster = self
            .items
            .iter()
            .filter(|i| matches!(i.poster, Poster::Ready(_)))
            .count();
        (full, poster)
    }

    #[cfg(feature = "dev")]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[cfg(feature = "dev")]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn set_layout(&mut self, layout: StillLayout, cx: &mut Context<Self>) {
        self.layout = layout;
        cx.notify();
    }

    /// The width and the hand-set whole height (`StillLayout::fill`) the viewer lays out at.
    pub fn set_frame(&mut self, width: f32, fill: Option<f32>, cx: &mut Context<Self>) {
        if self.layout.width != width || self.layout.fill != fill {
            self.layout.width = width;
            self.layout.fill = fill;
            cx.notify();
        }
    }

    /// Height of what is not the selected item's view: its caption and the strip of a list.
    pub fn overhead(&self) -> f32 {
        let Some(item) = self.items.get(self.selected) else {
            return 0.0;
        };
        let caption = if size::caption(item, &self.layout).is_some() {
            size::caption_height()
        } else {
            0.0
        };
        let strip = if self.items.len() > 1 {
            tk::space(tk::Space::Xs) + size::strip_height()
        } else {
            0.0
        };
        caption + strip
    }

    /// Height of the selected item's view: from the file at the layout width, or what a hand-set
    /// height leaves.
    pub(super) fn stage_height(&self, item: &Item) -> f32 {
        match self.layout.fill {
            Some(total) => (total - self.overhead()).max(size::row_height()),
            None => size::body_height(item, &self.layout, self.layout.width),
        }
    }

    /// Height in design px at `width`, from tokens and file metadata (contract §10), or the
    /// hand-set height.
    pub fn preferred_height(&self, width: f32) -> f32 {
        if let Some(total) = self.layout.fill {
            return total.max(self.overhead() + size::row_height());
        }
        let Some(item) = self.items.get(self.selected) else {
            return size::row_height() * 2.0;
        };
        let large = size::item_height(item, &self.layout, width);
        if self.items.len() > 1 {
            large + tk::space(tk::Space::Xs) + size::strip_height()
        } else {
            large
        }
    }

    pub fn toggle_fold(&mut self, path: &[u32], cx: &mut Context<Self>) {
        if let Some(Full::Json(tree)) = self.items.get_mut(self.selected).map(|i| &mut i.full) {
            tree.toggle(path);
            cx.notify();
        }
    }

    fn retire(&mut self, tex: Tex) {
        self.retired.push(tex.image);
    }

    pub(super) fn retire_all(&mut self) {
        for mut item in std::mem::take(&mut self.items) {
            if let Full::Pic(t) = std::mem::replace(&mut item.full, Full::Idle) {
                self.retire(t);
            }
            if let Poster::Ready(t) = std::mem::replace(&mut item.poster, Poster::Idle) {
                self.retire(t);
            }
        }
    }

    /// Request what the current detail, selection and visibility need; release what they do not.
    fn ensure_loaded(&mut self) {
        let (lod, visible, selected) = (self.lod, self.visible, self.selected);
        let mut retired = Vec::new();
        for (index, item) in self.items.iter_mut().enumerate() {
            let is_selected = index == selected;
            let picture = item.kind.is_picture();
            let want_full =
                is_selected && visible && lod != Lod::Silhouette && (!picture || lod == Lod::Full);
            if picture && !want_full && matches!(item.full, Full::Pic(_))
                && let Full::Pic(t) = std::mem::replace(&mut item.full, Full::Idle) {
                    retired.push(t.image);
                }
            if want_full
                && matches!(item.full, Full::Idle)
                && !matches!(
                    item.kind,
                    MediaKind::Video | MediaKind::Audio | MediaKind::Unknown
                )
            {
                item.full = Full::Loading;
                request_full(
                    self.events.clone(),
                    self.generation,
                    index,
                    item.kind,
                    item.source.path.clone(),
                );
            }
            let want_poster = picture && visible && lod != Lod::Silhouette;
            if want_poster && matches!(item.poster, Poster::Idle) {
                item.poster = Poster::Loading;
                request_poster(
                    self.events.clone(),
                    self.generation,
                    index,
                    item.kind,
                    item.source.path.clone(),
                    self.poster_side,
                );
            }
        }
        self.retired.extend(retired);
    }

    fn on_event(&mut self, event: Event, cx: &mut Context<Self>) {
        match event {
            Event::Poster {
                generation,
                index,
                result,
            } if generation == self.generation => {
                let wanted = self.poster_side;
                if let Some(item) = self.items.get_mut(index) {
                    item.poster = match result {
                        // Decoded before the node grew: too small for it now, so decode again.
                        Ok(d) if d.bgra.width().max(d.bgra.height()) < wanted.min(d.original.0.max(d.original.1)) => Poster::Idle,
                        Ok(d) => Poster::Ready(Tex::new(d)),
                        Err(e) => {
                            tracing::debug!("poster for {}: {e}", item.source.file_name());
                            Poster::Missing
                        }
                    };
                }
                self.ensure_loaded();
            }
            Event::Full {
                generation,
                index,
                result,
            } if generation == self.generation => {
                if let Some(item) = self.items.get_mut(index) {
                    item.full = match result {
                        Ok(Loaded::Pic(d)) => Full::Pic(Tex::new(d)),
                        Ok(Loaded::Text(t)) => Full::Text(t),
                        Ok(Loaded::Json(t)) => Full::Json(t),
                        Ok(Loaded::Value(v)) => Full::Value(v),
                        Err(e) => {
                            tracing::warn!("cannot preview {}: {e}", item.source.file_name());
                            Full::Failed
                        }
                    };
                }
                self.ensure_loaded();
            }
            _ => return,
        }
        cx.notify();
    }
}

fn run(job: impl FnOnce() + Send + 'static) {
    if let Err(e) = crate::media::pool::run(job) {
        tracing::error!("still viewer: {e}");
    }
}

fn request_poster(
    tx: async_channel::Sender<Event>,
    generation: u64,
    index: usize,
    kind: MediaKind,
    path: std::path::PathBuf,
    side: u32,
) {
    run(move || {
        let result = image::decode(&path, kind, side);
        let _ = tx.send_blocking(Event::Poster {
            generation,
            index,
            result,
        });
    });
}

fn request_full(
    tx: async_channel::Sender<Event>,
    generation: u64,
    index: usize,
    kind: MediaKind,
    path: std::path::PathBuf,
) {
    run(move || {
        let result = match kind {
            k if k.is_picture() => image::decode(&path, k, FULL_SIDE).map(Loaded::Pic),
            MediaKind::Text => text::load(&path).map(Loaded::Text),
            MediaKind::Json => json::load(&path).map(Loaded::Json),
            MediaKind::Value => value::load(&path).map(Loaded::Value),
            _ => Err("no viewer for this kind".into()),
        };
        let _ = tx.send_blocking(Event::Full {
            generation,
            index,
            result,
        });
    });
}
