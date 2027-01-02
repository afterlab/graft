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
    /// How many reads of a file were asked for (tests).
    #[cfg(test)]
    reads: usize,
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
            #[cfg(test)]
            reads: 0,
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
        // The picture on screen stays until the new one is read.
        let mut before = self.items.get_mut(self.selected).and_then(Item::take_shown);
        self.retire_all();
        self.generation += 1;
        self.omitted = sources.len().saturating_sub(MAX_LIST);
        self.items = sources.into_iter().take(MAX_LIST).map(Item::new).collect();
        self.selected = 0;
        if let Some(first) = self.items.first_mut().filter(|i| i.kind.is_picture()) {
            first.stale = before.take();
        }
        if let Some(t) = before {
            self.retire(t);
        }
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
                // Drawn until the larger one is read, where nothing else is.
                match item.full {
                    Full::Pic(_) => self.retired.push(t.image),
                    _ => self.retired.extend(item.stale.replace(t).map(|old| old.image)),
                }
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
            let carried = self.items[self.selected].stale.take();
            self.selected = index;
            let item = &mut self.items[index];
            match carried {
                Some(t) if item.kind.is_picture() && item.texture(false).is_none() => item.stale = Some(t),
                Some(t) => self.retire(t),
                None => {}
            }
            self.ensure_loaded();
            cx.notify();
        }
    }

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
            if let Some(t) = item.stale.take() {
                self.retire(t);
            }
        }
    }

    /// Request what the current detail, selection and visibility need; release what they do not.
    fn ensure_loaded(&mut self) {
        let (lod, visible, selected) = (self.lod, self.visible, self.selected);
        let mut retired = Vec::new();
        #[cfg(test)]
        let mut reads = 0;
        for (index, item) in self.items.iter_mut().enumerate() {
            let is_selected = index == selected;
            let picture = item.kind.is_picture();
            let want_full =
                is_selected && visible && lod != Lod::Silhouette && (!picture || lod == Lod::Full);
            let shown = visible && lod != Lod::Silhouette;
            if picture && !want_full && matches!(item.full, Full::Pic(_))
                && let Full::Pic(t) = std::mem::replace(&mut item.full, Full::Idle) {
                    // Drawn until the small one is read.
                    let gone = if shown && !matches!(item.poster, Poster::Ready(_)) { item.stale.replace(t) } else { Some(t) };
                    retired.extend(gone.map(|t| t.image));
                }
            if want_full
                && matches!(item.full, Full::Idle)
                && !matches!(
                    item.kind,
                    MediaKind::Video | MediaKind::Audio | MediaKind::Unknown
                )
            {
                item.full = Full::Loading;
                #[cfg(test)]
                {
                    reads += 1;
                }
                request_full(
                    self.events.clone(),
                    self.generation,
                    index,
                    item.kind,
                    item.source.path.clone(),
                );
            }
            // The full view does for the small one too: a file is read once.
            let want_poster = picture && shown && !want_full;
            if want_poster && matches!(item.poster, Poster::Idle) {
                item.poster = Poster::Loading;
                #[cfg(test)]
                {
                    reads += 1;
                }
                request_poster(
                    self.events.clone(),
                    self.generation,
                    index,
                    item.kind,
                    item.source.path.clone(),
                    self.poster_side,
                );
            }
            let read = matches!(item.full, Full::Pic(_) | Full::Failed) || matches!(item.poster, Poster::Ready(_) | Poster::Missing);
            if (!shown || read)
                && let Some(t) = item.stale.take()
            {
                retired.push(t.image);
            }
        }
        self.retired.extend(retired);
        #[cfg(test)]
        {
            self.reads += reads;
        }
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

#[cfg(test)]
mod tests {
    use super::{Event, FULL_SIDE, Loaded, Lod, StillViewer};
    use crate::media::still::image;
    use crate::media::kind::MediaSource;
    use crate::media::still::item::{Full, Poster, StillLayout};
    use gpui_kit::{AppContext as _, Entity, TestAppContext};
    use std::sync::Arc;
    use std::path::{Path, PathBuf};

    fn picture(dir: &Path, name: &str) -> MediaSource {
        let path: PathBuf = dir.join(name);
        ::image::RgbImage::from_pixel(640, 480, ::image::Rgb([90, 140, 200])).save(&path).unwrap();
        MediaSource::new(path, "image/png", serde_json::json!({}))
    }

    /// The width of the file whose picture is drawn large.
    fn drawn(v: &StillViewer) -> Option<u32> {
        v.items.get(v.selected).and_then(|i| i.texture(false)).map(|t| t.original.0)
    }

    /// No media worker runs in a test: what was asked for is read here and handed back, until nothing waits.
    fn read(viewer: &Entity<StillViewer>, cx: &mut TestAppContext) {
        loop {
            let read = viewer.update(cx, |v, cx| {
                let generation = v.generation;
                let waiting = v.items.iter().enumerate().find_map(|(index, i)| {
                    let full = matches!(i.full, Full::Loading);
                    (full || matches!(i.poster, Poster::Loading)).then(|| (index, full, i.kind, i.source.path.clone()))
                });
                let Some((index, full, kind, path)) = waiting else { return false };
                let result = image::decode(&path, kind, if full { FULL_SIDE } else { v.poster_side });
                let event = match full {
                    true => Event::Full { generation, index, result: result.map(Loaded::Pic) },
                    false => Event::Poster { generation, index, result },
                };
                v.on_event(event, cx);
                true
            });
            if !read {
                break;
            }
        }
    }

    /// A new result takes the place of the old picture only once it is read, and is read once.
    #[gpui_kit::test]
    fn the_old_picture_stays_until_the_new_one_is_there(cx: &mut TestAppContext) {
        let dir = std::env::temp_dir().join(format!("graft-still-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (first, second, third) = (picture(&dir, "a.png"), picture(&dir, "b.png"), picture(&dir, "c.png"));
        let viewer = cx.new(|cx| StillViewer::new(StillLayout::node_body(), cx));
        viewer.update(cx, |v, cx| v.set_sources(vec![first], cx));
        read(&viewer, cx);
        viewer.read_with(cx, |v, _| {
            assert_eq!(drawn(v), Some(640));
            assert_eq!(v.reads, 1, "one file, one read");
        });
        let old = viewer.read_with(cx, |v, _| v.items[0].texture(false).unwrap().image.clone());

        viewer.update(cx, |v, cx| v.set_sources(vec![second], cx));
        viewer.read_with(cx, |v, _| {
            let shown = v.items[0].texture(false).expect("something is drawn between the two results");
            assert!(Arc::ptr_eq(&shown.image, &old), "the old picture");
            assert!(!v.retired.iter().any(|i| Arc::ptr_eq(i, &old)), "not given back while it is drawn");
        });
        // A third result before the second was read: the first still stands in.
        viewer.update(cx, |v, cx| v.set_sources(vec![third], cx));
        viewer.read_with(cx, |v, _| assert!(v.items[0].texture(false).is_some_and(|t| Arc::ptr_eq(&t.image, &old))));
        read(&viewer, cx);
        viewer.read_with(cx, |v, _| {
            let shown = v.items[0].texture(false).unwrap();
            assert!(!Arc::ptr_eq(&shown.image, &old), "the new picture");
            assert!(v.retired.iter().any(|i| Arc::ptr_eq(i, &old)), "the old one is given back");
            assert_eq!(v.reads, 3, "each file once");
        });

        // Zoomed out, the large picture stays until the small one is there.
        viewer.update(cx, |v, cx| v.set_lod(Lod::Compact, cx));
        viewer.read_with(cx, |v, _| assert!(drawn(v).is_some(), "no empty draw on zooming out"));
        read(&viewer, cx);
        viewer.read_with(cx, |v, _| assert!(matches!(v.items[0].poster, Poster::Ready(_)) && matches!(v.items[0].full, Full::Idle)));

        // Hidden, everything is given back.
        viewer.update(cx, |v, cx| v.set_visible(false, cx));
        viewer.read_with(cx, |v, _| {
            assert!(matches!(v.items[0].full, Full::Idle) && v.items[0].stale.is_none(), "no large picture is held");
        });
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
