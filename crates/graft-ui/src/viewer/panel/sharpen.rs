//! The pixels of what is shown: as fine as the view needs them, the next ones read ahead while the person goes through
//! the outputs, and given back when nobody looks at them.

use gpui_kit::*;
use std::rc::Rc;

use super::{ItemId, OutputsPanel, ViewMode};
use crate::viewer::item::OutputItem;
use crate::viewer::pixels::{self, Loaded, Need, Picture};
use crate::viewer::{overlay, scopes};

/// Pictures decoded at a time.
const AT_ONCE: usize = 2;
/// A picture beside the shown one is kept while it takes no more than this.
const KEPT_BYTES: usize = 48_000_000;
/// The view before it was ever measured, in screen pixels.
const UNMEASURED: (f32, f32) = (1200.0, 800.0);

impl OutputsPanel {
    pub(in crate::viewer) fn pixels_of(&self, which: Option<ItemId>) -> Option<Rc<Loaded>> {
        self.pixels.get(&which?)?.loaded.clone()
    }

    /// The size of a picture, known before its pixels are.
    pub(in crate::viewer) fn dims_of(&self, which: Option<ItemId>) -> Option<(u32, u32)> {
        let known = |i: &OutputItem| i.width.zip(i.height).filter(|(w, h)| *w > 0 && *h > 0);
        self.pixels_of(which).map(|l| l.dims).or_else(|| known(self.selected(which)?))
    }

    /// What there is of a picture to draw now. None before its size is known.
    pub(in crate::viewer) fn picture(&self, item: &OutputItem) -> Option<Picture> {
        let (loaded, thumb) = (self.pixels_of(Some(item.id)), item.thumb.image().cloned());
        let there = loaded.is_some() || thumb.is_some();
        Some(Picture { dims: self.dims_of(Some(item.id))?, loaded, thumb }).filter(|_| there)
    }

    /// How fine the shown pictures have to be.
    fn need(&self) -> Need {
        let scopes = overlay::shown() && scopes::get().any() && self.mode == ViewMode::Single;
        if self.mode == ViewMode::Difference || scopes {
            return Need::Whole;
        }
        let size = self.bounds.get().size;
        let (width, height) = (f32::from(size.width) * self.scale, f32::from(size.height) * self.scale);
        let (width, height) = if width < 1.0 || height < 1.0 { UNMEASURED } else { (width, height) };
        Need::Fitted { width, height, zoom: self.xform.zoom }
    }

    /// The outputs before and after the shown one, while the person goes through them.
    fn neighbours(&self) -> Vec<ItemId> {
        if !self.stepping || self.b.is_some() || self.mode != ViewMode::Single {
            return Vec::new();
        }
        let ids: Vec<ItemId> = self.visible().map(|(_, i)| i.id).collect();
        let Some(at) = self.a.and_then(|a| ids.iter().position(|id| *id == a)) else { return Vec::new() };
        [Some(at + 1), at.checked_sub(1)].into_iter().flatten().filter_map(|at| ids.get(at).copied()).collect()
    }

    /// Reads what the view needs and does not have: what is shown first, then its neighbours.
    pub(in crate::viewer) fn sharpen(&mut self, cx: &mut Context<Self>) {
        let need = self.need();
        let shown = [self.a, self.b].into_iter().flatten();
        for id in shown {
            self.thumb_first(id, cx);
            self.load(id, need, cx);
        }
        // Only when what is shown is there.
        let ready = |id: Option<ItemId>| id.is_none_or(|id| self.pixels.get(&id).is_none_or(|p| !p.loading));
        if self.stepping && ready(self.a) && ready(self.b) {
            let Need::Fitted { width, height, .. } = need else { return };
            for id in self.neighbours() {
                self.load(id, Need::Fitted { width, height, zoom: 1.0 }, cx);
            }
        }
    }

    fn load(&mut self, id: ItemId, need: Need, cx: &mut Context<Self>) {
        if self.decoding >= AT_ONCE {
            return;
        }
        let Some(path) = self.item(id).filter(|i| i.viewable()).map(|i| i.path.clone()) else { return };
        let state = self.pixels.entry(id).or_default();
        let enough = state.loaded.as_ref().is_some_and(|l| l.serves(need.level(l.dims)));
        if state.loading || state.failed.is_some() || enough {
            return;
        }
        state.loading = true;
        self.decoding += 1;
        cx.spawn(async move |this, cx| {
            let read = cx.background_executor().spawn(async move { pixels::read(&path, need) }).await;
            this.update(cx, |panel, cx| panel.pixels_ready(id, read, cx)).ok();
        })
        .detach();
    }

    fn pixels_ready(&mut self, id: ItemId, read: Result<Loaded, String>, cx: &mut Context<Self>) {
        self.decoding -= 1;
        // It was given back meanwhile: nobody looks at it any more.
        if let Some(state) = self.pixels.get_mut(&id) {
            state.loading = false;
            match read {
                Ok(l) => {
                    if let Some(old) = state.loaded.replace(Rc::new(l)) {
                        old.release(cx);
                    }
                }
                Err(e) => state.failed = Some(e),
            }
            if self.mode == ViewMode::Mask && self.a == Some(id) && self.mask().is_none() {
                self.start_mask(cx);
            }
            self.recompute_diff(cx);
            cx.notify();
        }
        self.sharpen(cx);
    }

    /// Gives back the pixels of everything but what is shown and, while going through the outputs, its neighbours.
    pub(super) fn trim_pixels(&mut self, cx: &mut Context<Self>) {
        let (shown, near) = ([self.a, self.b], self.neighbours());
        let light = |id: &ItemId| self.pixels[id].loaded.as_ref().is_none_or(|l| l.bytes() <= KEPT_BYTES);
        let gone = self.pixels.keys().filter(|id| !shown.contains(&Some(**id)) && !(near.contains(id) && light(id)));
        for id in gone.copied().collect::<Vec<_>>() {
            self.drop_pixels(id, cx);
        }
    }

    pub(super) fn drop_pixels(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if let Some(loaded) = self.pixels.remove(&id).and_then(|p| p.loaded) {
            loaded.release(cx);
        }
    }

    pub(super) fn drop_diff(&mut self, cx: &mut Context<Self>) {
        if let Some(old) = self.diff.take() {
            old.image.release(cx);
        }
    }
}
