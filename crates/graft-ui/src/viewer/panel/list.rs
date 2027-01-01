//! The list itself: reading the folders, the thumbnails of the rows on screen and the details of a selected output.

use gpui_kit::*;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use super::{OutputsPanel, ViewMode, folders};
use crate::viewer::item::{self, ItemId, OutputItem, Thumb};

/// Thumbnails made at a time.
const AT_ONCE: usize = 2;
/// Thumbnails kept in memory (each at most 256 x 256 pixels, 256 kB); the ones off screen for the longest go first.
const HELD: usize = 400;

impl OutputsPanel {
    /// Puts files just found into the list, newest first, from place `first` on. One that is listed already stays.
    pub(super) fn add_listed(&mut self, found: Vec<OutputItem>, first: i64) {
        let known: HashSet<_> = self.items.iter().map(|i| i.path.clone()).collect();
        for (i, mut item) in found.into_iter().filter(|i| !known.contains(&i.path)).enumerate() {
            item.id = self.next_id;
            self.next_id += 1;
            item.seq = first + i as i64;
            item.mark = self.marks.get(&item.path, item.modified);
            self.items.push(item);
        }
        self.items.sort_by_key(|i| i.seq);
    }

    /// Read the outputs folder again: files that are gone leave the list, new ones join it.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        if self.outputs_dir.is_none() {
            self.outputs_dir = self._bridge.read(cx).engine().map(|e| e.outputs_folder());
        }
        let (dir, ui_dir, records) = (self.outputs_dir.clone(), self.ui_dir(cx), self.records(cx));
        let listed: HashSet<_> = self.items.iter().map(|i| i.path.clone()).collect();
        cx.spawn(async move |this, cx| {
            let scan = cx.background_executor().spawn(async move {
                let found = item::scan_dirs(records.as_deref(), &folders(dir, ui_dir.as_deref()));
                let new: Vec<_> = found.into_iter().filter(|p| !listed.contains(p)).map(|p| item::list_item(0, p, None)).collect();
                let gone: Vec<_> = listed.into_iter().filter(|p| !p.exists()).collect();
                (new, gone)
            });
            let (new, gone) = scan.await;
            this.update(cx, |panel, cx| {
                for path in gone {
                    if let Some(old) = panel.forget(&path, cx) {
                        panel.drop_thumb(old, cx);
                    }
                }
                panel.next_front -= new.len() as i64;
                panel.add_listed(new, panel.next_front);
                if panel.a.is_none()
                    && let Some(first) = panel.items.first().map(|i| i.id)
                {
                    panel.select_a(first, cx);
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Take a file off the list.
    pub(super) fn forget(&mut self, path: &Path, cx: &mut Context<Self>) -> Option<OutputItem> {
        self.forget_all(&[path.to_path_buf()], cx).pop()
    }

    /// Take files off the list. The next output takes the selection, so a run of deletes stays in place.
    pub(super) fn forget_all(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) -> Vec<OutputItem> {
        let paths: HashSet<&PathBuf> = paths.iter().collect();
        let going: HashSet<ItemId> = self.items.iter().filter(|i| paths.contains(&i.path)).map(|i| i.id).collect();
        if going.is_empty() {
            return Vec::new();
        }
        let next = self.a.filter(|a| going.contains(a)).map(|a| self.heir(a, &going));
        if next.is_some() {
            self.leave_mask();
        }
        let (gone, left) = std::mem::take(&mut self.items).into_iter().partition(|i| going.contains(&i.id));
        self.items = left;
        for id in &going {
            self.drop_pixels(*id, cx);
        }
        self.chosen.retain(|id| !going.contains(id));
        if self.chosen.len() < 2 {
            self.chosen.clear();
        }
        self.confirm_many.retain(|id| !going.contains(id));
        self.anchor = self.anchor.filter(|id| !going.contains(id));
        self.new_output = self.new_output.filter(|id| !going.contains(id));
        if let Some(b) = self.b.filter(|b| going.contains(b)) {
            self.select_b(b, cx);
        }
        match next {
            None => {}
            Some(Some(next)) => {
                self.a = None;
                self.show(next, cx);
            }
            Some(None) => {
                self.a = None;
                self.mode = ViewMode::Single;
                self.confirm_delete = None;
                self.sync_media(cx);
            }
        }
        cx.notify();
        gone
    }

    /// Which output shows when `a` and the others of `going` are gone: the next one as the list lies, else the one before.
    fn heir(&mut self, a: ItemId, going: &HashSet<ItemId>) -> Option<ItemId> {
        let mut order: Vec<ItemId> = self.shelf().order.iter().map(|(_, id)| *id).collect();
        if !order.contains(&a) || order.iter().all(|id| going.contains(id)) {
            order = self.items.iter().map(|i| i.id).collect();
        }
        let at = order.iter().position(|id| *id == a)?;
        let stays = |id: &&ItemId| !going.contains(id) && Some(**id) != self.b;
        order[at..].iter().find(stays).or_else(|| order[..at].iter().rev().find(stays)).or(self.b.as_ref().filter(|b| !going.contains(b))).copied()
    }

    // ---- thumbnails and details ----------------------------------------------------------------

    /// The rows on screen show these: make the thumbnails they miss.
    pub(in crate::viewer) fn want_thumbs(&mut self, places: impl Iterator<Item = usize>, cx: &mut Context<Self>) {
        for at in places {
            let Some(item) = self.items.get_mut(at) else { continue };
            item.seen = self.paints;
            if matches!(item.thumb, Thumb::Unseen) {
                self.wanted.push_back(item.id);
            }
        }
        self.make_thumbs(cx);
    }

    /// A new paint: only what it shows is wanted.
    pub(in crate::viewer) fn begin_paint(&mut self) {
        self.paints += 1;
        self.wanted.clear();
    }

    /// The picture shown large has its thumbnail made before the others: it stands in for its pixels.
    pub(super) fn thumb_first(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if self.item(id).is_some_and(|i| matches!(i.thumb, Thumb::Unseen)) {
            self.wanted.push_front(id);
            self.make_thumbs(cx);
        }
    }

    fn make_thumbs(&mut self, cx: &mut Context<Self>) {
        while self.making < AT_ONCE {
            let Some(id) = self.wanted.pop_front() else { return };
            let Some(item) = self.items.iter_mut().find(|i| i.id == id && matches!(i.thumb, Thumb::Unseen)) else { continue };
            item.thumb = Thumb::Asked;
            self.making += 1;
            let (path, mime) = (item.path.clone(), item.mime.clone());
            cx.spawn(async move |this, cx| {
                let small = cx.background_executor().spawn(async move { item::read_thumb(&path, &mime) }).await;
                this.update(cx, |panel, cx| panel.thumb_ready(id, small, cx)).ok();
            })
            .detach();
        }
    }

    fn thumb_ready(&mut self, id: ItemId, small: item::Small, cx: &mut Context<Self>) {
        self.making -= 1;
        if let Some(item) = self.items.iter_mut().find(|i| i.id == id && matches!(i.thumb, Thumb::Asked)) {
            item.see(&small.facts);
            item.problem = item.problem.take().or(small.problem);
            if let Some(picture) = small.picture {
                item.thumb = Thumb::Ready(picture);
                self.held += 1;
            } else {
                item.thumb = Thumb::Absent;
            }
            cx.notify();
        }
        if self.held > HELD {
            self.release_thumbs(cx);
        }
        self.make_thumbs(cx);
    }

    /// Gives back the thumbnails not on screen for the longest; a scroll back reads them from the disk again.
    fn release_thumbs(&mut self, cx: &mut Context<Self>) {
        let mut ready: Vec<(u64, usize)> = self.items.iter().enumerate().filter(|(_, i)| i.thumb.image().is_some()).map(|(at, i)| (i.seen, at)).collect();
        ready.sort_unstable();
        self.held = ready.len();
        for (seen, at) in ready {
            if self.held <= HELD * 3 / 4 || seen + 1 >= self.paints {
                break;
            }
            if let Thumb::Ready(image) = std::mem::replace(&mut self.items[at].thumb, Thumb::Unseen) {
                cx.drop_image(image, None);
                self.held -= 1;
            }
        }
    }

    pub(super) fn drop_thumb(&mut self, old: OutputItem, cx: &mut Context<Self>) {
        if let Thumb::Ready(image) = old.thumb {
            cx.drop_image(image, None);
            self.held = self.held.saturating_sub(1);
        }
    }

    /// Reads the manifest, the graph and the first lines of an output that is only listed so far.
    pub(super) fn ensure_details(&mut self, id: ItemId, cx: &mut Context<Self>) {
        let Some(item) = self.item(id).filter(|i| !i.is_read()) else { return };
        let (path, mime) = (item.path.clone(), item.mime.clone());
        if !self.reading.insert(id) {
            return;
        }
        let records = self.records(cx);
        cx.spawn(async move |this, cx| {
            let details = cx.background_executor().spawn(async move { item::read_details(records.as_deref(), &path, &mime) }).await;
            this.update(cx, |panel, cx| {
                panel.reading.remove(&id);
                if let Some(item) = panel.items.iter_mut().find(|i| i.id == id) {
                    item.learn(details);
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }
}
