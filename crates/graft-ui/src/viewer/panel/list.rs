//! The list itself: reading the folders, the thumbnails of the rows on screen, the details of a selected output, and
//! deleting with its way back.

use gpui_kit::*;
use std::{collections::HashSet, path::Path};

use super::{After, OutputsPanel, ViewMode, folders};
use crate::bridge::Severity;
use crate::snack::{self, Action};
use crate::viewer::item::{self, ItemId, OutputItem, Thumb};
use crate::viewer::trash;

/// Thumbnails made at a time.
const AT_ONCE: usize = 2;
/// Thumbnails kept in memory (each at most 256 x 256 pixels, 256 kB); the ones off screen for the longest go first.
const HELD: usize = 400;
/// Deletions Undo remembers.
const TRASHED: usize = 50;

impl OutputsPanel {
    /// Puts files just found into the list, newest first, from place `first` on. One that is listed already stays.
    pub(super) fn add_listed(&mut self, found: Vec<OutputItem>, first: i64) {
        let known: HashSet<_> = self.items.iter().map(|i| i.path.clone()).collect();
        for (i, mut item) in found.into_iter().filter(|i| !known.contains(&i.path)).enumerate() {
            item.id = self.next_id;
            self.next_id += 1;
            item.seq = first + i as i64;
            self.items.push(item);
        }
        self.items.sort_by_key(|i| i.seq);
    }

    /// Read the outputs folder again: files that are gone leave the list, new ones join it.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        if self.outputs_dir.is_none() {
            self.outputs_dir = self._bridge.read(cx).engine().map(|e| e.outputs_folder());
        }
        let (dir, ui_dir) = (self.outputs_dir.clone(), self.ui_dir(cx));
        let listed: HashSet<_> = self.items.iter().map(|i| i.path.clone()).collect();
        cx.spawn(async move |this, cx| {
            let scan = cx.background_executor().spawn(async move {
                let found = item::scan_dirs(&folders(dir, ui_dir.as_deref()));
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

    /// Take a file off the list. The next output takes the selection, so a run of deletes stays in place.
    pub(super) fn forget(&mut self, path: &Path, cx: &mut Context<Self>) -> Option<OutputItem> {
        let at = self.items.iter().position(|i| i.path == path)?;
        let old = self.items.remove(at);
        self.drop_pixels(old.id, cx);
        self.new_output = self.new_output.filter(|id| *id != old.id);
        if self.b == Some(old.id) {
            self.select_b(old.id, cx);
        }
        if self.a == Some(old.id) {
            self.leave_mask();
            self.a = None;
            match self.items.get(at).or_else(|| self.items.get(at.checked_sub(1)?)).map(|i| i.id) {
                Some(next) => self.select_a(next, cx),
                None => {
                    self.mode = ViewMode::Single;
                    self.confirm_delete = None;
                    self.sync_media(cx);
                }
            }
        }
        cx.notify();
        Some(old)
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
        cx.spawn(async move |this, cx| {
            let details = cx.background_executor().spawn(async move { item::read_details(&path, &mime) }).await;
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

    /// Brings an output's row into view, unless the search leaves it out.
    pub(super) fn scroll_to(&self, id: ItemId) {
        if let Some(at) = self.visible().position(|(_, i)| i.id == id) {
            self.grid_scroll.scroll_to_item(at / self.grid_shape.0, ScrollStrategy::Nearest);
        }
    }

    // ---- deleting ------------------------------------------------------------------------------

    /// Delete was chosen for an output: select it, so the question is under the picture it is about, and ask.
    pub(in crate::viewer) fn ask_delete(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if self.a != Some(id) && self.b != Some(id) {
            self.select_a(id, cx);
        }
        self.confirm_delete = Some(id);
        cx.notify();
    }

    /// Move an output to the system's trash with what was saved beside it, after the confirmation.
    pub(in crate::viewer) fn delete(&mut self, id: ItemId, cx: &mut Context<Self>) {
        self.confirm_delete = None;
        let Some(path) = self.item(id).map(|i| i.path.clone()) else { return };
        if self.a == Some(id) || self.b == Some(id) {
            // A player keeps its file open, and Windows moves no open file.
            self.media.update(cx, |m, cx| m.set_sources(Vec::new(), cx));
            self.media_key = None;
        }
        cx.spawn(async move |this, cx| {
            let at = path.clone();
            let done = cx.background_executor().spawn(async move { trash::discard(&at) }).await;
            this.update(cx, |panel, cx| panel.deleted(&path, done, cx)).ok();
        })
        .detach();
        cx.notify();
    }

    fn deleted(&mut self, path: &Path, done: Result<Option<trash::Trashed>, String>, cx: &mut Context<Self>) {
        let trashed = match done {
            Ok(trashed) => trashed,
            Err(e) => {
                self.sync_media(cx);
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                return self.say(Severity::Error, format!("{name} was not moved to the trash: {e}"), cx);
            }
        };
        let Some(item) = self.forget(path, cx) else { return };
        let Some(trashed) = trashed else {
            return self.say(Severity::Info, format!("{} was gone already.", item.name), cx);
        };
        let text = format!("Moved {} to the trash.", item.name);
        if !trash::UNDO {
            return snack::show(Severity::Info, text, Vec::new(), cx);
        }
        if item.thumb.image().is_some() {
            self.held = self.held.saturating_sub(1);
        }
        self.trashed.push((trashed, item));
        if self.trashed.len() > TRASHED {
            self.trashed.remove(0);
        }
        let me = cx.weak_entity();
        let undo = Action::new("Undo", move |_, cx| {
            me.update(cx, |panel, cx| panel.undo_delete(cx)).ok();
        });
        snack::show(Severity::Info, text, vec![undo], cx);
    }

    /// Takes the last deleted output out of the trash again; false when there is none.
    pub(in crate::viewer) fn undo_delete(&mut self, cx: &mut Context<Self>) -> bool {
        let Some((trashed, item)) = self.trashed.pop() else { return false };
        snack::hide(cx);
        cx.spawn(async move |this, cx| {
            let asked = trashed.clone();
            let done = cx.background_executor().spawn(async move { trash::restore(&asked) }).await;
            this.update(cx, |panel, cx| match done {
                Ok(()) => {
                    panel.held += usize::from(item.thumb.image().is_some());
                    let seq = item.seq;
                    panel.insert_item(item, seq, After::Select, cx);
                }
                Err(e) => {
                    panel.say(Severity::Error, format!("{} was not brought back: {e}", item.name), cx);
                    panel.trashed.push((trashed, item));
                }
            })
            .ok();
        })
        .detach();
        true
    }
}
