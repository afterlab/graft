//! What a person does to the outputs, and the way back: marks, the trash, copies and moves. Ctrl+Z undoes the last of
//! them, whatever it was.

use gpui_kit::*;
use graft_core::OutputMark;
use graft_tokens as tk;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use super::{After, OutputsPanel, ViewMode};
use crate::bridge::Severity;
use crate::dialog::{self, Ask};
use crate::snack::{self, Action};
use crate::viewer::grid::face;
use crate::viewer::item::{ItemId, OutputItem, Thumb};
use crate::viewer::transfer::{self, Outcome, Sent};
use crate::viewer::trash;

/// Changes Undo remembers: a night's worth of marks.
const REMEMBERED: usize = 1000;
/// Failures named in one message.
const NAMED: usize = 3;
/// Outputs a question about several shows.
const PICTURED: usize = 5;

pub(in crate::viewer) enum Change {
    Trashed { trashed: trash::Trashed, items: Vec<OutputItem> },
    /// The marks these had before.
    Marked(Vec<(PathBuf, Option<OutputMark>)>),
    Moved { sent: Vec<Sent>, items: Vec<OutputItem> },
}

fn outputs(n: usize) -> String {
    if n == 1 { "1 output".into() } else { format!("{n} outputs") }
}

/// "a.png: no room; b.png: no room and 4 more".
fn reasons(failed: &[(String, String)]) -> String {
    let named: Vec<String> = failed.iter().take(NAMED).map(|(name, why)| format!("{name}: {why}")).collect();
    let more = failed.len().saturating_sub(NAMED);
    let more = if more > 0 { format!(" and {more} more") } else { String::new() };
    format!("{}{more}", named.join("; "))
}

impl OutputsPanel {
    /// Remembers a change; the number is its name for the Undo button of its message.
    fn remember(&mut self, change: Change) -> u64 {
        self.change_id += 1;
        self.changes.push((self.change_id, change));
        if self.changes.len() > REMEMBERED {
            self.changes.remove(0);
        }
        self.change_id
    }

    fn undo_button(&self, change: u64, cx: &mut Context<Self>) -> Action {
        let me = cx.weak_entity();
        Action::new("Undo", move |_, cx| {
            me.update(cx, |p, cx| {
                // Others may have come after it: it is this one that goes back.
                if let Some(at) = p.changes.iter().position(|(id, _)| *id == change) {
                    let (_, change) = p.changes.remove(at);
                    p.take_back(change, cx);
                }
            })
            .ok();
        })
    }

    /// Undoes the last change; false when there is none.
    pub(in crate::viewer) fn undo_change(&mut self, cx: &mut Context<Self>) -> bool {
        let Some((_, change)) = self.changes.pop() else { return false };
        self.take_back(change, cx);
        true
    }

    fn take_back(&mut self, change: Change, cx: &mut Context<Self>) {
        match change {
            Change::Marked(before) => {
                snack::hide(cx);
                let first = before.first().map(|(path, _)| path.clone());
                for mark in [Some(OutputMark::Keep), Some(OutputMark::Reject), None] {
                    let paths: Vec<PathBuf> = before.iter().filter(|(_, m)| *m == mark).map(|(p, _)| p.clone()).collect();
                    if !paths.is_empty() {
                        self.put_marks(paths, mark, cx);
                    }
                }
                // Back to the output it was about.
                if let [_] = before.as_slice()
                    && let Some(id) = self.items.iter().find(|i| Some(&i.path) == first.as_ref()).map(|i| i.id)
                {
                    self.select_a(id, cx);
                }
            }
            Change::Trashed { trashed, items } => {
                snack::hide(cx);
                cx.spawn(async move |this, cx| {
                    let asked = trashed.clone();
                    let done = cx.background_executor().spawn(async move { trash::restore(&asked) }).await;
                    this.update(cx, |panel, cx| match done {
                        Ok(()) => panel.put_back(items, cx),
                        Err(e) => {
                            let name = if let [one] = items.as_slice() { one.name.clone() } else { outputs(items.len()) };
                            panel.say(Severity::Error, format!("{name}: not brought back, {e}"), cx);
                            panel.remember(Change::Trashed { trashed, items });
                        }
                    })
                    .ok();
                })
                .detach();
            }
            Change::Moved { sent, items } => {
                snack::hide(cx);
                self.release_files(cx);
                let records = self.records(cx);
                cx.spawn(async move |this, cx| {
                    let back = cx.background_executor().spawn(async move { transfer::take_back(records.as_deref(), &sent) }).await;
                    this.update(cx, |panel, cx| {
                        let away: Vec<PathBuf> = back.sent.iter().map(|s| s.to.clone()).collect();
                        for old in panel.forget_all(&away, cx) {
                            panel.drop_thumb(old, cx);
                        }
                        let home: HashSet<PathBuf> = back.sent.into_iter().map(|s| s.from).collect();
                        panel.put_back(items.into_iter().filter(|i| home.contains(&i.path)).collect(), cx);
                        if !back.failed.is_empty() {
                            panel.say(Severity::Error, format!("Not moved back: {}", reasons(&back.failed)), cx);
                        }
                        panel.sync_media(cx);
                    })
                    .ok();
                })
                .detach();
            }
        }
    }

    /// Outputs whose files are in their place again join the list where they were; the first of them shows.
    fn put_back(&mut self, items: Vec<OutputItem>, cx: &mut Context<Self>) {
        let there: Vec<OutputItem> = items.into_iter().filter(|i| i.path.exists()).collect();
        let first = there.first().map(|i| i.id);
        for item in there {
            let seq = item.seq;
            self.insert_item(item, seq, After::Nothing, cx);
        }
        if let Some(first) = first {
            self.select_a(first, cx);
        }
    }

    // ---- marks ---------------------------------------------------------------------------------

    /// Keep, Reject or neither (keys K, X and U): of everything chosen, else of the output shown, and then the next one
    /// shows. The same key again changes nothing, so a key held down or pressed twice does no harm.
    pub(in crate::viewer) fn mark(&mut self, mark: Option<OutputMark>, cx: &mut Context<Self>) {
        if self.mode == ViewMode::Mask {
            return;
        }
        let (ids, many) = (self.targets(), !self.chosen.is_empty());
        let next = if many { None } else { self.after_this() };
        self.mark_these(&ids, mark, cx);
        // Without a mark it stays, unless the list shows only the marked ones: it is not in it any more.
        let listed = self.visible().any(|(_, i)| Some(i.id) == self.a);
        let next = next.or_else(|| self.shelf().order.last().map(|(_, id)| *id).filter(|_| !many && !listed));
        match next.filter(|_| mark.is_some() || !listed) {
            Some(next) => {
                self.stepping = true;
                self.select_a(next, cx);
            }
            None if !many && mark.is_some() => {
                let t = self.tally();
                self.say(Severity::Info, format!("That was the last one: {} kept, {} rejected, {} to go.", t.kept, t.rejected, t.unmarked), cx);
            }
            None => {}
        }
    }

    pub(in crate::viewer) fn mark_these(&mut self, ids: &[ItemId], mark: Option<OutputMark>, cx: &mut Context<Self>) {
        let ids: HashSet<ItemId> = ids.iter().copied().collect();
        let changing = self.items.iter().filter(|i| ids.contains(&i.id) && i.mark != mark);
        let before: Vec<(PathBuf, Option<OutputMark>)> = changing.map(|i| (i.path.clone(), i.mark)).collect();
        if before.is_empty() {
            return;
        }
        let n = before.len();
        self.put_marks(before.iter().map(|(p, _)| p.clone()).collect(), mark, cx);
        let change = self.remember(Change::Marked(before));
        if n > 1 {
            let text = match mark {
                Some(OutputMark::Keep) => format!("Kept {}.", outputs(n)),
                Some(OutputMark::Reject) => format!("Rejected {}. Their files stay until you move them to the trash.", outputs(n)),
                None => format!("Took the marks of {} away.", outputs(n)),
            };
            snack::show(Severity::Info, text, vec![self.undo_button(change, cx)], cx);
        }
    }

    fn put_marks(&mut self, paths: Vec<PathBuf>, mark: Option<OutputMark>, cx: &mut Context<Self>) {
        self.marks.set(&paths, mark);
        self.read_marks(&paths);
        // The file is written, and the agents hear of it, off this thread.
        if let Some(engine) = self._bridge.read(cx).engine().cloned() {
            let write = async move {
                if let Err(e) = engine.marks_changed(paths, mark) {
                    tracing::warn!("{e}");
                }
            };
            cx.background_executor().spawn(write).detach();
        }
        cx.notify();
    }

    /// Takes the marks of these files over from the store: they were changed here or by an agent.
    pub(super) fn read_marks(&mut self, paths: &[PathBuf]) {
        let paths: HashSet<&PathBuf> = paths.iter().collect();
        for item in self.items.iter_mut().filter(|i| paths.contains(&i.path)) {
            item.mark = self.marks.given(&item.path);
        }
    }

    // ---- the trash -----------------------------------------------------------------------------

    /// Delete was chosen for an output: asks first. One of a selection stands for all of it.
    pub(in crate::viewer) fn ask_delete(&mut self, id: ItemId, window: &mut Window, cx: &mut Context<Self>) {
        let ids = if self.chosen.contains(&id) { self.targets() } else { vec![id] };
        self.ask_delete_many(ids, window, cx);
    }

    pub(in crate::viewer) fn ask_delete_many(&mut self, ids: Vec<ItemId>, window: &mut Window, cx: &mut Context<Self>) {
        for id in ids.iter().take(PICTURED).rev() {
            self.thumb_first(*id, cx);
        }
        let me = cx.entity();
        let panel = me.downgrade();
        dialog::confirm_about(&me, window, cx, move |this, _| this.delete_question(&ids, &panel));
    }

    /// Every rejected output the filters show.
    pub(in crate::viewer) fn ask_delete_rejected(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let ids = self.visible().filter(|(_, i)| i.mark == Some(OutputMark::Reject)).map(|(_, i)| i.id).collect();
        self.ask_delete_many(ids, window, cx);
    }

    /// What is asked before these outputs go: about those that are still there, none when none is.
    fn delete_question(&self, ids: &[ItemId], me: &WeakEntity<Self>) -> Option<Ask> {
        let items = self.items_of(ids);
        let there: Vec<ItemId> = items.iter().map(|i| i.id).collect();
        let delete = |ids: Vec<ItemId>| {
            let me = me.clone();
            move |_: &mut Window, cx: &mut App| {
                me.update(cx, |p, cx| p.delete(ids.clone(), cx)).ok();
            }
        };
        let pictures = {
            let (me, ids) = (me.clone(), there.clone());
            move |_: &mut Window, cx: &mut App| match me.upgrade() {
                Some(me) => me.read(cx).pictures(&ids).into_any_element(),
                None => Empty.into_any_element(),
            }
        };
        let back = |one: bool| match (trash::UNDO, one) {
            (true, true) => "Undo brings it back.",
            (true, false) => "Undo brings them back.",
            (false, true) => "You can take it out of there again.",
            (false, false) => "You can take them out of there again.",
        };
        let ask = match items.as_slice() {
            [] => return None,
            [one] => {
                // What Graft wrote beside it (its settings, a mesh's poster, a material's maps) goes too.
                let with = if one.company { " with the files saved with it" } else { "" };
                let ask = Ask::new(format!("Delete {}?", one.name), "Delete").text(format!("It goes to the trash{with}. {}", back(true)));
                match self.a.zip(self.b) {
                    Some((a, b)) if one.id == a || one.id == b => {
                        let other = if one.id == a { b } else { a };
                        let other = self.item(other).map(|i| i.name.clone()).unwrap_or_default();
                        ask.text(format!("You compare it with {other}.")).or("both", "Delete Both", delete(vec![a, b]))
                    }
                    _ => ask,
                }
            }
            many => {
                let n = many.len();
                let ask = Ask::new(format!("Delete {n} outputs?"), format!("Delete {n}"));
                // Of one that nobody looked at yet it is not known.
                let alone = many.iter().all(|i| i.is_read() && !i.company);
                let with = if alone { "" } else { " with the files saved with them" };
                let ask = ask.text(format!("They go to the trash{with}. {}", back(false)));
                let kept = many.iter().filter(|i| i.mark == Some(OutputMark::Keep)).count();
                let shown: HashSet<ItemId> = self.visible().map(|(_, i)| i.id).collect();
                let hidden = there.iter().filter(|id| !shown.contains(id)).count();
                let ask = if kept > 0 { ask.text(format!("You marked {kept} of them Keep.")) } else { ask };
                if hidden > 0 { ask.text(format!("The filter hides {hidden} of them.")) } else { ask }
            }
        };
        Some(ask.show(pictures).does(delete(there)))
    }

    /// The outputs a question is about: one as large as there is room, of several the first few and how many more.
    fn pictures(&self, ids: &[ItemId]) -> Div {
        let scaled = crate::theme::scaled;
        // One has the width of the question, each of several a square.
        let (height, width) = match ids {
            [_] => (scaled(tk::dialog::PICTURE), scaled(tk::dialog::SMALL) - crate::theme::px_space(tk::Space::L) * 2.0),
            _ => (scaled(tk::dialog::PICTURE_SMALL), scaled(tk::dialog::PICTURE_SMALL)),
        };
        let more = ids.len().saturating_sub(PICTURED);
        let tiles = ids.iter().take(PICTURED).filter_map(|id| self.item(*id)).map(|item| {
            let picture = match &item.thumb {
                // The whole picture: a percentage of the tile would be cut off, as an image keeps its own shape.
                Thumb::Ready(image) => {
                    let (w, h) = (image.size(0).width.0.max(1) as f32, image.size(0).height.0.max(1) as f32);
                    let fit = (width / w).min(height / h);
                    img(image.clone()).w(fit * w).h(fit * h).into_any_element()
                }
                _ => face(item),
            };
            div()
                .id(("asked-output", item.id))
                .debug_selector({
                    let id = item.id;
                    move || format!("asked-output-{id}")
                })
                .role(Role::Image)
                .aria_label(item.name.clone())
                .flex_none()
                .h(height)
                .w(width)
                .max_w_full()
                .flex()
                .items_center()
                .justify_center()
                .overflow_hidden()
                .rounded(crate::theme::px_radius(tk::Radius::Medium))
                .bg(crate::theme::color(tk::ColorRole::Canvas))
                .child(picture)
        });
        div()
            .debug_selector(|| "asked-outputs".into())
            .w_full()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(crate::theme::px_space(tk::Space::S))
            .children(tiles)
            .children((more > 0).then(|| div().text_color(crate::theme::color(tk::ColorRole::Muted)).child(format!("and {more} more"))))
    }

    /// Moves outputs to the system's trash with what was saved beside them, after the question.
    pub(in crate::viewer) fn delete(&mut self, ids: Vec<ItemId>, cx: &mut Context<Self>) {
        let paths = self.paths_of(&ids);
        if paths.is_empty() {
            return;
        }
        if ids.iter().any(|id| self.a == Some(*id) || self.b == Some(*id)) {
            self.release_files(cx);
        }
        let records = self.records(cx);
        cx.spawn(async move |this, cx| {
            let thrown = cx.background_executor().spawn(async move { trash::discard_all(records.as_deref(), &paths) }).await;
            this.update(cx, |panel, cx| panel.deleted(thrown, cx)).ok();
        })
        .detach();
    }

    fn deleted(&mut self, thrown: trash::Thrown, cx: &mut Context<Self>) {
        let trash::Thrown { trashed, gone, failed } = thrown;
        let items = self.forget_all(&gone, cx);
        self.sync_media(cx);
        if !failed.is_empty() {
            let name = |path: &PathBuf| path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let failed: Vec<(String, String)> = failed.iter().map(|(p, e)| (name(p), e.clone())).collect();
            self.say(Severity::Error, format!("Not moved to the trash: {}", reasons(&failed)), cx);
        }
        let said = if let [one] = items.as_slice() { one.name.clone() } else { outputs(items.len()) };
        let Some(trashed) = trashed else {
            if !items.is_empty() {
                let was = if items.len() == 1 { "was" } else { "were" };
                self.say(Severity::Info, format!("{said} {was} gone already."), cx);
            }
            return;
        };
        let items = self.without_thumbs(items, cx);
        let actions = if trash::UNDO {
            let change = self.remember(Change::Trashed { trashed, items });
            vec![self.undo_button(change, cx)]
        } else {
            Vec::new()
        };
        snack::show(Severity::Info, format!("Moved {said} to the trash."), actions, cx);
    }

    /// What Undo keeps of an output needs no picture in memory: it is made again.
    fn without_thumbs(&mut self, items: Vec<OutputItem>, cx: &mut Context<Self>) -> Vec<OutputItem> {
        let bare = |mut item: OutputItem| {
            let thumb = std::mem::replace(&mut item.thumb, Thumb::Unseen);
            self.drop_thumb(OutputItem { thumb, ..item.clone() }, cx);
            item
        };
        items.into_iter().map(bare).collect()
    }

    /// A player keeps its file open, and Windows moves no open file.
    fn release_files(&mut self, cx: &mut Context<Self>) {
        self.media.update(cx, |m, cx| m.set_sources(Vec::new(), cx));
        self.media_key = None;
    }

    pub(in crate::viewer) fn paths_of(&self, ids: &[ItemId]) -> Vec<PathBuf> {
        #[cfg(test)]
        self.counts.lists.set(self.counts.lists.get() + 1);
        self.items_of(ids).into_iter().map(|i| i.path.clone()).collect()
    }

    /// The outputs with these ids, in the order given. Their places come from one map: a lookup each would walk the list
    /// as often as there are ids.
    fn items_of(&self, ids: &[ItemId]) -> Vec<&OutputItem> {
        let places: HashMap<ItemId, usize> = self.items.iter().enumerate().map(|(at, i)| (i.id, at)).collect();
        ids.iter().filter_map(|id| places.get(id).map(|at| &self.items[*at])).collect()
    }

    // ---- copies and moves ----------------------------------------------------------------------

    /// Copy to Folder and Move to Folder: asks where, then sends them there.
    pub(in crate::viewer) fn send_to_folder(&mut self, ids: Vec<ItemId>, moves: bool, cx: &mut Context<Self>) {
        let picked = crate::folders::pick(cx);
        cx.spawn(async move |this, cx| {
            let picked = picked.await;
            this.update(cx, |panel, cx| match picked {
                Ok(Some(dir)) => panel.send(ids, dir, moves, cx),
                Ok(None) => {}
                Err(_) => panel.say(Severity::Error, "The folder dialog did not open. Show in Folder leads to the files.", cx),
            })
            .ok();
        })
        .detach();
    }

    pub(super) fn send(&mut self, ids: Vec<ItemId>, dir: PathBuf, moves: bool, cx: &mut Context<Self>) {
        let paths = self.paths_of(&ids);
        if moves && ids.iter().any(|id| self.a == Some(*id) || self.b == Some(*id)) {
            self.release_files(cx);
        }
        let doing = if moves { "Moving" } else { "Copying" };
        self.working = Some(format!("{doing} {}\u{2026}", outputs(paths.len())));
        cx.notify();
        let records = self.records(cx);
        cx.spawn(async move |this, cx| {
            let to = dir.clone();
            let outcome = cx.background_executor().spawn(async move { transfer::send(records.as_deref(), &paths, &to, moves) }).await;
            this.update(cx, |panel, cx| panel.sent(outcome, dir, moves, cx)).ok();
        })
        .detach();
    }

    fn sent(&mut self, outcome: Outcome, dir: PathBuf, moves: bool, cx: &mut Context<Self>) {
        self.working = None;
        let Outcome { sent, failed } = outcome;
        if !failed.is_empty() {
            let what = if moves { "Not moved" } else { "Not copied" };
            self.say(Severity::Error, format!("{what}: {}", reasons(&failed)), cx);
        }
        let place = dir.file_name().map_or_else(|| dir.display().to_string(), |n| n.to_string_lossy().into_owned());
        let said = if let [one] = sent.as_slice() { one.from.file_name().unwrap_or_default().to_string_lossy().into_owned() } else { outputs(sent.len()) };
        let first = sent.first().map(|s| s.to.clone());
        let mut actions = Vec::new();
        // The mark goes with the file, wherever it lies now.
        if moves {
            // All of one mark at once: each time the marks are put, the whole list is read.
            for mark in [OutputMark::Keep, OutputMark::Reject] {
                let marked = sent.iter().filter(|s| self.marks.given(&s.from) == Some(mark));
                let to: Vec<PathBuf> = marked.map(|s| s.to.clone()).collect();
                if !to.is_empty() {
                    self.put_marks(to, Some(mark), cx);
                }
            }
        }
        if moves && !sent.is_empty() {
            let from: Vec<PathBuf> = sent.iter().map(|s| s.from.clone()).collect();
            let items = self.forget_all(&from, cx);
            let items = self.without_thumbs(items, cx);
            let change = self.remember(Change::Moved { sent, items });
            actions.push(self.undo_button(change, cx));
        }
        self.sync_media(cx);
        // The folder may be one the list shows.
        self.refresh(cx);
        if let Some(first) = first {
            actions.push(Action::new("Show in Folder", move |_, cx| cx.reveal_path(&first)));
            let done = if moves { "Moved" } else { "Copied" };
            snack::show(Severity::Info, format!("{done} {said} to {place}."), actions, cx);
        }
        cx.notify();
    }
}
