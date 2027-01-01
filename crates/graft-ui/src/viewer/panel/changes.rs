//! What a person does to the outputs, and the way back: marks, the trash, copies and moves. Ctrl+Z undoes the last of
//! them, whatever it was.

use gpui_kit::*;
use graft_core::OutputMark;
use std::collections::HashSet;
use std::path::PathBuf;

use super::{After, OutputsPanel, ViewMode};
use crate::bridge::Severity;
use crate::snack::{self, Action};
use crate::viewer::item::{ItemId, OutputItem, Thumb};
use crate::viewer::transfer::{self, Outcome, Sent};
use crate::viewer::trash;

/// Changes Undo remembers: a night's worth of marks.
const REMEMBERED: usize = 1000;
/// Failures named in one message.
const NAMED: usize = 3;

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
                        for s in &back.sent {
                            if let Some(old) = panel.forget(&s.to, cx) {
                                panel.drop_thumb(old, cx);
                            }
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
        if self.mode == ViewMode::Mask || self.asks() {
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

    /// Whether a question waits for its answer.
    pub(in crate::viewer) fn asks(&self) -> bool {
        self.confirm_delete.is_some() || !self.confirm_many.is_empty()
    }

    /// Delete was chosen for an output: select it, so the question is under the picture it is about, and ask. One of a
    /// selection stands for all of it.
    pub(in crate::viewer) fn ask_delete(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if self.chosen.contains(&id) {
            let ids = self.targets();
            return self.ask_delete_many(ids, cx);
        }
        if self.a != Some(id) && self.b != Some(id) {
            self.select_a(id, cx);
        }
        self.confirm_many.clear();
        self.confirm_delete = Some(id);
        cx.notify();
    }

    pub(in crate::viewer) fn ask_delete_many(&mut self, ids: Vec<ItemId>, cx: &mut Context<Self>) {
        self.confirm_delete = None;
        self.confirm_many = ids;
        cx.notify();
    }

    /// Every rejected output the filters show.
    pub(in crate::viewer) fn ask_delete_rejected(&mut self, cx: &mut Context<Self>) {
        let ids = self.visible().filter(|(_, i)| i.mark == Some(OutputMark::Reject)).map(|(_, i)| i.id).collect();
        self.ask_delete_many(ids, cx);
    }

    /// The answer is no.
    pub(in crate::viewer) fn keep_all(&mut self, cx: &mut Context<Self>) {
        self.confirm_delete = None;
        self.confirm_many.clear();
        cx.notify();
    }

    /// Enter: yes to the question. False when there is none.
    pub(in crate::viewer) fn confirm_it(&mut self, cx: &mut Context<Self>) -> bool {
        let ids = match self.confirm_delete {
            Some(id) => vec![id],
            None => std::mem::take(&mut self.confirm_many),
        };
        let asked = !ids.is_empty();
        if asked {
            self.delete(ids, cx);
        }
        asked
    }

    /// Moves outputs to the system's trash with what was saved beside them, after the confirmation.
    pub(in crate::viewer) fn delete(&mut self, ids: Vec<ItemId>, cx: &mut Context<Self>) {
        self.keep_all(cx);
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
        ids.iter().filter_map(|id| self.item(*id)).map(|i| i.path.clone()).collect()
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
        for s in &sent {
            if let Some(mark) = self.marks.given(&s.from).filter(|_| moves) {
                self.put_marks(vec![s.to.clone()], Some(mark), cx);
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
