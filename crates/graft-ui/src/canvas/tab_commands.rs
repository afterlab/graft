//! What a workflow tab can do beside opening and saving: the preview a single click in the Workflows
//! panel opens, pins, back and forward, closing several tabs with one question, reopening a closed one,
//! moving, renaming, duplicating, and the tabs of the last session. None of it edits a document, except
//! renaming a workflow that has no file yet, which sets its title.

use gpui_kit::*;
use graft_graph::{EditOp, GraphDoc, Transaction};
use graft_types::docfile;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use super::events::CanvasEvent;
use super::tab_book::{Closed, ClosedWork, Preview};
use super::view::CanvasView;
use super::viewport::Viewport;
use super::workflows::{Workflows, title_of};
use crate::editor::{DocModels, Editor};
use crate::import;
use crate::tab_store::{SavedTab, SavedTabs, UnfiledTab};

/// Which tabs a close command is about, seen from one of them. Pinned tabs stay open, except the one
/// [`CloseTabs::This`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseTabs {
    This,
    Others,
    Left,
    Right,
    /// The ones without unsaved changes.
    Saved,
    All,
}

/// Nothing was made or opened in it: closing it loses nothing and reopening it would bring nothing back.
fn is_blank(editor: &Editor) -> bool {
    editor.path().is_none() && !editor.is_dirty() && editor.doc().nodes.is_empty()
}

/// Why a name cannot name a file or a folder, and the path of a workflow file under another name: the same rules
/// for the tab's Rename, the Workflows panel and the assistant's `tidy_workflow`.
pub(crate) use graft_types::docfile::{name_problem, renamed};

/// The first of "Poster copy", "Poster copy 2", "Poster copy 3"... that `taken` does not hold.
pub(crate) fn copy_title(title: &str, taken: &HashSet<String>) -> String {
    docfile::copy_title(title, |t| taken.contains(t))
}

impl CanvasView {
    /// Reads what was typed on the cards and not taken up yet (it is, at the next frame) and closes the open
    /// note, title or number field with its text: the workflow is about to leave the screen, be saved or be
    /// asked whether it has unsaved changes.
    pub fn keep_typed(&mut self, cx: &mut Context<Self>) {
        if self.pending_rebind.is_none() {
            let changes = self.widgets.changes(&self.shared.graph.borrow(), cx);
            for (key, value) in changes {
                let typing = self.coalesce.is_some_and(|t| t.key == key);
                self.commit_value(key, value, typing, cx);
            }
        }
        self.keep_number(cx);
        self.keep_note(cx);
        self.keep_rename(cx);
    }

    // ----- the preview -----

    /// Shows a workflow in the preview tab: in place of the last preview, unless that one was edited, run or
    /// kept. A file that is open already comes on screen in the tab it has. `template` names the starter
    /// template the document was made from.
    pub fn preview_workflow(
        &mut self,
        doc: GraphDoc,
        path: Option<PathBuf>,
        template: Option<String>,
        cx: &mut Context<Self>,
    ) {
        let open = path.as_deref().and_then(|p| self.position_of(p));
        if let Some(i) = open.or_else(|| self.preview_of_template(template.as_deref())) {
            self.activate_workflow(i, cx);
            return;
        }
        let old = self.replaceable_preview(cx).and_then(|uid| self.tab_of(uid));
        let used = path.clone().map(|p| (p, doc.meta.title.clone()));
        let editor = self.make_editor(doc, path);
        let uid = editor.uid();
        self.show_editor(editor, cx);
        if let Some(at) = old {
            let last = self.flows.parked.len() - 1;
            self.move_workflow(last, at + 1, cx);
            let gone = self.drop_tab(at);
            let file = gone.as_ref().and_then(Editor::path);
            if let Some(gone) = gone {
                self.flows.book.replace(gone.uid(), file);
            }
        }
        self.flows.book.preview = Some(Preview { uid, template, used });
        self.changed(cx);
    }

    /// Shows a graph file in the preview tab; says why when it cannot.
    pub fn preview_workflow_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let path = docfile::canonical(path);
        if let Some(i) = self.position_of(&path) {
            return self.activate_workflow(i, cx);
        }
        match Self::read_graph(&path) {
            Ok(doc) => self.preview_workflow(doc, Some(path), None, cx),
            // The importer of other tools' files, or the reason why it cannot be read.
            Err(_) => {
                self.open_workflow_path(path, cx);
            }
        }
    }

    /// The tab that previews the template `name`.
    fn preview_of_template(&self, name: Option<&str>) -> Option<usize> {
        let preview = self.flows.book.preview.as_ref()?;
        (name.is_some() && preview.template.as_deref() == name).then_some(())?;
        self.tab_of(preview.uid)
    }

    /// Keeps the tab that previews the template `name`; false when there is none.
    pub fn keep_template(&mut self, name: &str, cx: &mut Context<Self>) -> bool {
        let Some(i) = self.preview_of_template(Some(name)) else {
            return false;
        };
        self.activate_workflow(i, cx);
        self.keep_preview(self.editor.uid(), cx);
        true
    }

    /// The preview another one may take the place of. One that was edited, runs or is pinned is kept instead.
    fn replaceable_preview(&mut self, cx: &mut Context<Self>) -> Option<u64> {
        let uid = self.flows.book.preview.as_ref()?.uid;
        if uid == self.editor.uid() {
            self.cancel_gesture(cx);
            self.keep_typed(cx);
        }
        let busy = self.editor_of(uid).is_none_or(Editor::is_dirty)
            || self.owners.live(uid).is_some()
            || self.flows.book.is_pinned(uid);
        if busy {
            self.keep_preview(uid, cx);
        }
        (!busy).then_some(uid)
    }

    /// Workflow `uid` is no preview any more: it was edited, run, saved, moved, pinned or opened for good.
    pub fn keep_preview(&mut self, uid: u64, cx: &mut Context<Self>) {
        if !self.flows.book.is_preview(uid) {
            return;
        }
        let used = self.flows.book.preview.take().and_then(|p| p.used);
        if let Some((path, title)) = used {
            cx.emit(CanvasEvent::PathUsed { path, title });
        }
        if let Some(editor) = self.editor_of(uid) {
            let (doc, path) = (editor.doc(), editor.path());
            Self::check_plugins(&doc, path.as_deref(), cx);
        }
        self.changed(cx);
    }

    // ----- closing and reopening -----

    pub fn active_tab(&self) -> usize {
        self.flows.active
    }

    /// The workflows a close command at tab `i` is about.
    pub fn tabs_to_close(&self, which: CloseTabs, i: usize) -> Vec<u64> {
        self.workflows()
            .into_iter()
            .enumerate()
            .filter(|(at, w)| match which {
                CloseTabs::This => *at == i,
                _ if w.pinned => false,
                CloseTabs::Others => *at != i,
                CloseTabs::Left => *at < i,
                CloseTabs::Right => *at > i,
                CloseTabs::Saved => !w.dirty,
                CloseTabs::All => true,
            })
            .map(|(_, w)| w.uid)
            .collect()
    }

    /// Closes the tabs a command is about, seen from tab `i`: at once, or when any of them has unsaved changes
    /// after one question of the shell (Save / Discard / Cancel), which closes them through
    /// [`Self::close_forced`].
    pub fn close_tabs(&mut self, which: CloseTabs, i: usize, cx: &mut Context<Self>) {
        self.keep_typed(cx);
        let uids = self.tabs_to_close(which, i);
        let unsaved = |uid: &u64| self.editor_of(*uid).is_some_and(Editor::is_dirty);
        if uids.iter().any(unsaved) {
            cx.emit(CanvasEvent::ConfirmClose { uids });
        } else {
            self.close_forced(&uids, cx);
        }
    }

    /// Closes these workflows whatever their unsaved state (the user chose Discard, or another client closed
    /// the document). The most recently used one that stays comes on screen; a run goes on in the Queue.
    pub fn close_forced(&mut self, uids: &[u64], cx: &mut Context<Self>) {
        let tabs: Vec<(usize, u64)> = uids.iter().filter_map(|u| Some((self.tab_of(*u)?, *u))).collect();
        if tabs.is_empty() {
            return;
        }
        // Reopening goes backwards: each one's place is the one it has with those closed before it gone.
        for (n, (at, uid)) in tabs.iter().enumerate() {
            let before = tabs[..n].iter().filter(|(other, _)| other < at).count();
            self.remember_closed(*at, at - before, *uid);
        }
        let gone: HashSet<u64> = tabs.iter().map(|(_, u)| *u).collect();
        let next = self.flows.book.used().iter().copied().find(|u| !gone.contains(u));
        if gone.contains(&self.editor.uid())
            && let Some(next) = next.and_then(|u| self.tab_of(u))
            && let Some(uid) = self.show_workflow(next, cx)
        {
            self.flows.book.land(uid);
        }
        for uid in &gone {
            self.flows.made.remove(uid);
            if let Some(editor) = self.editor_of(*uid) {
                editor.forget_recovery();
            }
            if *uid != self.editor.uid()
                && let Some(at) = self.tab_of(*uid)
            {
                drop(self.drop_tab(at));
                self.flows.book.forget(*uid);
            }
        }
        // Every tab was closed: a blank workflow takes the place of the last one.
        if gone.contains(&self.editor.uid()) {
            let blank = self.make_editor(GraphDoc::new("Untitled"), None);
            self.replace_active(blank, cx);
            self.viewport = Viewport::default();
            self.pending_fit = false;
        }
        self.changed(cx);
    }

    /// Takes tab `at`, which is not on screen, out of the row.
    fn drop_tab(&mut self, at: usize) -> Option<Editor> {
        if at == self.flows.active {
            return None;
        }
        let gone = self.flows.parked.remove(at)?;
        if self.flows.active > at {
            self.flows.active -= 1;
        }
        self.forget_runs(gone.runs);
        Some(gone.editor)
    }

    /// Keeps tab `i` for Reopen, which puts it back at `at`.
    fn remember_closed(&mut self, i: usize, at: usize, uid: u64) {
        let Some(editor) = self.editor_at(i).filter(|e| !is_blank(e)) else {
            return;
        };
        let what = match editor.path() {
            Some(path) if path.is_file() => ClosedWork::File(path),
            _ => ClosedWork::Doc { doc: editor.doc(), unsaved: editor.is_dirty() },
        };
        let pinned = self.flows.book.is_pinned(uid);
        self.flows.book.closed(Closed { what, at, pinned });
    }

    /// Opens the tab closed last again, where it was: the same file, or the document of one that had none.
    pub fn reopen_closed(&mut self, cx: &mut Context<Self>) {
        while let Some(tab) = self.flows.book.reopen() {
            match tab.what {
                // Opened again some other way since.
                ClosedWork::File(path) if self.position_of(&path).is_some() => continue,
                ClosedWork::File(path) => {
                    if !path.is_file() {
                        self.notice(format!("{} is not there any more.", path.display()));
                        return cx.notify();
                    }
                    if !self.open_workflow_path(path, cx) {
                        return;
                    }
                }
                ClosedWork::Doc { doc, unsaved } => {
                    self.open_workflow((*doc).clone(), None, cx);
                    if unsaved {
                        self.editor.with(|s| s.mark_unsaved());
                    }
                }
            }
            let uid = self.editor.uid();
            self.flows.book.set_pinned(uid, tab.pinned);
            let last = self.flows.parked.len() - 1;
            self.move_workflow(self.flows.active, tab.at.min(last), cx);
            self.order_pins();
            return self.changed(cx);
        }
        self.notice("No workflow was closed yet");
        cx.notify();
    }

    pub fn can_reopen(&self) -> bool {
        self.flows.book.can_reopen()
    }

    // ----- moving between tabs -----

    /// Whether Back (or Forward) has a workflow to go to.
    pub fn can_go(&self, back: bool) -> bool {
        self.flows.book.can_step(back, |uid| self.tab_of(uid).is_some())
    }

    /// Back or forward through the workflows visited. A preview that gave its place to another one is
    /// previewed again.
    pub fn go(&mut self, back: bool, cx: &mut Context<Self>) {
        let open: HashSet<u64> = self.flows.book.used().iter().copied().collect();
        let Some(uid) = self.flows.book.step(back, |u| open.contains(&u)) else {
            return;
        };
        if let Some(i) = self.tab_of(uid) {
            self.show_workflow(i, cx);
            self.flows.book.land(uid);
            return self.changed(cx);
        }
        let Some(path) = self.flows.book.replaced(uid).map(Path::to_path_buf) else {
            return;
        };
        // The step is noted already: opening the file is no visit of its own.
        let steps = self.flows.book.steps();
        self.preview_workflow_path(path, cx);
        self.flows.book.set_steps(steps);
        self.flows.book.renumber(uid, self.editor.uid());
        self.changed(cx);
    }

    /// The tab with this number in the row, from 1.
    pub fn go_to_tab(&mut self, number: usize, cx: &mut Context<Self>) {
        if let Some(i) = number.checked_sub(1) {
            self.activate_workflow(i, cx);
        }
    }

    /// The open workflows, the most recently used first (the tab switcher's list).
    pub fn recently_used(&self) -> Vec<super::WorkflowInfo> {
        let mut tabs = self.workflows();
        let used = self.flows.book.used();
        tabs.sort_by_key(|w| used.iter().position(|u| *u == w.uid).unwrap_or(usize::MAX));
        tabs
    }

    // ----- order and pins -----

    /// Drops the tab of `uid` in the gap before tab `gap` (the number of tabs: after the last one). Among the
    /// pinned tabs it is pinned, past them it is not; at the line between them it stays what it was.
    pub fn place_workflow(&mut self, uid: u64, gap: usize, cx: &mut Context<Self>) {
        let Some(from) = self.tab_of(uid) else { return };
        let to = if gap > from { gap - 1 } else { gap }.min(self.flows.parked.len() - 1);
        let others = (0..self.flows.parked.len())
            .filter(|&i| i != from)
            .filter_map(|i| self.uid_at(i))
            .filter(|u| self.flows.book.is_pinned(*u))
            .count();
        if to != others {
            self.flows.book.set_pinned(uid, to < others);
        }
        self.keep_preview(uid, cx);
        self.move_workflow(from, to, cx);
        self.changed(cx);
    }

    /// Pins the tab (it joins the pinned ones at the left end) or unpins it (it becomes the first of the others).
    pub fn toggle_pin(&mut self, uid: u64, cx: &mut Context<Self>) {
        if self.tab_of(uid).is_none() {
            return;
        }
        let on = !self.flows.book.is_pinned(uid);
        self.flows.book.set_pinned(uid, on);
        self.keep_preview(uid, cx);
        if on {
            self.order_pins();
        } else if let Some(from) = self.tab_of(uid) {
            let pinned = self.workflows().iter().filter(|w| w.pinned).count();
            self.move_workflow(from, pinned, cx);
        }
        self.changed(cx);
    }

    /// Puts the pinned tabs first; each group keeps its order.
    pub(super) fn order_pins(&mut self) {
        let on_screen = self.editor.uid();
        let Workflows { parked, active, book, .. } = &mut self.flows;
        let mut slots: Vec<_> = parked
            .drain(..)
            .enumerate()
            .map(|(i, slot)| {
                let uid = slot.as_ref().map_or(on_screen, |p| p.editor.uid());
                (i == *active, !book.is_pinned(uid), slot)
            })
            .collect();
        slots.sort_by_key(|(_, loose, _)| *loose);
        *active = slots.iter().position(|(on, ..)| *on).unwrap_or(0);
        parked.extend(slots.into_iter().map(|(.., slot)| slot));
    }

    // ----- names and copies -----

    /// What the rename field of a tab opens with: the file's name without its extension, or the title.
    pub fn name_of(&self, uid: u64) -> Option<String> {
        self.editor_of(uid).map(title_of)
    }

    /// Renames the file of workflow `uid` in its folder; the document, saved or not, stays as it is. A workflow
    /// without a file gets the name as its title, an edit like any other.
    pub fn rename_workflow(&mut self, uid: u64, name: &str, cx: &mut Context<Self>) -> Result<(), String> {
        let name = name.trim();
        let Some(editor) = self.editor_of(uid) else { return Ok(()) };
        if title_of(editor) == name {
            return Ok(());
        }
        if let Some(why) = name_problem(name) {
            return Err(why);
        }
        if editor.path().as_deref().is_some_and(crate::start::templates::is_shipped) {
            return Err(graft_core::templates::SHIPPED_KEEPS_ITS_FILE.into());
        }
        let Some(old) = editor.path() else {
            let mut meta = editor.doc().meta.clone();
            let label = format!("Rename {} to {name}", title_of(editor));
            meta.title = name.to_owned();
            let tx = Transaction { ops: vec![EditOp::SetMeta { meta }], label: Some(label), coalesce: None };
            self.apply_to(uid, tx, cx)?;
            self.keep_preview(uid, cx);
            self.changed(cx);
            return Ok(());
        };
        let title = editor.doc().meta.title.clone();
        let new = renamed(&old, name);
        self.move_files(&old, &new, cx)?;
        self.keep_preview(uid, cx);
        cx.emit(CanvasEvent::PathUsed { path: new, title });
        self.changed(cx);
        Ok(())
    }

    /// An agent's rename of a workflow's file (`tidy_workflow`) comes here when this window holds the workflow, and goes
    /// as the tab's Rename does; the engine renames it itself only when no window holds it.
    pub(super) fn take_renames(&self, engine: &std::sync::Arc<graft_core::LocalEngine>, cx: &mut Context<Self>) {
        type Done = Option<Result<PathBuf, String>>;
        let (tx, asks) = async_channel::unbounded::<(graft_core::DocId, String, async_channel::Sender<Done>)>();
        engine.set_renamer(std::sync::Arc::new(move |doc, name| {
            let tx = tx.clone();
            Box::pin(async move {
                let (answer, done) = async_channel::bounded(1);
                tx.send((doc, name, answer)).await.ok()?;
                done.recv().await.ok()?
            })
        }));
        cx.spawn(async move |this, cx| {
            while let Ok((doc, name, answer)) = asks.recv().await {
                let done = this.update(cx, |c, cx| c.rename_document(&doc, &name, cx));
                let gone = done.is_err();
                let _ = answer.send(done.ok().flatten()).await;
                if gone {
                    break;
                }
            }
        })
        .detach();
    }

    /// A file of ComfyUI that an agent opens (`open_graph path`) is converted here, with the nodes and models this window
    /// knows. The engine opens what it gives, and the workflow gets its tab as any other that arrives.
    pub(super) fn take_imports(&self, engine: &std::sync::Arc<graft_core::LocalEngine>, cx: &mut Context<Self>) {
        type Done = Option<Result<graft_core::Imported, String>>;
        let (tx, asks) = async_channel::unbounded::<(PathBuf, async_channel::Sender<Done>)>();
        engine.set_importer(std::sync::Arc::new(move |path| {
            let tx = tx.clone();
            Box::pin(async move {
                let (answer, done) = async_channel::bounded(1);
                tx.send((path, answer)).await.ok()?;
                done.recv().await.ok()?
            })
        }));
        cx.spawn(async move |this, cx| {
            while let Ok((path, answer)) = asks.recv().await {
                let label = import::file_label(&path);
                let found = cx.background_executor().spawn(async move { import::comfy_in(&path) }).await;
                let done = this.update(cx, |c, _| found.map(|doc| c.converted(&doc, &label)));
                let gone = done.is_err();
                let _ = answer.send(done.ok().flatten()).await;
                if gone {
                    break;
                }
            }
        })
        .detach();
    }

    fn converted(&self, doc: &import::comfy::ComfyDoc, source: &str) -> Result<graft_core::Imported, String> {
        let models = self.engine.as_ref().map(|e| e.models());
        let made = import::import_comfy(doc, source, self.editor.catalog(), models.as_deref())
            .map_err(|e| format!("the ComfyUI workflow could not be converted: {e}"))?;
        Ok(graft_core::Imported { graph: made.doc, left_out: made.report })
    }

    /// Renames the file of the workflow whose engine document is `doc` as its tab's Rename does, and gives its new
    /// path; `None` when this window does not hold it.
    pub fn rename_document(&mut self, doc: &graft_core::DocId, name: &str, cx: &mut Context<Self>) -> Option<Result<PathBuf, String>> {
        let uid = self.uid_of_doc(doc)?;
        let done = self.rename_workflow(uid, name, cx);
        Some(done.and_then(|()| self.editor_of(uid).and_then(Editor::path).ok_or_else(|| "The workflow has no file.".to_owned())))
    }

    /// A copy of workflow `uid` as it is now, unsaved changes included, in a tab of its own beside it. It is in
    /// no file until it is saved, and says so; input files named relative to the original's folder are named
    /// in full, so it runs at once.
    pub fn duplicate_workflow(&mut self, uid: u64, cx: &mut Context<Self>) {
        if uid == self.editor.uid() {
            self.keep_typed(cx);
        }
        let Some(editor) = self.editor_of(uid) else { return };
        let (mut doc, path) = ((*editor.doc()).clone(), editor.path());
        let taken: HashSet<String> = self.workflows().into_iter().map(|w| w.title).collect();
        doc.meta.title = copy_title(&title_of(editor), &taken);
        doc.id = GraphDoc::new("").id;
        if let (Some(engine), Some(from)) = (&self.engine, editor.doc_id()) {
            engine.copy_made(from, &doc);
        }
        if let Some(dir) = path.as_deref().and_then(Path::parent) {
            self.name_inputs_in_full(&mut doc, dir);
        }
        self.activate_workflow(self.tab_of(uid).unwrap_or(self.flows.active), cx);
        let copy = self.make_editor(doc, None);
        let home = path.as_deref().filter(|p| !self.is_template(p)).and_then(Path::parent);
        self.flows.beside = home.map(|dir| (copy.uid(), dir.to_path_buf()));
        copy.with(|s| s.mark_unsaved());
        self.show_editor(copy, cx);
        if let Some(at) = self.tab_of(uid) {
            self.move_workflow(self.flows.active, at + 1, cx);
            self.order_pins();
        }
        self.changed(cx);
    }

    /// Input files of `doc` named relative to `dir` get their full path, and it goes on reading them.
    pub(super) fn name_inputs_in_full(&self, doc: &mut GraphDoc, dir: &Path) {
        if let Some(engine) = &self.engine {
            engine.files_stay(&doc.id, dir);
        }
        graft_graph::name_inputs_in_full(doc, dir, &**self.editor.catalog(), &DocModels);
    }

    /// A new document with what the workflow file `path` holds (a shipped example).
    pub fn copy_of(&self, path: &Path) -> Result<GraphDoc, String> {
        let mut doc = Self::read_graph(path)?;
        doc.id = GraphDoc::new("").id;
        if let Some(dir) = path.parent() {
            self.name_inputs_in_full(&mut doc, dir);
        }
        Ok(doc)
    }

    // ----- the tabs of the last session -----

    /// The open workflows, as the next start opens them: the ones that have a file, and the places of the others.
    pub fn saved_tabs(&self) -> SavedTabs {
        let tabs = |list: Vec<super::WorkflowInfo>| {
            list.into_iter().filter_map(|w| {
                // A path that is not text cannot be written down.
                let path = w.path.filter(|p| p.to_str().is_some())?;
                Some(SavedTab { path, pinned: w.pinned, preview: w.preview })
            })
        };
        let (row, used) = (self.workflows(), self.recently_used());
        let unfiled = row.iter().enumerate().filter(|(_, w)| w.path.is_none()).filter_map(|(at, w)| {
            let editor = self.editor_of(w.uid).filter(|e| !is_blank(e))?;
            let used = used.iter().position(|u| u.uid == w.uid)?;
            Some(UnfiledTab { doc: editor.doc_id()?.0.clone(), at, used, pinned: w.pinned })
        });
        SavedTabs { unfiled: unfiled.collect(), tabs: tabs(row).collect(), recent: tabs(used).map(|t| t.path).collect(), ..SavedTabs::default() }
    }

    /// Opens the tabs of the last session in their order, with their pins, and shows the one that was on screen
    /// last, unless something is open already. One with unsaved work in the recovery folder comes back with that
    /// instead of its file. Returns how many there are; a file that cannot be read is named in a notice and leaves
    /// no tab.
    pub fn restore_tabs(&mut self, saved: &SavedTabs, cx: &mut Context<Self>) -> usize {
        let blank = self.blank_alone().then(|| self.editor.uid());
        let recovered = self.open_recovered();
        let mut missing = Vec::new();
        let mut order: Vec<u64> = Vec::new();
        for tab in &saved.tabs {
            let path = docfile::canonical(&tab.path);
            let uid = match self.position_of(&path).and_then(|i| self.uid_at(i)) {
                Some(uid) => uid,
                None => match Self::read_graph(&path) {
                    Ok(doc) => {
                        let used = tab.preview.then(|| (path.clone(), doc.meta.title.clone()));
                        let editor = self.make_editor(doc, Some(path));
                        let uid = editor.uid();
                        self.flows.parked.push(Some(Self::parked(editor)));
                        if tab.preview {
                            self.flows.book.preview = Some(Preview { uid, template: None, used });
                        }
                        uid
                    }
                    Err(e) => {
                        tracing::warn!("a tab of the last session was not opened: {e}");
                        missing.push(docfile::stem(&path).unwrap_or_else(|| path.display().to_string()));
                        continue;
                    }
                },
            };
            self.flows.book.set_pinned(uid, tab.pinned);
            order.push(uid);
        }
        if !missing.is_empty() {
            self.notice(format!("Not opened again, the file cannot be read: {}", missing.join(", ")));
        }
        let unfiled: Vec<(&UnfiledTab, u64)> =
            saved.unfiled.iter().filter_map(|t| Some((t, recovered.iter().find(|(id, _)| *id == t.doc)?.1))).filter(|(_, uid)| !order.contains(uid)).collect();
        for (tab, uid) in &unfiled {
            self.flows.book.set_pinned(*uid, tab.pinned);
            order.insert(tab.at.min(order.len()), *uid);
        }
        // The ones the list of tabs does not know go last.
        order.extend(recovered.iter().map(|(_, uid)| *uid).filter(|uid| !order.contains(uid)).collect::<Vec<_>>());
        if order.is_empty() {
            return 0;
        }
        // By last use, so closing and the switcher go on as before.
        let mut by_use: Vec<(usize, u64)> = order
            .iter()
            .filter_map(|uid| {
                let path = self.editor_of(*uid)?.path()?;
                let rank = saved.recent.iter().position(|p| docfile::canonical(p) == path);
                Some((rank.unwrap_or(usize::MAX), *uid))
            })
            .collect();
        by_use.sort();
        let mut by_use: Vec<u64> = by_use.into_iter().map(|(_, uid)| uid).collect();
        let mut last = unfiled;
        last.sort_by_key(|(tab, _)| tab.used);
        for (tab, uid) in last {
            by_use.insert(tab.used.min(by_use.len()), uid);
        }
        by_use.extend(order.iter().copied().filter(|uid| !by_use.contains(uid)).collect::<Vec<_>>());
        for uid in &by_use {
            if *uid != self.editor.uid() {
                self.flows.book.add(*uid);
            }
        }
        if let Some(blank) = blank {
            if let Some(i) = by_use.first().and_then(|uid| self.tab_of(*uid))
                && let Some(uid) = self.show_workflow(i, cx)
            {
                self.flows.book.land(uid);
            }
            if let Some(at) = self.tab_of(blank) {
                drop(self.drop_tab(at));
                self.flows.book.forget(blank);
            }
        }
        self.order_as(&order);
        self.order_pins();
        if let Some(engine_side) = self.editor_at(self.flows.active) {
            engine_side.activate();
        }
        self.changed(cx);
        order.len()
    }

    /// Puts the tabs in the order of `first`, then the others.
    fn order_as(&mut self, first: &[u64]) {
        let on_screen = self.editor.uid();
        let rank = |uid: u64| first.iter().position(|u| *u == uid).unwrap_or(usize::MAX);
        let Workflows { parked, active, .. } = &mut self.flows;
        let mut slots: Vec<_> = parked
            .drain(..)
            .map(|slot| (rank(slot.as_ref().map_or(on_screen, |p| p.editor.uid())), slot))
            .collect();
        slots.sort_by_key(|(rank, _)| *rank);
        *active = slots.iter().position(|(_, slot)| slot.is_none()).unwrap_or(0);
        parked.extend(slots.into_iter().map(|(_, slot)| slot));
    }
}

#[cfg(test)]
mod tests {
    use super::{copy_title, name_problem};

    #[test]
    fn a_copy_gets_the_next_free_name() {
        let taken = |names: &[&str]| names.iter().map(|n| (*n).to_owned()).collect();
        assert_eq!(copy_title("Poster", &taken(&["Poster"])), "Poster copy");
        assert_eq!(copy_title("Poster", &taken(&["Poster copy"])), "Poster copy 2");
        assert_eq!(
            copy_title("Poster copy 2", &taken(&["Poster copy", "Poster copy 2"])),
            "Poster copy 3"
        );
        assert_eq!(copy_title("Photo copyist", &taken(&[])), "Photo copyist copy");
    }

    #[test]
    fn names_no_system_takes_are_refused() {
        for bad in ["", "a/b", "a\\b", "what?", "a:b", ".hidden", "end.", "tab\t"] {
            assert!(name_problem(bad).is_some(), "{bad:?}");
        }
        for good in ["Poster", "Poster 2.5", "Über uns", "a-b_c (1)"] {
            assert!(name_problem(good).is_none(), "{good:?}");
        }
    }
}
