//! Workflow files and folders renamed, moved or thrown away from the Workflows panel (and a tab's Rename) while
//! they may be open: the tabs follow with their unsaved work, and an input file named relative to a workflow's
//! folder is named in full when the new place would miss it.

use gpui_kit::*;
use graft_core::LocalEngine;
use graft_graph::{FileSite, GraphDoc, Transaction, file_sites, rewrite_in_place, rewrite_ops};
use graft_types::{FileRef, docfile, fs_util};
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use super::events::CanvasEvent;
use super::view::CanvasView;
use crate::editor::{Catalog, DocModels, Editor, MAX_GRAPH_BYTES, read_bounded};

/// A file or folder that went from one path to another.
#[derive(Clone)]
pub(crate) struct Move {
    pub from: PathBuf,
    pub to: PathBuf,
}

impl Move {
    /// Where `path` is now; none when it did not move.
    pub fn of(&self, path: &Path) -> Option<PathBuf> {
        let rest = path.strip_prefix(&self.from).ok()?;
        Some(match rest.as_os_str().is_empty() {
            true => self.to.clone(),
            false => self.to.join(rest),
        })
    }
}

/// `path` without `.` and `..`: a folder on the way may be gone, so the disk cannot be asked.
fn plain(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => drop(out.pop()),
            part => out.push(part),
        }
    }
    out
}

/// The input files of `doc`, whose file was `old` and is `new`, that would not be found any more, each with its
/// full path.
fn lost_inputs(doc: &GraphDoc, specs: &Catalog, old: &Path, new: &Path, moved: &Move) -> Vec<(FileSite, FileRef)> {
    let (Some(old_dir), Some(new_dir)) = (old.parent(), new.parent()) else { return Vec::new() };
    file_sites(doc, specs, &DocModels)
        .into_iter()
        .filter_map(|site| {
            let before = plain(&site.file.resolve_in(old_dir));
            // A full path that did not move is the same as before: the disk is not asked about it.
            if Path::new(&site.file.path).is_absolute() && moved.of(&before).is_none() {
                return None;
            }
            let now = docfile::canonical(moved.of(&before).unwrap_or(before));
            if !now.is_file() || docfile::canonical(site.file.resolve_in(new_dir)) == now {
                return None;
            }
            let file = FileRef { path: now.to_str()?.to_owned(), sha256: site.file.sha256.clone() };
            Some((site, file))
        })
        .collect()
}

/// The same for the workflow file `new` on disk, written again only when an input needs it.
fn mend_file(new: &Path, specs: &Catalog, moved: &Move, engine: Option<&LocalEngine>) -> Result<(), String> {
    let back = Move { from: moved.to.clone(), to: moved.from.clone() };
    let Some(old) = back.of(new) else { return Ok(()) };
    let mut doc = read_bounded(new, MAX_GRAPH_BYTES, "a workflow").and_then(|t| GraphDoc::load(&t).map_err(|e| e.to_string()))?;
    let changes = lost_inputs(&doc, specs, &old, new, moved);
    if changes.is_empty() {
        return Ok(());
    }
    rewrite_in_place(&mut doc, &changes);
    if let (Some(engine), Some(dir)) = (engine, old.parent()) {
        engine.arrived_from(&doc, new);
        engine.files_stay(&doc.id, dir);
    }
    fs_util::write_atomic(new, doc.to_json_pretty().as_bytes()).map_err(|e| e.to_string())
}

/// Renames on disk; a file goes to another drive as a copy.
fn rename_or_copy(from: &Path, to: &Path) -> Result<(), String> {
    let failed = |e: std::io::Error| format!("Could not move {}: {e}", from.display());
    match fs_util::rename(from, to) {
        Err(e) if e.kind() == ErrorKind::CrossesDevices && from.is_file() => {
            std::fs::copy(from, to).map_err(failed)?;
            fs_util::remove_file(from).map_err(failed)
        }
        Err(e) if e.kind() == ErrorKind::CrossesDevices => Err(format!("{} is on another drive: move it in the file manager.", from.display())),
        done => done.map_err(failed),
    }
}

impl CanvasView {
    /// The open workflows whose file is `path` or in that folder.
    fn open_under(&self, path: &Path) -> Vec<(u64, PathBuf)> {
        let file = |e: &Editor| Some((e.uid(), e.path()?));
        (0..self.flows.parked.len()).filter_map(|i| self.editor_at(i).and_then(file)).filter(|(_, p)| p.starts_with(path)).collect()
    }

    /// Renames or moves a workflow file, or a folder with all in it. A name that is taken is refused; open
    /// workflows keep their tab and their unsaved work.
    pub fn move_files(&mut self, from: &Path, to: &Path, cx: &mut Context<Self>) -> Result<(), String> {
        let from = docfile::canonical(from);
        if from == to {
            return Ok(());
        }
        self.keep_typed(cx);
        let open = self.open_under(&from);
        if open.iter().any(|(uid, _)| self.flows.writing.contains(uid)) {
            return Err("The workflow is being saved: try again in a moment.".into());
        }
        if to.starts_with(&from) {
            return Err("A folder cannot be moved into itself.".into());
        }
        // "poster" to "Poster" is the same file where names ignore case.
        if to.exists() && docfile::canonical(to) != from {
            return Err(format!("{} is there already.", to.display()));
        }
        rename_or_copy(&from, to)?;
        if self.is_template(&from) {
            graft_core::templates::own::renamed(&from, to);
        }
        let moved = Move { from, to: docfile::canonical(to) };
        let specs: Arc<Catalog> = self.editor.catalog().clone();
        self.mend_disk(&moved, specs.clone(), cx);
        for (uid, old) in open {
            let (Some(new), Some(editor)) = (moved.of(&old), self.editor_of(uid)) else { continue };
            let (doc, clean) = (editor.doc(), !editor.is_dirty());
            let ops = rewrite_ops(&doc, &lost_inputs(&doc, &specs, &old, &new, &moved));
            if !ops.is_empty() {
                if let (Some(engine), Some(dir)) = (&self.engine, old.parent()) {
                    engine.files_stay(&doc.id, dir);
                }
                let tx = Transaction { ops, label: Some("Keep the input files".into()), coalesce: None };
                self.apply_to(uid, tx, cx)?;
            }
            if let Some(editor) = self.editor_of(uid) {
                editor.with(|s| if clean { s.mark_saved(new) } else { s.file_moved(new) });
            }
        }
        self.flows.book.moved(&moved);
        for dir in self.flows.last_dir.iter_mut().chain(self.flows.beside.as_mut().map(|(_, dir)| dir)) {
            if let Some(new) = moved.of(dir) {
                *dir = new;
            }
        }
        self.refresh(cx);
        cx.emit(CanvasEvent::FilesMoved { from: moved.from, to: moved.to });
        self.changed(cx);
        Ok(())
    }

    /// Mends the workflows on disk: one file at once, the ones of a folder in the background.
    fn mend_disk(&self, moved: &Move, specs: Arc<Catalog>, cx: &mut Context<Self>) {
        let (moved, folder, engine) = (moved.clone(), moved.to.is_dir(), self.engine.clone());
        let mend = move || {
            let files = if folder { crate::workflows::walk(&moved.to) } else { vec![moved.to.clone()] };
            for file in files {
                if let Err(e) = mend_file(&file, &specs, &moved, engine.as_deref()) {
                    tracing::warn!("the input files of {} were not looked at: {e}", file.display());
                }
            }
        };
        match folder {
            true => cx.background_executor().spawn(async move { mend() }).detach(),
            false => mend(),
        }
    }

    /// One edit of workflow `uid`, on screen or not.
    pub(super) fn apply_to(&mut self, uid: u64, tx: Transaction, cx: &mut Context<Self>) -> Result<(), String> {
        if uid == self.editor.uid() {
            self.transact(tx, cx);
        } else if let Some(i) = self.tab_of(uid)
            && let Some(parked) = self.flows.parked[i].as_mut()
        {
            parked.editor.apply(tx).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Folders changed where outputs go: the folder the save nodes show is worked out again.
    pub fn folders_changed(&mut self, cx: &mut Context<Self>) {
        self.refresh(cx);
        cx.notify();
    }

    /// The file or folder `path` went to the trash: its workflows close, except those with unsaved changes.
    pub fn files_trashed(&mut self, path: &Path, cx: &mut Context<Self>) {
        self.keep_typed(cx);
        let clean = |(uid, _): &(u64, PathBuf)| self.editor_of(*uid).is_some_and(|e| !e.is_dirty());
        let uids: Vec<u64> = self.open_under(path).into_iter().filter(clean).map(|(uid, _)| uid).collect();
        self.close_forced(&uids, cx);
    }
}
