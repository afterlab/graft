//! Recovery: documents with unsaved changes are written to `<data>/recovery/` on a timer (and when the engine or
//! the window lets go of them) and removed when the document is saved, closed or discarded. What is there at a
//! start is work nobody gave up: the app opens it again, after a crash and when a headless engine hands over.

use super::{LocalEngine, docs::DocEntry};
use crate::{
    CoreError, DocId, EngineEvent, Result,
    util::{io_err, lock, other, rfc3339_now, write_atomic},
};
use graft_graph::GraphDoc;
use serde::{Deserialize, Serialize};
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

const FORMAT: &str = "graft.recovery";
const SUFFIX: &str = ".recovery.json";
/// A file an alpha left behind for a reason that is not known: kept for a while, never opened.
const OLD_SUFFIX: &str = ".recovery.old.json";
/// Files that were not opened go after this time.
const KEEP: Duration = Duration::from_secs(30 * 24 * 3600);

#[derive(Serialize, Deserialize)]
struct RecoveryFile {
    format: String,
    /// The version that wrote it. The alphas wrote none, and did not open these files again.
    #[serde(default)]
    graft: Option<String>,
    /// The document id in the engine that wrote the file.
    doc: DocId,
    title: String,
    /// The file the document was opened from or last saved to.
    path: Option<PathBuf>,
    saved_at: String,
    graph: GraphDoc,
}

/// One recoverable document, as listed after a start.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RecoveryInfo {
    /// Pass to `restore_recovery`.
    pub id: String,
    pub title: String,
    pub path: Option<PathBuf>,
    pub saved_at: String,
    pub bytes: u64,
}

impl LocalEngine {
    pub fn recovery_dir(&self) -> PathBuf {
        self.config.data_dir.join("recovery")
    }

    fn recovery_path(&self, doc: &DocId) -> PathBuf {
        self.recovery_dir().join(format!("{}{SUFFIX}", doc.0))
    }

    pub(crate) fn remove_recovery_file(&self, doc: &DocId) {
        let _ = fs::remove_file(self.recovery_path(doc));
    }

    /// Writes every document that has unsaved changes and changed since its last recovery write, and removes
    /// the file of one that has none any more. Returns how many files were written.
    pub fn write_recovery(&self) -> usize {
        let mut table = lock(&self.docs);
        let docs = table.docs.iter_mut();
        docs.filter_map(|(id, entry)| self.keep_copy(id, entry).then_some(()))
            .count()
    }

    /// Brings the recovery file of one document up to date; true when it was written.
    fn keep_copy(&self, id: &DocId, entry: &mut DocEntry) -> bool {
        if !entry.session.is_dirty() {
            if entry.recovery.take().is_some() {
                self.remove_recovery_file(id);
            }
            return false;
        }
        let state = entry.state();
        if entry.recovery.as_ref() == Some(&state) {
            return false;
        }
        let file = RecoveryFile {
            format: FORMAT.into(),
            graft: Some(env!("CARGO_PKG_VERSION").into()),
            doc: id.clone(),
            title: entry.title(),
            path: entry.session.path().cloned(),
            saved_at: rfc3339_now(),
            graph: (*entry.session.snapshot()).clone(),
        };
        let path = self.recovery_path(id);
        let written = serde_json::to_vec(&file)
            .map_err(io::Error::other)
            .and_then(|b| write_atomic(&path, &b));
        match written {
            Ok(()) => {
                entry.recovery = Some(state);
                tracing::debug!("recovery: wrote {}", path.display());
                true
            }
            // The copy written before stays; the next pass tries again.
            Err(e) => {
                tracing::warn!("recovery: {}: {e}", path.display());
                false
            }
        }
    }

    /// The document as it is now needs no recovery file: it was saved, or the user gave its changes up. A later
    /// edit is written again.
    pub fn forget_recovery(&self, doc: &DocId) {
        let mut table = lock(&self.docs);
        if let Some(entry) = table.docs.get_mut(doc) {
            entry.recovery = Some(entry.state());
            self.remove_recovery_file(doc);
        }
    }

    /// The window lets go of a document. Unsaved changes nobody gave up ([`Self::forget_recovery`]) stay in its
    /// recovery file: a window also ends when the desktop session does.
    pub fn release_document(&self, doc: &DocId) -> Result<()> {
        {
            let mut table = lock(&self.docs);
            let unknown = || CoreError::UnknownDocument { doc: doc.clone() };
            let entry = table.docs.get_mut(doc).ok_or_else(unknown)?;
            self.keep_copy(doc, entry);
            table.remove(doc);
        }
        self.hub
            .publish(EngineEvent::DocClosed { doc: doc.clone() });
        Ok(())
    }

    /// Recovery files of earlier sessions, the newest first (files of documents open now are left out). One that
    /// cannot be read is left out too and named in the log.
    pub fn list_recovery(&self) -> Vec<RecoveryInfo> {
        let mut out: Vec<(SystemTime, RecoveryInfo)> = Vec::new();
        for (id, path) in self.recovery_files() {
            let file = match read_file(&path) {
                Ok(file) => file,
                Err(e) => {
                    tracing::warn!("recovery: not opened: {e}");
                    continue;
                }
            };
            if on_disk(&file, &path) == OnDisk::Saved {
                continue;
            }
            let info = RecoveryInfo {
                id,
                title: file.title,
                path: file.path,
                saved_at: file.saved_at,
                bytes: fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
            };
            out.push((modified(&path), info));
        }
        out.sort_by_key(|(at, _)| std::cmp::Reverse(*at));
        out.into_iter().map(|(_, info)| info).collect()
    }

    /// The recovery files that belong to no open document, with their ids.
    fn recovery_files(&self) -> Vec<(String, PathBuf)> {
        let open = self.document_ids();
        let read = fs::read_dir(self.recovery_dir()).into_iter().flatten();
        read.flatten()
            .filter_map(|e| {
                let id = e.file_name().to_str()?.strip_suffix(SUFFIX)?.to_owned();
                (!open.iter().any(|d| d.0 == id)).then(|| (id, e.path()))
            })
            .collect()
    }

    /// Opens a recovery file as the document it was: the same id (the file stays its recovery file), unsaved, with
    /// its path. When the file at that path was saved after the copy was written, or is open already, both are
    /// kept: the document opens as "<title> (recovered)" without a path.
    pub fn restore_recovery(&self, id: &str) -> Result<DocId> {
        let (doc, path) = (DocId(id.to_owned()), self.recovery_file_of(id)?);
        if lock(&self.docs).docs.contains_key(&doc) {
            return Ok(doc);
        }
        let mut file = read_file(&path)?;
        let newer = on_disk(&file, &path) == OnDisk::Newer;
        let taken = |p: &PathBuf| newer || self.find_open(p).is_some();
        let beside = file.path.take_if(|p| taken(p));
        // A file of an alpha and a copy with another name are written again now: the next start reads them.
        let current = file.graft.is_some() && beside.is_none();
        if let Some(beside) = beside {
            file.graph = file.graph.with_new_id();
            file.graph.meta.title = format!("{} (recovered)", file.title);
            if let Some(dir) = beside.parent() {
                let (specs, models) = (self.specs(), self.model_types());
                graft_graph::name_inputs_in_full(&mut file.graph, dir, &*specs, &*models);
            }
        }
        let (mut session, _) = self.new_session(file.graph);
        if let Some(path) = file.path {
            session.file_moved(path);
        }
        session.mark_unsaved();
        let mut entry = DocEntry::new(session);
        entry.recovery = current.then(|| entry.state());
        self.keep_copy(&doc, &mut entry);
        self.insert_entry(doc.clone(), entry);
        Ok(doc)
    }

    /// The app calls this once at a start, when it holds the engine lock. The alphas left files behind that say
    /// nothing about why: the ones of a session that crashed (`crashed`: when it started) are its unsaved work,
    /// the others are set aside. A copy of what its file holds by now goes, and so does what nobody opened for 30 days.
    pub fn tidy_recovery(&self, crashed: Option<SystemTime>) {
        let mut unread = Vec::new();
        for (id, path) in self.recovery_files() {
            match read_file(&path) {
                Ok(file) if on_disk(&file, &path) == OnDisk::Saved => {
                    let _ = fs::remove_file(&path);
                }
                Ok(file) if file.graft.is_none() => {
                    if crashed.is_none_or(|start| modified(&path) < start) {
                        let _ = fs::rename(&path, self.recovery_dir().join(id + OLD_SUFFIX));
                    }
                }
                Ok(_) => {}
                Err(_) => unread.push(path),
            }
        }
        // Everything else in the folder: files set aside, ones that cannot be read, remains of a handover.
        let read = fs::read_dir(self.recovery_dir()).into_iter().flatten();
        let others = read.flatten().map(|e| e.path()).filter(|p| {
            !p.to_string_lossy().ends_with(SUFFIX) && p.is_file() || unread.contains(p)
        });
        for path in others {
            if modified(&path).elapsed().is_ok_and(|age| age > KEEP) {
                tracing::info!("recovery: {} is over 30 days old: removed", path.display());
                let _ = fs::remove_file(path);
            }
        }
    }

    fn recovery_file_of(&self, id: &str) -> Result<PathBuf> {
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
            return Err(other(format!("{id:?} is not a recovery id")));
        }
        let path = self.recovery_path(&DocId(id.to_owned()));
        path.is_file()
            .then_some(path)
            .ok_or_else(|| CoreError::Other {
                message: format!("no recovery file {id}"),
            })
    }
}

/// What the workflow file of a recovery file holds.
#[derive(PartialEq)]
enum OnDisk {
    /// Nothing, or an older state: the recovery file goes on from it.
    Older,
    /// The same work, saved after the copy was written.
    Saved,
    /// Something else, saved after the copy was written.
    Newer,
}

fn on_disk(file: &RecoveryFile, copy: &Path) -> OnDisk {
    let Some(path) = file.path.as_deref().filter(|p| p.is_file()) else {
        return OnDisk::Older;
    };
    if modified(path) <= modified(copy) {
        return OnDisk::Older;
    }
    let Ok(mut saved) = super::docs::read_graph(path) else {
        return OnDisk::Newer;
    };
    // Saving names an untitled workflow and records what it needs.
    saved.requires = file.graph.requires.clone();
    saved.meta.title = file.graph.meta.title.clone();
    match saved == file.graph {
        true => OnDisk::Saved,
        false => OnDisk::Newer,
    }
}

fn modified(path: &Path) -> SystemTime {
    let time = fs::metadata(path).and_then(|m| m.modified());
    time.unwrap_or(SystemTime::UNIX_EPOCH)
}

fn read_file(path: &Path) -> Result<RecoveryFile> {
    let text = fs::read_to_string(path).map_err(|e| io_err(path.display(), e))?;
    let file: RecoveryFile =
        serde_json::from_str(&text).map_err(|e| other(format!("{}: {e}", path.display())))?;
    if file.format != FORMAT || file.graph.version > graft_graph::FORMAT_VERSION {
        return Err(other(format!(
            "{}: not a recovery file this version reads",
            path.display()
        )));
    }
    Ok(file)
}

#[cfg(test)]
#[path = "recovery_tests.rs"]
mod tests;
