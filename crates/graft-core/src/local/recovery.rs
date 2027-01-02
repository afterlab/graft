//! Recovery: documents with unsaved changes are written to `<data>/recovery/` on a timer (and when the engine or
//! the window lets go of them) and removed when the document is saved, closed or discarded. What is there at a
//! start is work nobody gave up: the app opens it again, after a crash and when a headless engine hands over.

use super::{LocalEngine, docs::DocEntry};
use crate::{
    CoreError, DocId, EngineEvent, PutAway, Result,
    util::{io_err, lock, other, rfc3339_now, write_atomic},
};
use graft_graph::{GraphDoc, Revision};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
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

/// A document as its recovery file is to hold it.
struct Copy {
    id: DocId,
    title: String,
    path: Option<PathBuf>,
    graph: Arc<GraphDoc>,
    /// What the file held when the copy was taken, and what it holds then.
    before: Option<State>,
    state: State,
}

impl Copy {
    fn write(&self, to: &Path) -> io::Result<()> {
        write_atomic(to, &self.bytes()?)
    }

    /// The recovery file of this copy.
    fn bytes(&self) -> io::Result<Vec<u8>> {
        let file = RecoveryFile {
            format: FORMAT.into(),
            graft: Some(env!("CARGO_PKG_VERSION").into()),
            doc: self.id.clone(),
            title: self.title.clone(),
            path: self.path.clone(),
            saved_at: rfc3339_now(),
            graph: (*self.graph).clone(),
        };
        serde_json::to_vec(&file).map_err(io::Error::other)
    }
}

type State = (Revision, Option<PathBuf>);

impl LocalEngine {
    pub fn recovery_dir(&self) -> PathBuf {
        self.config.data_dir.join("recovery")
    }

    fn recovery_path(&self, doc: &DocId) -> PathBuf {
        self.recovery_dir().join(format!("{}{SUFFIX}", doc.0))
    }

    /// Why unsaved work is not being kept, when it is not: set when a pass cannot write a recovery copy, none again
    /// after one that wrote all.
    pub fn recovery_trouble(&self) -> tokio::sync::watch::Receiver<Option<String>> {
        self.unkept.subscribe()
    }

    pub(crate) fn remove_recovery_file(&self, doc: &DocId) {
        let _ = fs::remove_file(self.recovery_path(doc));
        self.remove_beside(&doc.0);
    }

    /// Writes every document that has unsaved changes and changed since its last recovery write, and removes
    /// the file of one that has none any more. Returns how many files were written. The documents are free while the
    /// files are written: the window does not wait for the disk.
    pub fn write_recovery(&self) -> usize {
        // One pass at a time: they would write the same files.
        static PASS: Mutex<()> = Mutex::new(());
        let _pass = lock(&PASS);
        let mut copies = Vec::new();
        for (id, entry) in &mut lock(&self.docs).docs {
            copies.extend(self.copy_of(id, entry));
        }
        let (mut written, mut failed) = (0, None);
        for copy in copies {
            match self.keep(&copy) {
                Ok(new) => written += usize::from(new),
                Err(e) => {
                    tracing::warn!("recovery: {}: {e}", copy.id.0);
                    failed.get_or_insert((copy.title, e));
                }
            }
        }
        self.say_unkept(failed);
        written
    }

    /// Says once that work is not being kept, and again only after it was kept in between.
    fn say_unkept(&self, failed: Option<(String, io::Error)>) {
        self.unkept.send_if_modified(|said| match failed {
            Some((title, e)) if said.is_none() => {
                *said = Some(format!(
                    "The unsaved changes of {title} are not being kept, as its recovery copy cannot be written: \
                     {e}. Save it, or make room on the disk."
                ));
                true
            }
            Some(_) => false,
            None => said.take().is_some(),
        });
    }

    /// What the recovery file of a document has to hold; none when it is up to date.
    fn copy_of(&self, id: &DocId, entry: &mut DocEntry) -> Option<Copy> {
        if !entry.session.is_dirty() {
            if entry.recovery.take().is_some() {
                self.remove_recovery_file(id);
            }
            return None;
        }
        let state = entry.state();
        if entry.recovery.as_ref() == Some(&state) {
            return None;
        }
        Some(Copy {
            id: id.clone(),
            title: entry.title(),
            path: entry.session.path().cloned(),
            graph: entry.session.snapshot(),
            before: entry.recovery.clone(),
            state,
        })
    }

    /// Brings the recovery file up to date while the document is held.
    fn keep_now(&self, id: &DocId, entry: &mut DocEntry) -> io::Result<()> {
        let Some(copy) = self.copy_of(id, entry) else {
            return Ok(());
        };
        let written = copy.write(&self.recovery_path(id));
        match &written {
            Ok(()) => {
                entry.recovery = Some(copy.state);
                self.remove_beside(&id.0);
            }
            Err(e) => tracing::warn!("recovery: {}: {e}", id.0),
        }
        written
    }

    /// Writes a copy beside the recovery file, which it becomes unless the document was saved, given up or closed
    /// meanwhile.
    fn keep(&self, copy: &Copy) -> io::Result<bool> {
        let path = self.recovery_path(&copy.id);
        let new = path.with_extension("new");
        let written = copy.write(&new).and_then(|()| {
            let mut table = lock(&self.docs);
            let entry = table.docs.get_mut(&copy.id);
            match entry.filter(|e| e.session.is_dirty() && e.recovery == copy.before) {
                Some(entry) => {
                    fs::rename(&new, &path)?;
                    entry.recovery = Some(copy.state.clone());
                    self.remove_beside(&copy.id.0);
                    Ok(true)
                }
                None => fs::remove_file(&new).map(|()| false),
            }
        });
        // After an error the copy written before stays; the next pass tries again.
        written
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
    /// recovery file: a window also ends when the desktop session does. When that file cannot be written they go into a
    /// hidden file beside the workflow ([`Self::list_recovery`] finds it), and when that cannot be done either the
    /// document stays open and this fails.
    pub fn release_document(&self, doc: &DocId) -> Result<()> {
        {
            let mut table = lock(&self.docs);
            let unknown = || CoreError::UnknownDocument { doc: doc.clone() };
            let entry = table.docs.get_mut(doc).ok_or_else(unknown)?;
            // The last chance: nothing may come between this copy and the end of the document.
            if let Err(e) = self.keep_now(doc, entry) {
                self.keep_beside(doc, entry).map_err(|beside| {
                    other(format!(
                        "{} has unsaved changes that could not be kept, so it stays open: {e}; {beside}",
                        entry.title()
                    ))
                })?;
            }
            table.remove(doc);
        }
        self.hub
            .publish(EngineEvent::DocClosed { doc: doc.clone() });
        Ok(())
    }

    /// [`crate::EngineApi::put_away`]: closes a document somebody else than its user lets go of. What is not saved stays in
    /// its recovery file, and when that cannot be written the document stays open.
    pub(super) fn close_and_keep(&self, doc: &DocId) -> Result<PutAway> {
        let kept = {
            let mut table = lock(&self.docs);
            let unknown = || CoreError::UnknownDocument { doc: doc.clone() };
            let entry = table.docs.get_mut(doc).ok_or_else(unknown)?;
            self.keep_now(doc, entry).map_err(|e| {
                other(format!(
                    "{} has unsaved changes that could not be kept, so it stays open: {e}",
                    entry.title()
                ))
            })?;
            let kept = entry.session.is_dirty() && self.recovery_path(doc).is_file();
            table.remove(doc);
            kept
        };
        lock(&self.drawn).retain(|(d, _), _| d != doc);
        self.hub
            .publish(EngineEvent::DocClosed { doc: doc.clone() });
        Ok(PutAway { kept })
    }

    /// Recovery files of earlier sessions, the newest first (files of documents open now are left out). One that
    /// cannot be read is left out too and named in the log.
    pub fn list_recovery(&self) -> Vec<RecoveryInfo> {
        self.take_beside();
        let mut out: Vec<(SystemTime, RecoveryInfo)> = Vec::new();
        for (id, path) in self.recovery_files() {
            let file = match self.read_copy(&id, &path) {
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
        let mut files: BTreeMap<String, PathBuf> = read
            .flatten()
            .filter_map(|e| {
                let id = e.file_name().to_str()?.strip_suffix(SUFFIX)?.to_owned();
                Some((id, e.path()))
            })
            .collect();
        // One that lies beside its workflow is newer than what the folder kept before it could not be written.
        files.extend(lock(&self.beside).clone());
        files.retain(|id, _| !open.iter().any(|d| d.0 == *id));
        files.into_iter().collect()
    }

    /// Opens a recovery file as the document it was: the same id (the file stays its recovery file), unsaved, with
    /// its path. When the file at that path was saved after the copy was written, or is open already, both are
    /// kept: the document opens as "<title> (recovered)" without a path.
    pub fn restore_recovery(&self, id: &str) -> Result<DocId> {
        let (doc, path) = (DocId(id.to_owned()), self.recovery_file_of(id)?);
        if lock(&self.docs).docs.contains_key(&doc) {
            return Ok(doc);
        }
        let mut file = self.read_copy(id, &path)?;
        let newer = on_disk(&file, &path) == OnDisk::Newer;
        let taken = |p: &PathBuf| newer || self.find_open(p).is_some();
        let beside = file.path.take_if(|p| taken(p));
        // A file of an alpha and a copy with another name are written again now: the next start reads them.
        let current = file.graft.is_some() && beside.is_none();
        if let Some(beside) = beside {
            let id = file.graph.id.clone();
            file.graph = file.graph.with_new_id();
            self.publish_trust()
                .copied(&id, &file.graph, beside.parent());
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
        let _ = self.keep_now(&doc, &mut entry);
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
        let beside = lock(&self.beside).get(id).cloned();
        let path = beside.unwrap_or_else(|| self.recovery_path(&DocId(id.to_owned())));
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

#[path = "recovery_beside.rs"]
mod beside;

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
