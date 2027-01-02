//! The second place for unsaved work: when the recovery folder cannot be written as the window lets go of a document,
//! its copy goes into a hidden file beside the workflow. The next start looks beside the workflows that were open or
//! recent. A file is taken only as this PC wrote it (a keyed hash, with a key of the data folder): a folder can come
//! from somewhere else, and what is restored counts as the user's own work.

use super::super::{LocalEngine, docs::DocEntry};
use super::{RecoveryFile, SUFFIX, modified, read_file};
use crate::{
    CoreError, DocId, Result,
    util::{io_err, lock, other, write_atomic},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs, io,
    path::{Path, PathBuf},
    sync::mpsc,
    time::{Duration, Instant},
};

const FORMAT: &str = "graft.recovery.beside";
const ENDING: &str = ".graft-recovery";
/// How long a start looks beside the workflows.
const LOOK: Duration = Duration::from_secs(2);

#[derive(Serialize, Deserialize)]
struct Beside {
    format: String,
    mac: String,
    /// A recovery file, as its text.
    copy: String,
}

fn beside_path(workflow: &Path) -> Option<PathBuf> {
    let name = workflow.file_name()?.to_string_lossy();
    Some(workflow.with_file_name(format!(".{name}{ENDING}")))
}

impl LocalEngine {
    fn key_path(&self) -> PathBuf {
        self.config.data_dir.join("recovery.key")
    }

    /// Makes the key at a start, while the data folder can still be written.
    pub(crate) fn make_recovery_key(&self) {
        if self.recovery_key().is_some() {
            return;
        }
        // Each id carries 74 random bits.
        let mut key = uuid::Uuid::now_v7().into_bytes().to_vec();
        key.extend(uuid::Uuid::now_v7().into_bytes());
        if let Err(e) = write_atomic(&self.key_path(), &key) {
            tracing::warn!("recovery: no key: {e}");
        }
    }

    fn recovery_key(&self) -> Option<[u8; 32]> {
        fs::read(self.key_path()).ok()?.try_into().ok()
    }

    fn mac(&self, copy: &str) -> Option<String> {
        let key = self.recovery_key()?;
        Some(
            blake3::keyed_hash(&key, copy.as_bytes())
                .to_hex()
                .to_string(),
        )
    }

    /// Writes the unsaved state beside the workflow of the document.
    pub(super) fn keep_beside(&self, id: &DocId, entry: &mut DocEntry) -> io::Result<()> {
        let Some(copy) = self.copy_of(id, entry) else {
            return Ok(());
        };
        let none = |why: &str| io::Error::other(why.to_owned());
        let path = copy.path.as_deref().and_then(beside_path);
        let path = path.ok_or_else(|| none("it has no file to be kept beside"))?;
        let copy_text = String::from_utf8(copy.bytes()?).map_err(io::Error::other)?;
        let mac = self
            .mac(&copy_text)
            .ok_or_else(|| none("there is no key"))?;
        let file = Beside {
            format: FORMAT.into(),
            mac,
            copy: copy_text,
        };
        write_atomic(&path, &serde_json::to_vec(&file).map_err(io::Error::other)?)?;
        lock(&self.beside).insert(id.0.clone(), path);
        Ok(())
    }

    /// The recovery file in a file beside a workflow, when this PC wrote it.
    fn read_beside(&self, path: &Path) -> Result<RecoveryFile> {
        let bytes = fs::read(path).map_err(|e| io_err(path.display(), e))?;
        let file: Beside = serde_json::from_slice(&bytes)
            .map_err(|e| other(format!("{}: {e}", path.display())))?;
        if file.format != FORMAT || self.mac(&file.copy) != Some(file.mac) {
            return Err(CoreError::Other {
                message: format!("{} was not written by Graft on this PC", path.display()),
            });
        }
        serde_json::from_str(&file.copy).map_err(|e| other(format!("{}: {e}", path.display())))
    }

    /// The recovery file of `id` at `path`, in the recovery folder or beside its workflow.
    pub(super) fn read_copy(&self, id: &str, path: &Path) -> Result<RecoveryFile> {
        let beside = lock(&self.beside).get(id).is_some_and(|b| b == path);
        match beside {
            true => self.read_beside(path),
            false => read_file(path),
        }
    }

    /// Removes what lies beside a workflow for this document: it was saved, given up or is kept in the folder again.
    pub(super) fn remove_beside(&self, id: &str) {
        if let Some(path) = lock(&self.beside).remove(id) {
            let _ = fs::remove_file(path);
        }
    }

    /// Looks beside the workflows that were open or recent, and moves what is there into the recovery folder. What
    /// cannot be moved is read where it lies.
    pub(super) fn take_beside(&self) {
        let workflows: BTreeSet<PathBuf> = self.listed_workflows().into_iter().collect();
        // One can lie on a server that does not answer: the start does not wait for it.
        let (found, looked) = mpsc::channel();
        std::thread::spawn(move || {
            let paths = workflows.iter().filter_map(|w| beside_path(w));
            for path in paths.filter(|p| p.is_file()) {
                if found.send(path).is_err() {
                    return;
                }
            }
        });
        let until = Instant::now() + LOOK;
        while let Ok(path) = looked.recv_timeout(until.saturating_duration_since(Instant::now())) {
            let file = match self.read_beside(&path) {
                Ok(file) => file,
                Err(e) => {
                    tracing::warn!("recovery: not opened: {e}");
                    continue;
                }
            };
            let id = file.doc.0.clone();
            let own_place = file.path.as_deref().and_then(beside_path);
            if own_place.as_ref() != Some(&path) || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
                continue;
            }
            let kept = self.recovery_dir().join(format!("{id}{SUFFIX}"));
            if kept.is_file() && modified(&kept) > modified(&path) {
                let _ = fs::remove_file(&path);
                continue;
            }
            // The time stays: it says whether the workflow was saved after the copy.
            let moved = serde_json::to_vec(&file)
                .map_err(io::Error::other)
                .and_then(|bytes| write_atomic(&kept, &bytes))
                .and_then(|()| fs::OpenOptions::new().write(true).open(&kept))
                .and_then(|f| f.set_modified(modified(&path)));
            match moved {
                Ok(()) => drop(fs::remove_file(&path)),
                Err(e) => {
                    tracing::warn!("recovery: {}: {e}", kept.display());
                    lock(&self.beside).insert(id, path);
                }
            }
        }
    }
}
