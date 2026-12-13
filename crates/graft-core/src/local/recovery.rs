//! Recovery autosave: documents with unsaved changes are written to `<data>/recovery/` on a timer
//! (and at shutdown), removed when the document is saved or closed, and restored when a headless engine
//! hands its documents to the app.

use super::LocalEngine;
use crate::{
    CoreError, DocId, Result,
    util::{io_err, lock, other, rfc3339_now, write_atomic},
};
use graft_graph::GraphDoc;
use serde::{Deserialize, Serialize};
use std::{fs, path::PathBuf};

const FORMAT: &str = "graft.recovery";

#[derive(Serialize, Deserialize)]
struct RecoveryFile {
    format: String,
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
        self.recovery_dir().join(format!("{}.recovery.json", doc.0))
    }

    pub(crate) fn remove_recovery_file(&self, doc: &DocId) {
        let _ = fs::remove_file(self.recovery_path(doc));
    }

    /// Writes every document that has unsaved changes and changed since its last recovery write.
    /// Returns how many files were written.
    pub fn write_recovery(&self) -> usize {
        let mut table = lock(&self.docs);
        let mut written = 0;
        for (id, entry) in table.docs.iter_mut() {
            let revision = entry.session.revision();
            if !entry.unsaved() || entry.recovery_rev == Some(revision) {
                continue;
            }
            let file = RecoveryFile {
                format: FORMAT.into(),
                doc: id.clone(),
                title: entry.title(),
                path: entry
                    .session
                    .path()
                    .cloned()
                    .or_else(|| entry.suggested_path.clone()),
                saved_at: rfc3339_now(),
                graph: (*entry.session.snapshot()).clone(),
            };
            let path = self.recovery_path(id);
            match serde_json::to_vec(&file)
                .map_err(std::io::Error::other)
                .and_then(|b| write_atomic(&path, &b))
            {
                Ok(()) => {
                    entry.recovery_rev = Some(revision);
                    written += 1;
                    tracing::debug!("recovery: wrote {}", path.display());
                }
                Err(e) => tracing::warn!("recovery: {}: {e}", path.display()),
            }
        }
        written
    }

    /// Recovery files of earlier sessions (files of documents open now are left out).
    pub fn list_recovery(&self) -> Vec<RecoveryInfo> {
        let open: Vec<String> = lock(&self.docs).docs.keys().map(|d| d.0.clone()).collect();
        let Ok(read) = fs::read_dir(self.recovery_dir()) else {
            return Vec::new();
        };
        let mut out: Vec<RecoveryInfo> = read
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let id = name.strip_suffix(".recovery.json")?.to_owned();
                if open.contains(&id) {
                    return None;
                }
                let file = read_file(&e.path()).ok()?;
                Some(RecoveryInfo {
                    id,
                    title: file.title,
                    path: file.path,
                    saved_at: file.saved_at,
                    bytes: e.metadata().map(|m| m.len()).unwrap_or(0),
                })
            })
            .collect();
        out.sort_by(|a, b| b.saved_at.cmp(&a.saved_at));
        out
    }

    /// Opens a recovery file as a new, unsaved document and removes the file (the autosave writes it
    /// again under the new id until the document is saved).
    pub fn restore_recovery(&self, id: &str) -> Result<DocId> {
        let path = self.recovery_file_of(id)?;
        let file = read_file(&path)?;
        let (session, _) = self.new_session(file.graph);
        let doc = self.insert_doc(session, file.path, true);
        let _ = fs::remove_file(path);
        Ok(doc)
    }

    fn recovery_file_of(&self, id: &str) -> Result<PathBuf> {
        if id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric()) {
            return Err(other(format!("{id:?} is not a recovery id")));
        }
        let path = self.recovery_dir().join(format!("{id}.recovery.json"));
        path.is_file()
            .then_some(path)
            .ok_or_else(|| CoreError::Other {
                message: format!("no recovery file {id}"),
            })
    }
}

fn read_file(path: &std::path::Path) -> Result<RecoveryFile> {
    let text = fs::read_to_string(path).map_err(|e| io_err(path.display(), e))?;
    let file: RecoveryFile =
        serde_json::from_str(&text).map_err(|e| other(format!("{}: {e}", path.display())))?;
    if file.format != FORMAT {
        return Err(other(format!("{}: not a recovery file", path.display())));
    }
    Ok(file)
}
