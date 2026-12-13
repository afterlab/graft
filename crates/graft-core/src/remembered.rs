//! Remembered approvals (`<data>/approvals.json`), keyed by (kind, hash of the subject).
//!
//! Every engine reads the file on each check, so a headless CLI or MCP process sees what the app
//! wrote a moment ago. Only the app UI path writes it (`LocalEngine::resolve_approval` with
//! "remember"); the subject itself is not stored, only its blake3 hash and the summary shown when it
//! was approved.

use crate::util::{lock, rfc3339_now, write_atomic};
use crate::{ApprovalKind, ApprovalKindTag, RememberedApproval};
use serde::{Deserialize, Serialize};
use std::{io, path::PathBuf, sync::Mutex};

#[derive(Debug)]
pub(crate) struct RememberedStore {
    path: PathBuf,
    /// Serialises this process's read-modify-write cycles.
    write: Mutex<()>,
}

#[derive(Default, Serialize, Deserialize)]
struct FileBody<T> {
    #[serde(default)]
    version: u32,
    #[serde(default)]
    approvals: Vec<T>,
}

/// blake3 (hex) of the approval's subject.
pub fn subject_hash(kind: &ApprovalKind) -> String {
    blake3::hash(kind.subject().as_bytes()).to_hex().to_string()
}

impl RememberedStore {
    pub fn new(data_dir: &std::path::Path) -> Self {
        Self {
            path: data_dir.join("approvals.json"),
            write: Mutex::new(()),
        }
    }

    /// Every remembered approval. A missing file is an empty list; an unreadable one is logged and
    /// treated as empty (nothing is approved by accident). Entries of a kind this build no longer has
    /// (the retired `load_unsafe_model` and `remove_plugin_versions`) are skipped and dropped at the next write.
    pub fn list(&self) -> Vec<RememberedApproval> {
        match std::fs::read_to_string(&self.path) {
            Ok(text) => serde_json::from_str::<FileBody<serde_json::Value>>(&text)
                .map(|b| {
                    b.approvals
                        .into_iter()
                        .filter_map(|v| serde_json::from_value(v).ok())
                        .collect()
                })
                .unwrap_or_else(|e| {
                    tracing::warn!("{}: {e}; no approval is remembered", self.path.display());
                    Vec::new()
                }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => {
                tracing::warn!("{}: {e}; no approval is remembered", self.path.display());
                Vec::new()
            }
        }
    }

    pub(crate) fn is_remembered(&self, kind: &ApprovalKind) -> bool {
        let (tag, hash) = (kind.tag(), subject_hash(kind));
        self.list()
            .iter()
            .any(|r| r.kind == tag && r.subject_hash == hash)
    }

    /// Adds (or refreshes) the entry for this approval.
    pub fn remember(&self, kind: &ApprovalKind, summary: &str) -> io::Result<()> {
        let _guard = lock(&self.write);
        let (tag, hash) = (kind.tag(), subject_hash(kind));
        let mut all = self.list();
        all.retain(|r| !(r.kind == tag && r.subject_hash == hash));
        all.push(RememberedApproval {
            kind: tag,
            subject_hash: hash,
            summary: summary.to_owned(),
            decided_at: rfc3339_now(),
        });
        self.save(all)
    }

    /// Removes one entry (the settings list's "forget"); true when it existed.
    pub fn forget(&self, kind: ApprovalKindTag, subject_hash: &str) -> io::Result<bool> {
        let _guard = lock(&self.write);
        let mut all = self.list();
        let before = all.len();
        all.retain(|r| !(r.kind == kind && r.subject_hash == subject_hash));
        let removed = all.len() != before;
        if removed {
            self.save(all)?;
        }
        Ok(removed)
    }

    fn save(&self, approvals: Vec<RememberedApproval>) -> io::Result<()> {
        let body = serde_json::to_vec_pretty(&FileBody {
            version: 1,
            approvals,
        })
        .map_err(io::Error::other)?;
        write_atomic(&self.path, &body)
    }
}
