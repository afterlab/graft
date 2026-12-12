//! Store cleanup: `graft plugin gc`, the Plugins window's "Remove unused versions" and the MCP tool.
//! A store entry is unused when `plugins.lock` does not name it and no open document records it.

use crate::{
    gitsrc::{lock, store, versions, GitSource},
    util::other,
    ApprovalDecision, ApprovalKind, ApprovalRequest, CoreError, PluginGcEntry, PluginGcReport, Result,
};
use graft_graph::{Origin, PluginRequirement};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use super::LocalEngine;

fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    entries
        .flatten()
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_bytes(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map(|m| m.len()).unwrap_or(0),
            _ => 0,
        })
        .sum()
}

/// Every store entry (`<host>/<path>@<full commit>`): its folder, repository and commit.
fn entries(root: &Path, rel: &Path, out: &mut Vec<(PathBuf, String, String)>) {
    let Ok(read) = std::fs::read_dir(root.join(rel)) else { return };
    for entry in read.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !entry.file_type().is_ok_and(|t| t.is_dir()) || name.starts_with('.') {
            continue;
        }
        match name.rsplit_once('@') {
            Some((repo, commit)) if versions::is_full_commit(commit) => {
                let shown = rel.join(repo).components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/");
                // A repository on this computer is stored under `file/<path>`: shown as the URL it came from.
                let shown = shown.strip_prefix("file/").map_or(shown.clone(), |rest| format!("file:///{rest}"));
                out.push((entry.path(), shown, commit.to_owned()));
            }
            _ => entries(root, &rel.join(&name), out),
        }
    }
}

fn prune_empty(root: &Path, mut dir: PathBuf) {
    while dir != root && std::fs::read_dir(&dir).is_ok_and(|mut d| d.next().is_none()) {
        if std::fs::remove_dir(&dir).is_err() {
            break;
        }
        match dir.parent() {
            Some(p) => dir = p.to_path_buf(),
            None => break,
        }
    }
}

impl LocalEngine {
    /// The store entries that stay: the active ones and the ones an open document records.
    async fn kept_entries(&self) -> HashSet<PathBuf> {
        let data = &self.config.data_dir;
        let mut keep = HashSet::new();
        for entry in lock::read(data).plugins.values() {
            if let Ok(src) = entry.git_source() {
                keep.insert(store::entry_dir(data, &src, &entry.commit));
            }
        }
        for doc in self.list_docs() {
            let Ok((_, graph)) = self.graph_of(&doc.doc) else { continue };
            for req in graph.requires.plugins.values() {
                if let PluginRequirement::Pinned(pin) = req
                    && let Some(commit) = &pin.commit
                    && let Ok(src) = GitSource::parse_with_url(&pin.source, pin.url.as_deref())
                {
                    keep.insert(store::entry_dir(data, &src, commit));
                }
            }
        }
        keep
    }

    /// Lists the unused store versions; with `apply` deletes them. The app and the user's own command
    /// line ask the user first (and send `apply` only after the answer); any other origin goes
    /// through the approval queue.
    pub async fn plugin_gc_run(&self, apply: bool, origin: Origin) -> Result<PluginGcReport> {
        let keep = self.kept_entries().await;
        let root = store::store_root(&self.config.data_dir);
        let mut found = Vec::new();
        entries(&root, Path::new(""), &mut found);
        let total = found.len();
        let mut report = PluginGcReport::default();
        let mut paths = Vec::new();
        for (path, source, commit) in found {
            if keep.contains(&path) {
                continue;
            }
            let bytes = dir_bytes(&path);
            report.bytes += bytes;
            report.entries.push(PluginGcEntry { source, commit, bytes });
            paths.push(path);
        }
        report.kept = total - report.entries.len();
        if !apply || report.entries.is_empty() {
            return Ok(report);
        }
        if !matches!(origin, Origin::Ui | Origin::Cli) {
            let summary = format!("Remove {} unused plugin version(s), {} bytes", report.entries.len(), report.bytes);
            let req = ApprovalRequest {
                id: crate::util::short_id('a'),
                kind: ApprovalKind::RemovePluginVersions { count: report.entries.len() as u32, bytes: report.bytes },
                summary,
                details: serde_json::json!({"entries": report.entries}),
                origin,
            };
            match self.request_approval_with(req, None).await? {
                ApprovalDecision::Approved { .. } => {}
                ApprovalDecision::Denied { reason } => {
                    return Err(CoreError::Denied { reason: format!("{} (to do it yourself: graft plugin gc, or Window > Plugins in the app)", reason.unwrap_or_else(|| "not approved".into())) });
                }
            }
        }
        let _ops = self.plugin_ops.lock().await;
        for path in paths {
            store::remove_entry(&path).map_err(|e| other(format!("{}: {e}", path.display())))?;
            if let Some(parent) = path.parent() {
                prune_empty(&root, parent.to_path_buf());
            }
        }
        report.removed = true;
        Ok(report)
    }
}
