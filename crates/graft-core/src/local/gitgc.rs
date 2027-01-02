//! Store cleanup: `graft plugin gc`, the Plugins window's "Remove unused versions" and the MCP tool.
//! A store entry is unused when `plugins.lock` does not name it and no open document records it.

use crate::{
    PluginGcEntry, PluginGcReport, Result,
    gitsrc::{GitSource, lock, store, versions},
    util::other,
};
use graft_graph::{Origin, PluginRequirement};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use super::LocalEngine;

fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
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
    let Ok(read) = std::fs::read_dir(root.join(rel)) else {
        return;
    };
    for entry in read.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !entry.file_type().is_ok_and(|t| t.is_dir()) || name.starts_with('.') {
            continue;
        }
        match name.rsplit_once('@') {
            Some((repo, commit)) if versions::is_full_commit(commit) => {
                let shown = rel
                    .join(repo)
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                // A repository on this computer is stored under `file/<path>`: shown as the URL it came from.
                let shown = shown
                    .strip_prefix("file/")
                    .map_or(shown.clone(), |rest| format!("file:///{rest}"));
                out.push((entry.path(), shown, commit.to_owned()));
            }
            _ => entries(root, &rel.join(&name), out),
        }
    }
}

/// Code that came out of bundles, named by what it said it was.
fn of_bundles(root: &Path, out: &mut Vec<(PathBuf, String, String)>) {
    for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let (shown, commit) = match store::origin(&path) {
            Some(o) => {
                let bundle = o.bundle.unwrap_or_default();
                (
                    format!("{} (from the bundle {bundle})", o.address),
                    o.commit,
                )
            }
            None => ("from a bundle".to_owned(), String::new()),
        };
        out.push((path, shown, commit));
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
            keep.extend(lock::tree_of(data, entry));
        }
        for doc in self.list_docs() {
            let Ok((_, graph)) = self.graph_of(&doc.doc) else {
                continue;
            };
            for req in graph.requires.plugins.values() {
                if let PluginRequirement::Pinned(pin) = req
                    && let Some(commit) = &pin.commit
                    && let Ok(src) = GitSource::parse_with_url(&pin.source, pin.url.as_deref())
                {
                    keep.insert(store::entry_dir(data, &src, commit));
                    keep.extend(pin.hash.as_deref().and_then(|h| store::bundle_dir(data, h)));
                }
            }
        }
        keep
    }

    /// Lists the unused store versions; with `apply` deletes them. Nothing asks: they are a cache that
    /// nothing uses (a workflow that records one fetches it again). The app and the command line show
    /// the list first.
    pub(crate) async fn plugin_gc_run(
        &self,
        apply: bool,
        origin: Origin,
    ) -> Result<PluginGcReport> {
        let keep = self.kept_entries().await;
        let root = store::store_root(&self.config.data_dir);
        let mut found = Vec::new();
        entries(&root, Path::new(""), &mut found);
        of_bundles(&store::bundle_root(&self.config.data_dir), &mut found);
        let total = found.len();
        let mut report = PluginGcReport::default();
        let mut paths = Vec::new();
        for (path, source, commit) in found {
            if keep.contains(&path) {
                continue;
            }
            let bytes = dir_bytes(&path);
            report.bytes += bytes;
            report.entries.push(PluginGcEntry {
                source,
                commit,
                bytes,
            });
            paths.push(path);
        }
        report.kept = total - report.entries.len();
        if !apply || report.entries.is_empty() {
            return Ok(report);
        }
        tracing::info!(
            "plugin gc ({origin:?}): removing {} unused plugin version(s)",
            report.entries.len()
        );
        let _ops = self.plugin_ops.lock().await;
        for path in paths {
            store::remove_entry(&path).map_err(|e| other(format!("{}: {e}", path.display())))?;
            if let Some(parent) = path.parent().filter(|p| p.starts_with(&root)) {
                prune_empty(&root, parent.to_path_buf());
            }
        }
        report.removed = true;
        Ok(report)
    }
}
