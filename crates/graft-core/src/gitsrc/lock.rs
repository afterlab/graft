//! `<data>/plugins/plugins.lock`: the active set of git-installed plugins, one entry per plugin name
//! (source, requested version, resolved tag or branch, commit, content hash). The registry loads each
//! entry's store folder; nothing else in the store is active.

use super::{GitSource, store};
use crate::util::{other, write_atomic};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

pub(crate) const LOCK_FILE: &str = "plugins.lock";
const FORMAT: &str = "graft.plugins-lock";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LockEntry {
    /// The plugin's identity: git path (or `file://` URL) plus `//subdir`.
    pub source: String,
    /// The fetch URL when the identity does not imply it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// What the user asked for: `latest`, `v1.2`, a tag, a branch or a commit.
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    pub commit: String,
    /// Content hash of the store entry (the repository's files at `commit`).
    pub hash: String,
    /// Pinned plugins are left alone by "update" until pinned to another version.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pinned: bool,
    /// RFC 3339 time of the install.
    pub installed: String,
    /// The bundle whose copy of the code is used, since the repository could not be reached (since 0.1.7). The files are
    /// not in the store: they lie under their content hash in `from-bundles`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
}

impl LockEntry {
    pub(crate) fn git_source(&self) -> Result<GitSource, String> {
        GitSource::parse_with_url(&self.source, self.url.as_deref())
    }

    /// The version to show: the tag, else the branch, else the requested version.
    pub fn label(&self) -> String {
        self.tag
            .clone()
            .or_else(|| self.branch.clone())
            .unwrap_or_else(|| self.version.clone())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginsLock {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub plugins: BTreeMap<String, LockEntry>,
}

impl Default for PluginsLock {
    fn default() -> Self {
        Self {
            format: FORMAT.into(),
            version: 1,
            plugins: BTreeMap::new(),
        }
    }
}

pub fn lock_path(data_dir: &Path) -> PathBuf {
    crate::plugin_roots::user_plugin_root(data_dir).join(LOCK_FILE)
}

/// The lock (empty when there is none or it cannot be read; a broken file is logged).
pub fn read(data_dir: &Path) -> PluginsLock {
    let path = lock_path(data_dir);
    match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            tracing::warn!("{}: {e}; no git-installed plugin is active", path.display());
            PluginsLock::default()
        }),
        Err(_) => PluginsLock::default(),
    }
}

pub fn write(data_dir: &Path, lock: &PluginsLock) -> crate::Result<()> {
    let path = lock_path(data_dir);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| crate::util::io_err(dir.display(), e))?;
    }
    let mut text = serde_json::to_vec_pretty(lock).map_err(|e| other(e.to_string()))?;
    text.push(b'\n');
    write_atomic(&path, &text).map_err(|e| crate::util::io_err(path.display(), e))
}

/// The folder with the repository's files of an entry.
pub(crate) fn tree_of(data_dir: &Path, entry: &LockEntry) -> Option<PathBuf> {
    if entry.bundle.is_some() {
        return store::bundle_dir(data_dir, &entry.hash);
    }
    let src = entry.git_source().ok()?;
    let dir = store::entry_dir(data_dir, &src, &entry.commit);
    // Before 0.1.7 it lay under its name also when it was fetched from another address.
    let before = store::store_root(data_dir).join(src.named_rel(&entry.commit));
    Some(if !dir.is_dir() && before.is_dir() {
        before
    } else {
        dir
    })
}

/// The plugin folder of an entry (the folder of its repository plus the subdir).
pub fn plugin_root(data_dir: &Path, entry: &LockEntry) -> Option<PathBuf> {
    let src = entry.git_source().ok()?;
    Some(src.plugin_root(&tree_of(data_dir, entry)?))
}

/// The plugins that run the files of `hash` in the folder `tree`.
pub(crate) fn users(data_dir: &Path, tree: &Path, hash: &str) -> Vec<String> {
    let uses = |e: &LockEntry| e.hash == hash && tree_of(data_dir, e).is_some_and(|t| t == tree);
    let all = read(data_dir).plugins.into_iter();
    all.filter(|(_, e)| uses(e)).map(|(name, _)| name).collect()
}

/// Whether an active plugin has its files in the folder `tree`.
pub fn in_use(data_dir: &Path, tree: &Path) -> bool {
    let lock = read(data_dir);
    lock.plugins
        .values()
        .any(|e| tree_of(data_dir, e).is_some_and(|t| t == tree))
}

/// Every active entry's plugin folder that exists.
pub(crate) fn active_roots(data_dir: &Path) -> Vec<PathBuf> {
    let lock = read(data_dir);
    let mut roots = Vec::new();
    for (name, entry) in &lock.plugins {
        match plugin_root(data_dir, entry) {
            Some(root) if root.is_dir() => roots.push(root),
            Some(root) => tracing::warn!(
                "plugins.lock: {name} points at {}, which is not in the store (reinstall it)",
                root.display()
            ),
            None => tracing::warn!(
                "plugins.lock: {name} has a source that cannot be read: {}",
                entry.source
            ),
        }
    }
    roots
}

/// The lock entry whose plugin folder is `root`.
pub(crate) fn entry_for_root(data_dir: &Path, root: &Path) -> Option<(String, LockEntry)> {
    read(data_dir)
        .plugins
        .into_iter()
        .find(|(_, e)| plugin_root(data_dir, e).is_some_and(|r| r == root))
}
