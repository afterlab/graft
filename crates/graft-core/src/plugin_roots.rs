//! Where plugins come from when nothing is configured: the built-in packs (`plugins` in the Python
//! root that [`graft_workers::find_python_root`] finds, the same lookup as the worker's), and the
//! user's own plugin folder in the data directory. `GRAFT_PLUGIN_DIRS` (or `plugin_dirs` in a config
//! file) replaces the built-in search.

use crate::Config;
use graft_registry::plugin_dirs;
use std::path::{Path, PathBuf};

/// Where plugins installed by the user live (`graft plugin add`, the app's Plugins window).
pub(crate) fn user_plugin_root(data_dir: &Path) -> PathBuf {
    data_dir.join("plugins")
}

/// True when `dir` holds at least one plugin folder.
fn is_pack_root(dir: &Path) -> bool {
    dir.is_dir() && !plugin_dirs(dir).is_empty()
}

/// The folder of the built-in plugin packs: `plugins` in the Python root (see
/// [`graft_workers::python_root_candidates`] for the search order), or nothing.
pub(crate) fn builtin_pack_roots() -> Vec<PathBuf> {
    graft_workers::find_python_root()
        .map(|root| root.join("plugins"))
        .filter(|p| is_pack_root(p))
        .into_iter()
        .collect()
}

impl Config {
    /// The error a start without the built-in packs reports, naming the folders searched; `None` when
    /// the packs were found or plugin folders are configured.
    pub fn missing_packs(&self) -> Option<String> {
        if !self.plugin_dirs.is_empty() || !builtin_pack_roots().is_empty() {
            return None;
        }
        let searched: Vec<String> = graft_workers::python_root_candidates()
            .iter()
            .map(|c| c.join("plugins").display().to_string())
            .collect();
        Some(format!(
            "no built-in plugin packs found (searched {}); set GRAFT_PYTHON_ROOT to the python folder of a Graft checkout, or GRAFT_PLUGIN_DIRS to plugin folders",
            searched.join(", ")
        ))
    }

    /// Every folder searched for plugins, in order: the configured `plugin_dirs` (else the built-in
    /// packs), then the user's plugin folder when it exists.
    pub fn plugin_roots(&self) -> Vec<PathBuf> {
        let mut roots = if self.plugin_dirs.is_empty() {
            builtin_pack_roots()
        } else {
            self.plugin_dirs.clone()
        };
        let user = self.user_plugin_dir();
        if user.is_dir() && !roots.contains(&user) {
            roots.push(user);
        }
        // Git installs: the store folder of each `plugins.lock` entry (the store itself is never scanned).
        for root in crate::gitsrc::lock::active_roots(&self.data_dir) {
            if !roots.contains(&root) {
                roots.push(root);
            }
        }
        roots
    }

    /// Where manifests rebuilt for plugin folders Graft must not write into are kept (`<data>/manifests`):
    /// the built-in packs (in a checkout or an install) and configured plugin folders.
    pub(crate) fn manifest_cache_dir(&self) -> PathBuf {
        self.data_dir.join("manifests")
    }

    /// True when Graft may rebuild the manifest inside the plugin folder `root`: only the folders the
    /// user installed (`<data>/plugins`: copies, and links to the developer's own folder) and the one
    /// `graft plugin new` just wrote (`manifest_in_place`), and only when they are writable.
    pub(crate) fn manifest_writable_in_place(&self, root: &Path) -> bool {
        let ours = root.starts_with(self.user_plugin_dir())
            || self.manifest_in_place.iter().any(|d| root.starts_with(d));
        if !ours {
            return false;
        }
        let probe = root.join(".graft-write-probe");
        let ok = std::fs::write(&probe, b"").is_ok();
        let _ = std::fs::remove_file(&probe);
        ok
    }

    /// The folder `graft plugin add` installs into (`<data>/plugins`).
    pub(crate) fn user_plugin_dir(&self) -> PathBuf {
        user_plugin_root(&self.data_dir)
    }
}
