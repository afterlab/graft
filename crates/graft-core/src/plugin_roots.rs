//! Where plugins come from when nothing is configured: the built-in packs found next to the binary
//! or in the source checkout it was built from, and the user's own plugin folder in the data
//! directory. `GRAFT_PLUGIN_DIRS` (or `plugin_dirs` in a config file) replaces the built-in search.

use crate::Config;
use graft_registry::plugin_dirs;
use std::path::{Path, PathBuf};

/// Where plugins installed by the user live (`graft plugin add`, the app's Plugins window).
pub fn user_plugin_root(data_dir: &Path) -> PathBuf {
    data_dir.join("plugins")
}

/// True when `dir` holds at least one plugin folder.
fn is_pack_root(dir: &Path) -> bool {
    dir.is_dir() && !plugin_dirs(dir).is_empty()
}

/// The folder of the built-in plugin packs, searched in this order: next to the executable
/// (`plugins`, `../share/graft/plugins`), the checkout above the executable or the working
/// directory (`python/plugins`), and, in a development build, the checkout the binary was compiled in.
pub fn builtin_pack_roots() -> Vec<PathBuf> {
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.canonicalize().ok()).and_then(|p| p.parent().map(Path::to_path_buf));
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = &exe_dir {
        candidates.push(dir.join("plugins"));
        candidates.push(dir.join("../share/graft/plugins"));
    }
    let starts = exe_dir.into_iter().chain(std::env::current_dir().ok());
    for start in starts {
        candidates.extend(start.ancestors().map(|a| a.join("python").join("plugins")));
    }
    if cfg!(debug_assertions) {
        candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins"));
    }
    for c in candidates {
        if is_pack_root(&c) {
            return vec![c.canonicalize().unwrap_or(c)];
        }
    }
    Vec::new()
}

impl Config {
    /// Every folder searched for plugins, in order: the configured `plugin_dirs` (else the built-in
    /// packs), then the user's plugin folder when it exists.
    pub fn plugin_roots(&self) -> Vec<PathBuf> {
        let mut roots = if self.plugin_dirs.is_empty() { builtin_pack_roots() } else { self.plugin_dirs.clone() };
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

    /// The folder `graft plugin add` installs into (`<data>/plugins`).
    pub fn user_plugin_dir(&self) -> PathBuf {
        user_plugin_root(&self.data_dir)
    }
}
