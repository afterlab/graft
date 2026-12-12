//! Finding and reading plugin folders.

use crate::RegistryError;
use leaxer_types::PluginManifest;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const MANIFEST_FILE: &str = "leaxer-plugin.json";

/// Plugin folders under `root`: the root itself when it holds a manifest, otherwise each immediate
/// (non-hidden) subfolder that does. Sorted by path so discovery order is stable.
pub fn plugin_dirs(root: &Path) -> Vec<PathBuf> {
    if root.join(MANIFEST_FILE).is_file() {
        return vec![root.to_path_buf()];
    }
    let Ok(read) = fs::read_dir(root) else { return Vec::new() };
    let mut dirs: Vec<PathBuf> = read
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| e.path())
        .filter(|p| p.join(MANIFEST_FILE).is_file())
        .collect();
    dirs.sort();
    dirs
}

/// Loads `<root>/leaxer-plugin.json`.
pub fn read_manifest(root: &Path) -> Result<PluginManifest, RegistryError> {
    Ok(read_manifest_checked(root)?.0)
}

/// The manifest and whether its `manifest_hash` matches the sha256 of the canonical JSON of its
/// `nodes` (sorted keys, no whitespace), i.e. whether it is still the one the SDK built.
pub fn read_manifest_checked(root: &Path) -> Result<(PluginManifest, bool), RegistryError> {
    let text = fs::read_to_string(root.join(MANIFEST_FILE))?;
    let manifest: PluginManifest = serde_json::from_str(&text)?;
    let raw: serde_json::Value = serde_json::from_str(&text)?;
    let fresh = raw.get("nodes").is_some_and(|n| nodes_hash(n) == manifest.manifest_hash);
    Ok((manifest, fresh))
}

fn nodes_hash(nodes: &serde_json::Value) -> String {
    use sha2::{Digest, Sha256};
    // serde_json maps are ordered by key, and `to_string` writes no whitespace.
    format!("{:x}", Sha256::digest(nodes.to_string().as_bytes()))
}
