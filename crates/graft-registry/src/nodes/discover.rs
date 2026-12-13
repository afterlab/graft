//! Finding and reading plugin folders.

use crate::RegistryError;
use graft_types::PluginManifest;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const MANIFEST_FILE: &str = "graft-plugin.json";

/// Plugin folders under `root`: the root itself when it holds a manifest, otherwise each immediate
/// (non-hidden) subfolder that does. Sorted by path so discovery order is stable.
pub fn plugin_dirs(root: &Path) -> Vec<PathBuf> {
    if root.join(MANIFEST_FILE).is_file() {
        return vec![root.to_path_buf()];
    }
    let Ok(read) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = read
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| e.path())
        .filter(|p| p.join(MANIFEST_FILE).is_file())
        .collect();
    dirs.sort();
    dirs
}

/// Loads `<root>/graft-plugin.json`.
pub fn read_manifest(root: &Path) -> Result<PluginManifest, RegistryError> {
    Ok(read_manifest_checked(root)?.0)
}

/// The manifest and whether its `manifest_hash` matches the sha256 of the canonical JSON of its
/// `nodes` (ordered by id, sorted keys, no whitespace), i.e. whether it is still the one the SDK built.
pub fn read_manifest_checked(root: &Path) -> Result<(PluginManifest, bool), RegistryError> {
    let text = fs::read_to_string(root.join(MANIFEST_FILE))?;
    let manifest: PluginManifest = serde_json::from_str(&text)?;
    let raw: serde_json::Value = serde_json::from_str(&text)?;
    let fresh = raw
        .get("nodes")
        .is_some_and(|n| nodes_hash(n) == manifest.manifest_hash);
    Ok((manifest, fresh))
}

fn nodes_hash(nodes: &serde_json::Value) -> String {
    use sha2::{Digest, Sha256};
    // The SDK hashes the JSON with sorted keys and no whitespace, the nodes ordered by id (so the order
    // in which a plugin's modules declared them does not matter). serde_json keeps insertion order
    // when any crate in the build enables `preserve_order` (the GUI toolkit does), so sort here.
    let mut canon = sorted(nodes);
    if let serde_json::Value::Array(items) = &mut canon {
        items.sort_by(|a, b| node_id(a).cmp(node_id(b)));
    }
    format!("{:x}", Sha256::digest(canon.to_string().as_bytes()))
}

fn node_id(node: &serde_json::Value) -> &str {
    node.get("id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
}

fn sorted(value: &serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|k| (k.clone(), sorted(&map[k])))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}
