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

/// Where a manifest rebuilt for the plugin folder `dir` is kept when Graft must not write into the folder
/// (the built-in packs in a checkout or an install, configured plugin folders): `<cache>/<folder name>-<key>/`,
/// the key being a hash of the folder's path, so two folders of the same name never share a copy.
pub fn cached_manifest_path(cache: &Path, dir: &Path) -> PathBuf {
    use sha2::{Digest, Sha256};
    let key = format!("{:x}", Sha256::digest(dir.to_string_lossy().as_bytes()));
    let name = dir
        .file_name()
        .map_or_else(|| "plugin".into(), |n| n.to_string_lossy());
    cache
        .join(format!("{name}-{}", &key[..16]))
        .join(MANIFEST_FILE)
}

/// A plugin folder's manifest as the loader uses it.
pub struct PluginManifestFile {
    pub manifest: PluginManifest,
    /// Its `manifest_hash` matches its nodes.
    pub fresh: bool,
    /// It describes the code on disk: fresh, its `code_hash` matches the Python sources and
    /// `pyproject.toml` was not saved after it.
    pub current: bool,
    /// The rebuilt copy in the manifest cache, used because the folder's own manifest is out of date.
    pub cached: Option<PathBuf>,
}

/// Reads the manifest of the plugin folder `dir`: its own `graft-plugin.json`, or, when that one is out
/// of date and `cache` holds a current rebuilt copy (see [`cached_manifest_path`]), the copy.
pub fn read_plugin_manifest(
    dir: &Path,
    cache: Option<&Path>,
) -> Result<PluginManifestFile, RegistryError> {
    let own = read_manifest_file(dir, &dir.join(MANIFEST_FILE))?;
    if own.current {
        return Ok(own);
    }
    let Some(file) = cache.map(|c| cached_manifest_path(c, dir)) else {
        return Ok(own);
    };
    match read_manifest_file(dir, &file) {
        Ok(copy) if copy.current => Ok(PluginManifestFile {
            cached: Some(file),
            ..copy
        }),
        _ => Ok(own),
    }
}

fn read_manifest_file(dir: &Path, file: &Path) -> Result<PluginManifestFile, RegistryError> {
    let (manifest, fresh) = read_checked(file)?;
    let current = fresh
        && super::python_code_hash(dir).is_none_or(|h| h == manifest.code_hash)
        && !super::code_hash::pyproject_newer_than(dir, file);
    Ok(PluginManifestFile {
        manifest,
        fresh,
        current,
        cached: None,
    })
}

/// Loads `<root>/graft-plugin.json`.
pub fn read_manifest(root: &Path) -> Result<PluginManifest, RegistryError> {
    Ok(read_manifest_checked(root)?.0)
}

/// The manifest and whether its `manifest_hash` matches the sha256 of the canonical JSON of its
/// `nodes` (ordered by id, sorted keys, no whitespace), i.e. whether it is still the one the SDK built.
pub fn read_manifest_checked(root: &Path) -> Result<(PluginManifest, bool), RegistryError> {
    read_checked(&root.join(MANIFEST_FILE))
}

fn read_checked(file: &Path) -> Result<(PluginManifest, bool), RegistryError> {
    let text = fs::read_to_string(file)?;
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

/// Every plugin manifest committed in this repository describes its code as checked out (its nodes hash
/// and its `code_hash`): the built-in packs, the worker's diagnostic plugin and the example plugins. A stale
/// one makes every start warn and rebuild it. A checkout that converts line endings (Windows'
/// `core.autocrlf`, which `.gitattributes` turns off) makes all of them stale, so this runs on Windows too.
#[cfg(test)]
#[test]
fn committed_manifests_match_their_code() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (mut checked, mut stale) = (0, Vec::new());
    for parent in [
        "python/plugins",
        "python/graft-worker/plugins",
        "examples/plugins",
    ] {
        for entry in fs::read_dir(repo.join(parent)).expect(parent).flatten() {
            let dir = entry.path();
            if !dir.join(MANIFEST_FILE).is_file() {
                continue;
            }
            checked += 1;
            let (manifest, fresh) = read_manifest_checked(&dir).expect("manifest");
            let code = super::python_code_hash(&dir);
            if !fresh || code.is_some_and(|h| h != manifest.code_hash) {
                stale.push(dir.display().to_string());
            }
        }
    }
    assert!(checked >= 8, "found only {checked} committed manifests");
    assert!(
        stale.is_empty(),
        "out of date (rebuild each with `python -m graft build-manifest <folder>` and commit it): {stale:?}"
    );
}
