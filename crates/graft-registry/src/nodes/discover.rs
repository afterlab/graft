//! Finding and reading plugin folders.

use super::manifest::{NEWER, Note, Parsed, parse};
use crate::RegistryError;
use graft_types::{MANIFEST_VERSION, PluginManifest};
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
    /// What this build could not read of it.
    pub notes: Vec<Note>,
}

/// Reads the manifest of the plugin folder `dir`: its own `graft-plugin.json`, or, when that one is out
/// of date and `cache` holds a current rebuilt copy (see [`cached_manifest_path`]), the copy.
pub fn read_plugin_manifest(
    dir: &Path,
    cache: Option<&Path>,
) -> Result<PluginManifestFile, RegistryError> {
    let own_file = dir.join(MANIFEST_FILE);
    let mut own = read_manifest_file(dir, &own_file)?;
    if own.current {
        return Ok(own);
    }
    if let Some(file) = cache.map(|c| cached_manifest_path(c, dir))
        && let Ok(copy) = read_manifest_file(dir, &file)
        && copy.current
    {
        return Ok(PluginManifestFile {
            cached: Some(file),
            ..copy
        });
    }
    take_environment(dir, &mut own.manifest);
    Ok(own)
}

/// Where a plugin whose manifest is out of date runs, from its `pyproject.toml`: the group, the Python and the plugins
/// it requires. Rebuilding the manifest needs that environment, so it cannot wait for the rebuilt manifest. The range
/// of a requirement the manifest has already stays the manifest's.
fn take_environment(dir: &Path, manifest: &mut PluginManifest) {
    let Some(env) = manifest.environment.as_mut() else {
        return;
    };
    let text = fs::read_to_string(dir.join("pyproject.toml")).unwrap_or_default();
    let Ok(project) = text.parse::<toml::Table>() else {
        return; // the rebuild says what is wrong with it
    };
    let Some(tool) = project.get("tool").and_then(|t| t.get("graft")) else {
        return;
    };
    let given = |key: &str| tool.get("environment").and_then(|e| e.get(key));
    if let Some(group) = given("group").and_then(toml::Value::as_str) {
        env.group = group.to_owned();
    }
    if let Some(python) = given("python").and_then(toml::Value::as_str) {
        env.python = Some(python.to_owned());
    }
    if let Some(on_demand) = given("on_demand") {
        env.on_demand = on_demand.clone().try_into().ok();
    }
    if let Some(indexes) = given("torch_indexes").and_then(toml::Value::as_array) {
        let indexes = indexes.iter().filter_map(|i| Some(i.as_str()?.to_owned()));
        env.torch = Some(graft_types::TorchSpec {
            indexes: indexes.collect(),
        });
    }
    let required = tool.get("requires").and_then(toml::Value::as_table);
    let mut before = std::mem::take(&mut manifest.requires);
    manifest.requires = (required.into_iter().flatten())
        .filter_map(|(name, range)| {
            let range = before.remove(name).or(range.as_str().map(str::to_owned))?;
            Some((name.clone(), range))
        })
        .collect();
}

fn read_manifest_file(dir: &Path, file: &Path) -> Result<PluginManifestFile, RegistryError> {
    let Parsed {
        manifest,
        fresh,
        notes,
    } = parse(&fs::read_to_string(file)?)?;
    // Building one from a newer SDK's code here would not make it older.
    let newer = manifest.manifest_version > MANIFEST_VERSION;
    let current = newer
        || fresh
            && super::python_code_hash(dir).is_none_or(|h| h == manifest.code_hash)
            && !super::code_hash::pyproject_newer_than(dir, file);
    Ok(PluginManifestFile {
        manifest,
        fresh,
        current,
        cached: None,
        notes,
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
    let Parsed {
        manifest, fresh, ..
    } = parse(&fs::read_to_string(file)?)?;
    if manifest.manifest_version > MANIFEST_VERSION {
        let version = manifest.manifest_version;
        return Err(RegistryError::Invalid(format!(
            "{NEWER} (manifest version {version}; this one reads {MANIFEST_VERSION})"
        )));
    }
    Ok((manifest, fresh))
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
