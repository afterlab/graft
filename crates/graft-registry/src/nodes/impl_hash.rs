//! The host-computed hashes behind `impl_hash` (`docs/contracts/core-api.md` §6): a plugin's own files, version
//! and environment lock, then (for Python plugins) the SDK and the plugins it requires, whose code it calls. The
//! host never trusts the manifest's own `code_hash`; it hashes the files it will actually run.

use crate::RegistryError;
use graft_types::{PluginManifest, PluginName};
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
};

const DOMAIN: &str = "graft.impl.1";
const RUNNING: &str = "graft.impl.2";

/// Directories that never carry plugin code (caches, virtual environments, VCS data).
const SKIP_DIRS: &[&str] = &["__pycache__", "node_modules", "target", ".venv", ".git"];

/// Hash of every file under `root` (relative path and content, sorted), skipping hidden entries,
/// byte-code and the lockfile (hashed separately as the environment lock). Symlinked directories
/// are not followed, so a plugin cannot pull files from outside its tree into the hash.
pub(crate) fn source_tree_hash(root: &Path) -> Result<String, RegistryError> {
    let mut files = Vec::new();
    collect(root, Path::new(""), &mut files)?;
    files.sort();
    let mut h = blake3::Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    for rel in files {
        let key = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        let mut f = fs::File::open(root.join(&rel))?;
        h.update(&(key.len() as u64).to_le_bytes());
        h.update(key.as_bytes());
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        h.update(&[0xff]);
    }
    Ok(h.finalize().to_hex().to_string())
}

fn collect(root: &Path, rel: &Path, out: &mut Vec<PathBuf>) -> Result<(), RegistryError> {
    for entry in fs::read_dir(root.join(rel))? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        let path = rel.join(&name);
        let ty = entry.file_type()?;
        if ty.is_dir() {
            if !SKIP_DIRS.contains(&name_str.as_ref()) {
                collect(root, &path, out)?;
            }
        } else if (ty.is_file() || ty.is_symlink())
            && !name_str.ends_with(".pyc")
            && name_str != "uv.lock"
        {
            out.push(path);
        }
    }
    Ok(())
}

/// Hash of the environment lockfile named by the manifest (`None` when it declares none).
/// The path must stay inside the plugin: absolute paths and `..` are refused.
pub fn lock_hash(root: &Path, manifest: &PluginManifest) -> Result<Option<String>, RegistryError> {
    let Some(lock) = manifest
        .environment
        .as_ref()
        .and_then(|e| e.lock.as_deref())
    else {
        return Ok(None);
    };
    let rel = Path::new(lock);
    if rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(RegistryError::Invalid(format!(
            "environment lock path {lock:?} leaves the plugin folder"
        )));
    }
    let bytes = fs::read(root.join(rel))?;
    Ok(Some(blake3::hash(&bytes).to_hex().to_string()))
}

/// `blake3(domain ‖ version ‖ source hash ‖ lock hash)`.
pub fn impl_hash(manifest: &PluginManifest, source: &str, lock: Option<&str>) -> String {
    let mut h = blake3::Hasher::new();
    h.update(DOMAIN.as_bytes());
    h.update(manifest.version.to_string().as_bytes());
    h.update(source.as_bytes());
    h.update(lock.unwrap_or("no-lock").as_bytes());
    h.finalize().to_hex().to_string()
}

/// What a Python plugin's results depend on: its own hash, the SDK's code and the own hash of every plugin it
/// requires, directly or through another.
pub(crate) fn running_hash<'a>(
    own: &str,
    sdk: Option<&str>,
    required: impl IntoIterator<Item = (&'a PluginName, &'a String)>,
) -> String {
    let mut h = blake3::Hasher::new();
    let mut add = |s: &str| {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    };
    add(RUNNING);
    add(own);
    add(sdk.unwrap_or("no-sdk"));
    for (name, hash) in required {
        add(name.as_str());
        add(hash);
    }
    h.finalize().to_hex().to_string()
}

/// Built-in Rust plugins have no source tree: the host binary is the implementation, so the hash
/// follows the plugin version and its declared node contract.
pub(crate) fn builtin_impl_hash(manifest: &PluginManifest) -> String {
    impl_hash(
        manifest,
        &format!("builtin:{}", manifest.manifest_hash),
        None,
    )
}
