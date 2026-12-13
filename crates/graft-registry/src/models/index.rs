//! The persisted model index: entries with their hashes, so a restart reuses both detection and
//! SHA-256 for every file whose (path, size, mtime) is unchanged. Written atomically and readable
//! by the owner only (it holds host paths).

use super::ModelEntry;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

const FORMAT: &str = "graft.model-index";
const VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
struct IndexFile {
    format: String,
    version: u32,
    /// The detection rules the entries were produced under.
    detect_version: u32,
    /// Fingerprint of the plugin detection rules the entries were produced under.
    #[serde(default)]
    plugin_rules: String,
    entries: Vec<ModelEntry>,
}

/// What was read back from disk.
pub struct Loaded {
    pub entries: Vec<ModelEntry>,
    /// False when the rules changed since the index was written: keep hashes, detect again.
    pub detection_current: bool,
    /// The plugin rules fingerprint recorded with the entries.
    pub plugin_rules: String,
}

/// A missing, unreadable or foreign index is an empty one: it is only a cache.
pub fn load(path: &Path, detect_version: u32) -> Loaded {
    let empty = Loaded { entries: Vec::new(), detection_current: true, plugin_rules: super::rules_fingerprint(&[]) };
    let Ok(bytes) = fs::read(path) else { return empty };
    match serde_json::from_slice::<IndexFile>(&bytes) {
        Ok(f) if f.format == FORMAT && f.version == VERSION => {
            Loaded { entries: f.entries, detection_current: f.detect_version == detect_version, plugin_rules: f.plugin_rules }
        }
        _ => empty,
    }
}

pub fn save(path: &Path, entries: Vec<ModelEntry>, detect_version: u32, plugin_rules: String) -> io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(dir)?;
    }
    let file = IndexFile { format: FORMAT.into(), version: VERSION, detect_version, plugin_rules, entries };
    let json = serde_json::to_vec_pretty(&file).map_err(io::Error::other)?;
    // One temporary name per process: two processes saving at once must not rename each other's file.
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let mut f = private_file(&tmp)?;
    f.write_all(&json)?;
    f.sync_all()?;
    fs::rename(&tmp, path)
}

#[cfg(unix)]
fn private_file(path: &Path) -> io::Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)
}

#[cfg(not(unix))]
fn private_file(path: &Path) -> io::Result<fs::File> {
    fs::File::create(path)
}
