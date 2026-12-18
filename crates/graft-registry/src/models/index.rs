//! The persisted model index: entries with their hashes, so a restart reuses both detection and
//! SHA-256 for every file whose (path, size, mtime) is unchanged. Written atomically and readable
//! by the owner only (it holds host paths).

use super::ModelEntry;
use serde::{Deserialize, Serialize};
use std::{fs, io, path::Path};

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
    let empty = Loaded {
        entries: Vec::new(),
        detection_current: true,
        plugin_rules: super::rules_fingerprint(&[]),
    };
    let Ok(bytes) = fs::read(path) else {
        return empty;
    };
    match serde_json::from_slice::<IndexFile>(&bytes) {
        Ok(f) if f.format == FORMAT && f.version == VERSION => Loaded {
            entries: f.entries,
            detection_current: f.detect_version == detect_version,
            plugin_rules: f.plugin_rules,
        },
        _ => empty,
    }
}

/// Removes what a process that ended while it was writing the index left beside it: `<index>.tmp-<pid>-<n>`
/// (see `graft_types::fs_util::write_atomic`). The file of a process that is still running is another
/// writer's and stays: where a process can be asked whether it lives (Unix) a dead one's file goes at once,
/// elsewhere one that is older than ten minutes (a write takes milliseconds). Returns the names removed.
pub fn sweep_leftovers(index: &Path) -> Vec<String> {
    let (Some(dir), Some(name)) = (
        index.parent().filter(|d| !d.as_os_str().is_empty()),
        index.file_name().and_then(|n| n.to_str()),
    ) else {
        return Vec::new();
    };
    let prefix = format!("{name}.tmp-");
    let Ok(read) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut removed = Vec::new();
    for entry in read.flatten() {
        let file = entry.file_name();
        let Some(rest) = file.to_str().and_then(|f| f.strip_prefix(&prefix)) else {
            continue;
        };
        let mut parts = rest.split('-');
        let (Some(pid), Some(seq), None) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(pid), Ok(_)) = (pid.parse::<u32>(), seq.parse::<u64>()) else {
            continue;
        };
        if pid == std::process::id() || !abandoned(pid, &entry.path()) {
            continue;
        }
        if graft_types::fs_util::remove_file(&entry.path()).is_ok() {
            removed.push(file.to_string_lossy().into_owned());
        }
    }
    removed
}

/// Whether the writer of a temporary file is gone.
fn abandoned(pid: u32, path: &Path) -> bool {
    #[cfg(unix)]
    {
        let _ = path;
        // Signal 0 only asks whether the process exists; EPERM means it does (another user's).
        let Ok(pid) = libc::pid_t::try_from(pid) else {
            return false;
        };
        unsafe {
            libc::kill(pid, 0) == -1
                && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
        }
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > std::time::Duration::from_secs(600))
    }
}

pub fn save(
    path: &Path,
    entries: Vec<ModelEntry>,
    detect_version: u32,
    plugin_rules: String,
) -> io::Result<()> {
    let file = IndexFile {
        format: FORMAT.into(),
        version: VERSION,
        detect_version,
        plugin_rules,
        entries,
    };
    let json = serde_json::to_vec_pretty(&file).map_err(io::Error::other)?;
    graft_types::fs_util::write_atomic_private(path, &json)
}
