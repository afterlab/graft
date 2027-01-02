//! The persisted model index: entries with their hashes, so a restart reuses both detection and
//! SHA-256 for every file whose (path, size, mtime) is unchanged. Written atomically and readable
//! by the owner only (it holds host paths).

use super::ModelEntry;
use graft_types::Sha256;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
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
    #[serde(default, skip_serializing_if = "Gone::is_empty")]
    gone: Gone,
}

/// How long the hash of a file that is not there any more is kept, and of how many files.
const KEPT_FOR: Duration = Duration::from_secs(90 * 24 * 3600);
const KEPT_FILES: usize = 20_000;

/// The hashes of files that vanished, for when they come back: a drive that was not there for a while is not read
/// again. Nobody sees them in a list.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Gone(BTreeMap<PathBuf, GoneFile>);

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GoneFile {
    size: u64,
    mtime_ns: u128,
    sha256: Sha256,
    /// Seconds since 1970.
    since: u64,
}

impl Gone {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Keeps the hash of a file that is not there any more, if it has one.
    pub fn keep(&mut self, e: &ModelEntry, now: SystemTime) {
        if let Some(sha256) = e.sha256.clone() {
            let file = GoneFile {
                size: e.size,
                mtime_ns: e.mtime_ns,
                sha256,
                since: seconds(now),
            };
            self.0.insert(e.path.clone(), file);
        }
    }

    /// The hash of a file that is back as it was.
    pub fn take(&mut self, path: &Path, size: u64, mtime_ns: u128) -> Option<Sha256> {
        let file = self.0.get(path)?;
        if file.size != size || file.mtime_ns != mtime_ns {
            return None;
        }
        self.0.remove(path).map(|f| f.sha256)
    }

    /// Lets go of what was kept too long, and of the oldest when there are too many.
    pub fn trim(&mut self, now: SystemTime) {
        let now = seconds(now);
        self.0
            .retain(|_, f| now.saturating_sub(f.since) <= KEPT_FOR.as_secs());
        let over = self.0.len().saturating_sub(KEPT_FILES);
        if over > 0 {
            let mut all: Vec<(u64, PathBuf)> =
                self.0.iter().map(|(p, f)| (f.since, p.clone())).collect();
            all.sort();
            for (_, path) in &all[..over] {
                self.0.remove(path);
            }
        }
    }
}

fn seconds(at: SystemTime) -> u64 {
    at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// What was read back from disk.
pub struct Loaded {
    pub entries: Vec<ModelEntry>,
    pub(super) gone: Gone,
    /// False when the rules changed since the index was written: keep hashes, detect again.
    pub detection_current: bool,
    /// The plugin rules fingerprint recorded with the entries.
    pub plugin_rules: String,
}

/// A missing, unreadable or foreign index is an empty one: it is only a cache.
pub fn load(path: &Path, detect_version: u32) -> Loaded {
    let empty = Loaded {
        entries: Vec::new(),
        gone: Gone::default(),
        detection_current: true,
        plugin_rules: super::rules_fingerprint(&[]),
    };
    let Ok(bytes) = fs::read(path) else {
        return empty;
    };
    match serde_json::from_slice::<IndexFile>(&bytes) {
        Ok(f) if f.format == FORMAT && f.version == VERSION => Loaded {
            entries: f.entries,
            gone: f.gone,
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

pub(super) fn save(
    path: &Path,
    entries: Vec<ModelEntry>,
    gone: Gone,
    detect_version: u32,
    plugin_rules: String,
) -> io::Result<()> {
    let file = IndexFile {
        format: FORMAT.into(),
        version: VERSION,
        detect_version,
        plugin_rules,
        entries,
        gone,
    };
    let json = serde_json::to_vec_pretty(&file).map_err(io::Error::other)?;
    graft_types::fs_util::write_atomic_private(path, &json)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str) -> ModelEntry {
        serde_json::from_value(serde_json::json!({
            "path": name, "name": name, "size": 1, "mtime_ns": 2, "sha256": "ab", "format": "safetensors",
            "detected": {"kind": "lora", "rule": "test"}
        }))
        .expect("an entry")
    }

    #[test]
    fn what_vanished_is_kept_for_ninety_days_and_20_000_files() {
        let day = Duration::from_secs(24 * 3600);
        let start = UNIX_EPOCH + day * 20_000;
        let mut gone = Gone::default();
        gone.keep(&entry("old"), start);
        gone.trim(start + day * 90);
        assert!(!gone.is_empty());
        gone.trim(start + day * 91);
        assert!(gone.is_empty());

        for n in 0..KEPT_FILES + 3 {
            let at = start + Duration::from_secs(n as u64);
            gone.keep(&entry(&format!("{n}")), at);
        }
        gone.trim(start + day);
        assert_eq!(gone.0.len(), KEPT_FILES);
        assert!(gone.take(Path::new("2"), 1, 2).is_none(), "the oldest go");
        assert!(gone.take(Path::new("3"), 1, 3).is_none(), "another time");
        assert!(gone.take(Path::new("3"), 1, 2).is_some());
        assert!(gone.take(Path::new("3"), 1, 2).is_none(), "taken once");
    }
}
