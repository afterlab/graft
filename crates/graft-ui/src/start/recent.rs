//! Recently opened graph files: a small JSON list next to the layout file.

use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

/// Entries kept.
const KEEP: usize = 12;

/// Larger lists are not ours; the file is read only up to this size.
const MAX_BYTES: u64 = 1 << 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Recent {
    pub path: PathBuf,
    pub title: String,
    /// Seconds since the Unix epoch.
    pub opened: u64,
}

#[derive(Clone, Debug)]
pub struct RecentStore {
    path: PathBuf,
}

impl RecentStore {
    pub fn in_dir(dir: &Path) -> Self {
        Self { path: dir.join("recent.json") }
    }

    pub fn load(&self) -> Vec<Recent> {
        let Ok(meta) = fs::metadata(&self.path) else { return Vec::new() };
        if meta.len() > MAX_BYTES {
            return Vec::new();
        }
        let list: Vec<Recent> = fs::read_to_string(&self.path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        list.into_iter().filter(|r| r.path.is_file()).take(KEEP).collect()
    }

    /// Put `path` first (once) and write the list; a failed write only loses the history.
    pub fn push(&self, path: &Path, title: &str) -> Vec<Recent> {
        let mut list = self.load();
        list.retain(|r| r.path != path);
        let opened = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        list.insert(0, Recent { path: path.to_owned(), title: title.to_owned(), opened });
        list.truncate(KEEP);
        if let Err(e) = self.write(&list) {
            tracing::warn!("could not write {}: {e}", self.path.display());
        }
        list
    }

    fn write(&self, list: &[Recent]) -> std::io::Result<()> {
        if let Some(dir) = self.path.parent() {
            fs::create_dir_all(dir)?;
        }
        let tmp = self.path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(list)?)?;
        fs::rename(&tmp, &self.path)
    }
}
