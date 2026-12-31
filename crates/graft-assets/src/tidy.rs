//! What goes from the library by itself: assets deleted 30 days ago, states for Undo as old, and copies nothing names.

use crate::{
    Library, Result, disk,
    store::{Writer, files_of, parse_item},
};
use graft_types::{
    AssetId,
    fs_util::{retry_busy, rfc3339},
};
use std::{
    collections::HashSet,
    fs,
    path::Path,
    time::{Duration, SystemTime},
};

const DAY: Duration = Duration::from_secs(86_400);
/// How long a deleted asset waits, and how long a change can be taken back.
pub const DELETED_DAYS: u32 = 30;

/// Folder and name of every copy that is named.
pub(crate) type Named = HashSet<(String, String)>;

pub(crate) fn older(path: &Path, age: Duration) -> bool {
    fs::symlink_metadata(path)
        .and_then(|m| m.modified())
        .is_ok_and(|t| t.elapsed().is_ok_and(|e| e > age))
}

impl Library {
    /// Run once after a start, on the helper thread that loaded the library.
    pub fn tidy(&self) {
        if !self.layout.root.is_dir() {
            return;
        }
        if let Err(e) = self.write(|w| w.tidy()) {
            tracing::warn!("the asset library was not tidied: {e}");
        }
        self.tidy_thumbs();
        self.tidy_looks();
    }
}

impl Writer<'_> {
    fn tidy(&self) -> Result<()> {
        let layout = &self.lib.layout;
        let wait = DAY * DELETED_DAYS;
        let limit = rfc3339(SystemTime::now() - wait);
        for name in disk::names(&layout.deleted()).unwrap_or_default() {
            let Some(id) = disk::item_id(&name) else {
                continue;
            };
            // Both the time written in it and the time of the file: a clock that jumped deletes nothing early.
            let due = self.lib.entry(&id).is_ok_and(|e| {
                e.deleted
                    .as_ref()
                    .is_some_and(|at| at.len() == limit.len() && at.ends_with('Z') && *at < limit)
            });
            if due && older(&layout.deleted().join(&name), wait) {
                let _ = disk::remove(layout, &["deleted", &name]);
            }
        }
        self.lib.refresh()?;
        for id in disk::names(&layout.before()).unwrap_or_default() {
            if !AssetId::is_valid(&id) {
                continue;
            }
            let there = ["items", "deleted"]
                .iter()
                .any(|d| layout.root.join(d).join(format!("{id}.json")).exists());
            let dir = layout.before().join(&id);
            for name in disk::names(&dir).unwrap_or_default() {
                if !there || older(&dir.join(&name), wait) {
                    let _ = disk::remove(layout, &["before", &id, &name]);
                }
            }
            disk::remove_empty(layout, &["before", &id]);
        }
        for dir in ["items", "deleted"] {
            for name in disk::names(&layout.root.join(dir)).unwrap_or_default() {
                // What a crash left of write_atomic.
                if name.contains(".json.tmp-") && older(&layout.root.join(dir).join(&name), DAY) {
                    let _ = disk::remove(layout, &[dir, &name]);
                }
            }
        }
        let Some(named) = self.named() else {
            tracing::warn!("an asset cannot be read, so no copies are removed");
            return Ok(());
        };
        for dir in disk::names(&layout.files()).unwrap_or_default() {
            let path = layout.files().join(&dir);
            if disk::is_part(&dir) {
                if older(&path, DAY) {
                    let _ = disk::remove(layout, &["files", &dir]);
                }
            } else if disk::is_copy_folder(&dir) {
                for name in disk::names(&path).unwrap_or_default() {
                    if older(&path.join(&name), DAY) {
                        self.remove_copy(&dir, &name, &named);
                    }
                }
            }
        }
        Ok(())
    }

    /// Every copy an asset, a version, a deleted asset or a state for Undo names. None when one of them cannot be read:
    /// then nobody knows, and nothing may be removed.
    pub fn named(&self) -> Option<Named> {
        let layout = &self.lib.layout;
        let mut out = Named::new();
        let mut add = |path: &Path, id: &AssetId| {
            let (asset, _) = parse_item(&retry_busy(|| fs::read(path)).ok()?, id).ok()?;
            for f in files_of(&asset).filter(|f| f.link.is_none()) {
                out.insert((f.sha256.as_str()[..16].to_owned(), f.name.clone()));
            }
            Some(())
        };
        for dir in [layout.items(), layout.deleted()] {
            for name in disk::names(&dir).ok()? {
                if let Some(id) = disk::item_id(&name) {
                    add(&dir.join(&name), &id)?;
                } else if !name.contains(".json.tmp-") {
                    // Something put there by hand, perhaps an item under another name.
                    return None;
                }
            }
        }
        for id in disk::names(&layout.before()).ok()? {
            let dir = layout.before().join(&id);
            if !AssetId::is_valid(&id) {
                return None;
            }
            for name in disk::names(&dir).ok()? {
                if name.ends_with(".json") {
                    add(&dir.join(&name), &AssetId::new(&id))?;
                }
            }
        }
        Some(out)
    }

    pub fn remove_copy(&self, dir: &str, name: &str, named: &Named) {
        if named.contains(&(dir.to_owned(), name.to_owned())) {
            return;
        }
        let layout = &self.lib.layout;
        match disk::remove(layout, &["files", dir, name]) {
            Ok(()) => disk::remove_empty(layout, &["files", dir]),
            Err(e) => tracing::warn!("assets: {e}"),
        }
    }
}
