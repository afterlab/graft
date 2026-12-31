//! A file before it is in the library: what a dialog shows of it while nothing is saved.

use crate::{Library, Result, disk, facts, store::lock, take::file_of, tidy::older};
use graft_types::{AssetFile, AssetLink, AssetThumb, Sha256, fs_util::canonicalize};
use sha2::Digest as _;
use std::{path::Path, time::Duration};

/// The start of the names of the small pictures made here: no file of the library has such a name.
const LOOK: &str = "look-";
/// They go after this time: the dialog is closed long since.
const KEPT: Duration = Duration::from_secs(24 * 60 * 60);

/// What a file is, and its small picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    /// As the library would have it, with an empty `sha256`: the file was not read whole.
    pub file: AssetFile,
    pub thumb: AssetThumb,
}

impl Library {
    /// What `path` is, by its content, and its small picture. Takes nothing in and writes only into the cache; a large
    /// file is as quick as a small one.
    pub fn look(&self, path: &Path) -> Result<Look> {
        let bad = |e: std::io::Error| disk::io_error(path, &e);
        let full = canonicalize(path).map_err(bad)?;
        let (_, meta) = disk::open_source(&full)?;
        let mtime = disk::mtime(&meta);
        let facts = facts::read(&full).map_err(bad)?;
        let name = disk::safe_name(&full.to_string_lossy());
        let mut file = file_of(facts, Sha256::new(""), meta.len(), name);
        let mark = format!("{}\n{}\n{mtime}", full.display(), meta.len());
        file.link = Some(AssetLink {
            path: full.clone(),
            size: meta.len(),
            mtime,
            extra: Default::default(),
        });
        self.ask_ffprobe(&mut file);
        let mark = sha2::Sha256::digest(mark.as_bytes());
        let mark: String = mark[..16].iter().map(|b| format!("{b:02x}")).collect();
        let stem = format!("{LOOK}{mark}");
        // One at a time, as those of the library.
        let _one = lock(&self.no_thumb);
        let thumb = self.small_picture(&full, &file, &stem);
        file.link = None;
        Ok(Look {
            file,
            thumb: thumb.unwrap_or(AssetThumb::None),
        })
    }

    /// Removes the small pictures of files that were only looked at.
    pub(crate) fn tidy_looks(&self) {
        let dir = lock(&self.options).thumbs.clone();
        for name in disk::names(&dir).unwrap_or_default() {
            let path = dir.join(&name);
            if name.starts_with(LOOK) && older(&path, KEPT) {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}
