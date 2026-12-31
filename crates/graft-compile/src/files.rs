//! Input files (`File` constants) enter cache keys with their content hash, so an edited input at the
//! same path never hits a stale entry (`docs/contracts/core-api.md` §6).

use graft_types::{FileRef, Sha256};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

/// Content hashes of the input files a document names: files under one input folder (relative
/// paths) or at absolute paths, hashed when first seen and again whenever their size or modification time changes.
pub struct InputDir {
    root: PathBuf,
    seen: Seen,
    known: Option<KnownHashes>,
}

/// The hash of a file that somebody has already and that never changes, by its path.
pub type KnownHashes = Arc<dyn Fn(&Path) -> Option<Sha256> + Send + Sync>;

/// Hash per file with the size and modification time it was taken at; shared by [`InputDir::at`].
type Seen = Arc<Mutex<HashMap<PathBuf, (u64, Option<SystemTime>, Sha256)>>>;

impl InputDir {
    /// `root`: the document's input folder, which relative paths are read from.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            seen: Arc::default(),
            known: None,
        }
    }

    /// Files that `known` knows are not read for their hash.
    pub fn with_known(mut self, known: KnownHashes) -> Self {
        self.known = Some(known);
        self
    }

    /// The same hashes for another input folder (a file is hashed once however many compiles read it).
    pub fn at(&self, root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            seen: self.seen.clone(),
            known: self.known.clone(),
        }
    }

    pub fn path_of(&self, file: &FileRef) -> PathBuf {
        file.resolve_in(&self.root)
    }

    /// The folder a node reads, when `text` names a relative one: inside this input folder, as relative
    /// input files are. `None` for an empty text, a full path or a folder of a Windows computer named on
    /// another system (the node reports that one as missing).
    pub fn folder_of(&self, text: &str) -> Option<PathBuf> {
        if graft_types::folder::resolve(&self.root, text).is_err() {
            return None;
        }
        let dir = graft_types::folder::typed(text)?;
        dir.is_relative().then(|| self.root.join(dir))
    }

    /// The SHA-256 of the file a reference names, or why it cannot be read.
    pub fn hash_of(&self, file: &FileRef) -> Result<Sha256, String> {
        let path = self.path_of(file);
        let meta = std::fs::metadata(&path).map_err(|e| e.to_string())?;
        if !meta.is_file() {
            return Err("not a file".into());
        }
        if let Some(sha) = self.known.as_ref().and_then(|known| known(&path)) {
            return Ok(sha);
        }
        let stamp = (meta.len(), meta.modified().ok());
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((len, mtime, sha)) = seen.get(&path)
            && (*len, *mtime) == stamp
            && stamp.1.is_some()
        {
            return Ok(sha.clone());
        }
        let sha = graft_types::fs_util::sha256_file(&path, None)
            .map(Sha256::new)
            .map_err(|e| e.to_string())?;
        seen.insert(path, (stamp.0, stamp.1, sha.clone()));
        Ok(sha)
    }
}
