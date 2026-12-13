//! Input files (`File` constants) enter cache keys with their content hash, so an edited input at the
//! same path never hits a stale entry (`docs/contracts/core-api.md` §6).

use graft_types::{FileRef, Sha256};
use sha2::{Digest, Sha256 as Hasher};
use std::{
    collections::HashMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

/// Content hashes of the input files a document names.
pub trait InputFiles: Send + Sync {
    /// The SHA-256 of the file a reference names, or why it cannot be read.
    fn sha256(&self, file: &FileRef) -> Result<Sha256, String>;
}

/// Files under one input folder (relative paths) or at absolute paths, hashed when first seen and
/// again whenever their size or modification time changes.
pub struct InputDir {
    root: PathBuf,
    seen: Seen,
}

/// Hash per file with the size and modification time it was taken at; shared by [`InputDir::at`].
type Seen = Arc<Mutex<HashMap<PathBuf, (u64, Option<SystemTime>, Sha256)>>>;

impl InputDir {
    /// `root`: the document's input folder, which relative paths are read from.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into(), seen: Arc::default() }
    }

    /// The same hashes for another input folder (a file is hashed once however many compiles read it).
    pub fn at(&self, root: impl Into<PathBuf>) -> Self {
        Self { root: root.into(), seen: self.seen.clone() }
    }

    pub fn path_of(&self, file: &FileRef) -> PathBuf {
        file.resolve_in(&self.root)
    }
}

impl InputFiles for InputDir {
    fn sha256(&self, file: &FileRef) -> Result<Sha256, String> {
        let path = self.path_of(file);
        let meta = std::fs::metadata(&path).map_err(|e| e.to_string())?;
        if !meta.is_file() {
            return Err("not a file".into());
        }
        let stamp = (meta.len(), meta.modified().ok());
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((len, mtime, sha)) = seen.get(&path)
            && (*len, *mtime) == stamp
            && stamp.1.is_some()
        {
            return Ok(sha.clone());
        }
        let sha = hash(&path).map_err(|e| e.to_string())?;
        seen.insert(path, (stamp.0, stamp.1, sha.clone()));
        Ok(sha)
    }
}

/// The SHA-256 of a file, lower-case hex.
pub fn hash(path: &Path) -> std::io::Result<Sha256> {
    let mut f = File::open(path)?;
    let mut hasher = Hasher::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(Sha256::new(format!("{:x}", hasher.finalize())))
}
