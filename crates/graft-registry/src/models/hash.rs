//! SHA-256 of model files: streamed, cancellable, run on background threads.

use sha2::{Digest, Sha256 as Hasher};
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread::JoinHandle,
    time::Duration,
};

const CHUNK: usize = 4 << 20;

/// Lower-case hex SHA-256 of a file. Returns `ErrorKind::Interrupted` when `cancel` is set.
pub fn hash_file(path: &Path, cancel: Option<&AtomicBool>) -> io::Result<graft_types::Sha256> {
    let mut f = File::open(path)?;
    let mut hasher = Hasher::new();
    let mut buf = vec![0u8; CHUNK];
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "hashing cancelled"));
        }
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(graft_types::Sha256::new(format!("{:x}", hasher.finalize())))
}

/// The content hash of a model folder: SHA-256 over `"<sha256>  <relative path>\n"` for every file,
/// sorted by path (the `sha256sum` listing of the folder). `known` returns a file's hash when the
/// registry already has it for that (size, mtime), so shards indexed as files are not read twice.
pub fn hash_folder(dir: &Path, files: &[super::FolderFile], known: &dyn Fn(&Path, u64, u128) -> Option<graft_types::Sha256>, cancel: Option<&AtomicBool>) -> io::Result<graft_types::Sha256> {
    let mut listed = Vec::with_capacity(files.len());
    for f in files {
        let path = f.rel.split('/').fold(dir.to_path_buf(), |p, part| p.join(part));
        let sha = match known(&path, f.size, f.mtime_ns) {
            Some(h) => h,
            None => hash_file(&path, cancel)?,
        };
        listed.push((f.rel.clone(), sha));
    }
    Ok(super::folder_digest(listed.iter().map(|(r, s)| (r.as_str(), s))))
}

/// Reported after each file that was hashed.
#[derive(Clone, Debug)]
pub struct HashProgress {
    pub done: usize,
    pub total: usize,
    pub name: String,
    pub bytes: u64,
    pub elapsed: Duration,
}

#[derive(Clone, Debug, Default)]
pub struct HashReport {
    pub hashed: usize,
    pub bytes: u64,
    pub failed: usize,
    pub cancelled: bool,
    pub elapsed: Duration,
}

/// A background hashing run. Dropping it does not stop the run; call [`HashJob::cancel`].
pub struct HashJob {
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) handle: JoinHandle<HashReport>,
}

impl HashJob {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }
    pub fn join(self) -> HashReport {
        self.handle.join().unwrap_or_default()
    }
}
