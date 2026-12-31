//! SHA-256 of model files: streamed, cancellable, run on background threads.

use serde::{Deserialize, Serialize};
use std::{
    io,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::JoinHandle,
    time::Duration,
};

/// Lower-case hex SHA-256 of a file. Returns `ErrorKind::Interrupted` when `cancel` is set.
pub fn hash_file(path: &Path, cancel: Option<&AtomicBool>) -> io::Result<graft_types::Sha256> {
    graft_types::fs_util::sha256_file(path, cancel).map(graft_types::Sha256::new)
}

/// Asked before each piece of a file with the bytes read since the last time: it may wait, and `false` ends the hashing.
pub(super) type Go<'a> = &'a (dyn Fn(u64) -> bool + Sync);

/// What the background hashing of an index does, and what holds it.
#[derive(Default)]
pub(super) struct Background {
    /// One runs at a time.
    pub running: AtomicBool,
    /// Runs have the disk: it waits.
    pub held: AtomicBool,
    /// The person stopped it, for as long as this process lives or until they start it again.
    pub stopped: AtomicBool,
    /// Bytes read of the files that are not done.
    pub read: AtomicU64,
}

impl Background {
    /// Waits while it is held; false once it is stopped.
    pub fn go(&self, cancel: &AtomicBool) -> bool {
        let over = || cancel.load(Ordering::Relaxed) || self.stopped.load(Ordering::Relaxed);
        while self.held.load(Ordering::Relaxed) && !over() {
            std::thread::sleep(HELD_LOOK);
        }
        !over()
    }
}

const HELD_LOOK: Duration = Duration::from_millis(100);

/// How far the hashing of the model folders is (`ModelRegistry::hash_state`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct HashState {
    /// Models whose content is not known yet, and how much there is to read.
    pub files_left: usize,
    pub bytes_left: u64,
    /// It waits for the runs to end.
    #[serde(default)]
    pub held: bool,
    /// The person stopped it.
    #[serde(default)]
    pub stopped: bool,
}

pub(super) fn hash_file_while(path: &Path, go: Go) -> io::Result<graft_types::Sha256> {
    graft_types::fs_util::sha256_file_while(path, go).map(graft_types::Sha256::new)
}

/// The content hash of a model folder: SHA-256 over `"<sha256>  <relative path>\n"` for every file,
/// sorted by path (the `sha256sum` listing of the folder). `known` returns a file's hash when the
/// registry already has it for that (size, mtime), so shards indexed as files are not read twice.
pub fn hash_folder(
    dir: &Path,
    files: &[super::FolderFile],
    known: &dyn Fn(&Path, u64, u128) -> Option<graft_types::Sha256>,
    cancel: Option<&AtomicBool>,
) -> io::Result<graft_types::Sha256> {
    let go = |_| !cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    hash_folder_while(dir, files, known, &go)
}

pub(super) fn hash_folder_while(
    dir: &Path,
    files: &[super::FolderFile],
    known: &dyn Fn(&Path, u64, u128) -> Option<graft_types::Sha256>,
    go: Go,
) -> io::Result<graft_types::Sha256> {
    let mut listed = Vec::with_capacity(files.len());
    for f in files {
        let path = f
            .rel
            .split('/')
            .fold(dir.to_path_buf(), |p, part| p.join(part));
        let sha = match known(&path, f.size, f.mtime_ns) {
            Some(h) => h,
            None => hash_file_while(&path, go)?,
        };
        listed.push((f.rel.clone(), sha));
    }
    Ok(super::folder_digest(
        listed.iter().map(|(r, s)| (r.as_str(), s)),
    ))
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
    #[cfg(test)]
    pub(super) fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn join(self) -> HashReport {
        self.handle.join().unwrap_or_default()
    }
}
