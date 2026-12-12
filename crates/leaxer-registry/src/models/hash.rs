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
pub fn hash_file(path: &Path, cancel: Option<&AtomicBool>) -> io::Result<leaxer_types::Sha256> {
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
    Ok(leaxer_types::Sha256::new(format!("{:x}", hasher.finalize())))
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
