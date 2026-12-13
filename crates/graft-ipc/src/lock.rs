//! `<data>/engine.lock`: exactly one engine serves the endpoint at a time.

use crate::{endpoint, token::write_private};
use serde::{Deserialize, Serialize};
use std::{fs::File, io, path::Path};

/// What the holder wrote next to the lock, for messages ("stop the agent session, pid 123").
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LockInfo {
    pub pid: u32,
    pub headless: bool,
    pub client: String,
}

/// The lock; released when dropped (also when the process dies).
#[derive(Debug)]
pub struct EngineLock {
    _file: File,
}

pub enum Acquired {
    Held(EngineLock),
    /// Another engine holds it; `None` when it left no info (older or crashed mid-start).
    Busy(Option<LockInfo>),
}

/// Takes the lock without waiting.
pub fn try_acquire(data_dir: &Path, info: &LockInfo) -> io::Result<Acquired> {
    endpoint::prepare_dirs(data_dir)?;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(endpoint::lock_path(data_dir))?;
    match file.try_lock() {
        Ok(()) => {
            write_private(
                &endpoint::info_path(data_dir),
                &serde_json::to_vec(info).map_err(io::Error::other)?,
            )?;
            Ok(Acquired::Held(EngineLock { _file: file }))
        }
        Err(std::fs::TryLockError::WouldBlock) => Ok(Acquired::Busy(holder(data_dir))),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

/// The recorded holder (may be stale if the lock is actually free).
pub(crate) fn holder(data_dir: &Path) -> Option<LockInfo> {
    serde_json::from_slice(&std::fs::read(endpoint::info_path(data_dir)).ok()?).ok()
}

/// Whether any engine currently holds the lock.
pub(crate) fn is_held(data_dir: &Path) -> io::Result<bool> {
    let Ok(file) = std::fs::OpenOptions::new()
        .write(true)
        .open(endpoint::lock_path(data_dir))
    else {
        return Ok(false);
    };
    match file.try_lock() {
        Ok(()) => Ok(false),
        Err(std::fs::TryLockError::WouldBlock) => Ok(true),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

impl Acquired {
    pub(crate) fn describe_holder(info: &Option<LockInfo>) -> String {
        match info {
            Some(i) => format!(
                "{} engine (pid {}, started by {})",
                if i.headless { "a headless" } else { "an app" },
                i.pid,
                i.client
            ),
            None => "another engine".into(),
        }
    }
}
