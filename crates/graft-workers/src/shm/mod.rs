//! Shared-memory segments. POSIX `shm_open` on Linux/macOS, named file mappings on Windows (the same
//! API Python's `SharedMemory` uses). Names: `{shm_prefix}-{worker_id}-{seq}` for segments the worker
//! creates, `{shm_prefix}-{worker_id}-h{seq}` for the host's. Ownership: the creator writes, sends the
//! `ShmRef`, and keeps the segment until the reader answers `TransferDone`; then it goes back to a
//! small per-size-class pool or is unlinked.

mod pool;
#[cfg(unix)]
mod posix;
#[cfg(windows)]
mod windows;

pub(crate) use pool::SegmentPool;

#[cfg(unix)]
use posix as platform;
#[cfg(windows)]
use windows as platform;

use std::io;

/// A mapped segment. Dropping unmaps it; `unlink` also removes the name (POSIX) or closes the
/// creator's handle (Windows, where the mapping lives on while the other side holds it open).
pub struct Segment {
    name: String,
    /// Bytes in use (what `bytes` shows).
    len: u64,
    /// Bytes mapped.
    cap: u64,
    map: platform::Map,
}

impl Segment {
    /// A new segment of `len` bytes, readable and writable by this user only. Space is reserved up
    /// front where the platform allows, so a full tmpfs fails here instead of killing a reader with
    /// SIGBUS later. Fails if the name exists.
    pub fn create(name: &str, len: u64) -> io::Result<Self> {
        check_name(name)?;
        Ok(Self {
            name: name.to_string(),
            len,
            cap: len,
            map: platform::Map::create(name, len)?,
        })
    }

    /// Attach to an existing segment the other side created; it must hold at least `len` bytes.
    pub fn open(name: &str, len: u64) -> io::Result<Self> {
        check_name(name)?;
        Ok(Self {
            name: name.to_string(),
            len,
            cap: len,
            map: platform::Map::open(name, len)?,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes mapped (a pooled segment is larger than the bundle in it).
    pub fn capacity(&self) -> u64 {
        self.cap
    }

    /// Use the first `len` bytes (at most the capacity).
    pub fn set_len(&mut self, len: u64) {
        self.len = len.min(self.cap);
    }

    pub fn bytes(&self) -> &[u8] {
        &self.map.as_slice()[..self.len as usize]
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        let len = self.len as usize;
        &mut self.map.as_mut_slice()[..len]
    }

    /// Remove the segment's name (and unmap).
    pub fn unlink(self) -> io::Result<()> {
        platform::unlink(&self.name)
    }
}

/// Segment names are plain: letters, digits, `_`, `-`, `.`; no path characters.
pub(crate) fn check_name(name: &str) -> io::Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 200
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if ok {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid shared-memory segment name {name:?}"),
        ))
    }
}

/// A name part from an arbitrary id (environment and worker ids): unsafe characters become `_`.
pub(crate) fn sanitize(part: &str) -> String {
    part.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Pool size class: quarter steps between powers of two (waste at most 25 %), at least 1 MiB.
/// Python's `transfer/layout.py` computes the same classes.
pub(crate) fn size_class(n: u64) -> u64 {
    const MIN: u64 = 1 << 20;
    if n <= MIN {
        return MIN;
    }
    let base = 1u64 << (63 - n.leading_zeros());
    let step = base >> 2;
    base + (n - base).div_ceil(step) * step
}

/// Remove every segment whose name starts with `prefix` (a dead worker's leftovers). Linux lists
/// `/dev/shm`; elsewhere segments die with their last handle or cannot be listed.
pub(crate) fn sweep_prefix(prefix: &str) -> usize {
    platform::sweep(|name| name.starts_with(prefix))
}

/// Segment names start with this and the host's pid: `gr<pid>-<worker id>-…`.
pub const HOST_PREFIX: &str = "gr";

/// Remove segments of hosts that no longer run (names `gr<pid>-…` or `lx<pid>-…` with a dead pid). Run once at start.
pub(crate) fn sweep_stale_hosts() -> usize {
    platform::sweep_dead_hosts()
}
