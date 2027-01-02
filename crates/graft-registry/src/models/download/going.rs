//! What both downloaders need to go on after a lost connection: how often they try, and the hash of what is here.

use super::{DownloadError, ErrorKind, fetch::cancelled};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

/// Attempts in a row that bring next to nothing.
pub const ATTEMPTS: u32 = 6;
/// So many new bytes are getting on: the attempts are counted anew.
const PROGRESS: u64 = 1_000_000;
const BUF: usize = 256 * 1024;
/// Said while what an earlier download left is read.
pub const CHECKING: &str = "checking what is here";

/// The attempts of one file, each from the bytes that are here.
pub struct Tries {
    used: u32,
    /// The most that was here when they were last counted anew. Never less: a server that always begins again and never
    /// gets further is given up.
    best: u64,
    second: Duration,
}

impl Tries {
    /// `second`: how long a second of waiting is (a test has no time).
    pub fn new(second: Duration) -> Self {
        Self {
            used: 0,
            best: 0,
            second,
        }
    }

    /// Whether there is another attempt, with so many bytes here.
    pub fn another(&mut self, have: u64) -> bool {
        if have >= self.best + PROGRESS {
            self.best = have;
            self.used = self.used.min(1);
        }
        self.used += 1;
        self.used <= ATTEMPTS
    }

    pub fn number(&self) -> u32 {
        self.used
    }

    /// The seconds to wait before this attempt; none before the first.
    pub fn wait(&self) -> Option<u32> {
        (self.used > 1).then(|| 1 << self.used.min(5))
    }

    /// Waits that long, or until it is cancelled.
    pub fn pause(&self, cancel: &AtomicBool) -> Result<(), DownloadError> {
        let mut left = self.second * self.wait().unwrap_or(0);
        while !left.is_zero() && !cancel.load(Ordering::Relaxed) {
            let step = left.min(Duration::from_millis(200));
            std::thread::sleep(step);
            left -= step;
        }
        match cancel.load(Ordering::Relaxed) {
            true => Err(cancelled()),
            false => Ok(()),
        }
    }
}

/// The hash of the first bytes of a file that is on its way, kept from one attempt to the next.
#[derive(Default)]
pub struct Here {
    hasher: Sha256,
    bytes: u64,
}

impl Here {
    /// Brings it to the `have` bytes of `part`, which are read only when it does not know them; `tell` is called before
    /// that. Returns how many there are.
    pub fn catch_up(
        &mut self,
        part: &Path,
        have: u64,
        cancel: &AtomicBool,
        tell: &dyn Fn(),
    ) -> Result<u64, DownloadError> {
        if self.bytes == have {
            return Ok(have);
        }
        *self = Self::default();
        if have == 0 {
            return Ok(0);
        }
        tell();
        let failed = |e: io::Error| {
            let what = format!("reading the partial download: {e}");
            DownloadError::new(ErrorKind::Io, what)
        };
        let mut file = File::open(part).map_err(failed)?.take(have);
        let mut buf = vec![0u8; BUF];
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(cancelled());
            }
            match file.read(&mut buf) {
                Ok(0) => return Ok(self.bytes),
                Ok(n) => {
                    #[cfg(test)]
                    READ.with(|read| read.set(read.get() + n as u64));
                    self.add(&buf[..n]);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(failed(e)),
            }
        }
    }

    /// Bytes that were written behind those.
    pub fn add(&mut self, bytes: &[u8]) {
        self.hasher.update(bytes);
        self.bytes += bytes.len() as u64;
    }

    /// The file begins again.
    pub fn restart(&mut self) {
        *self = Self::default();
    }

    /// Lower-case hex.
    pub fn digest(self) -> String {
        graft_types::fs_util::hex(&self.hasher.finalize())
    }
}

#[cfg(test)]
thread_local! {
    /// Bytes of partial downloads this thread read.
    pub(super) static READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many attempts a file gets when this much is here before each.
    fn attempts(have: impl Fn(u64) -> u64) -> u64 {
        let mut tries = Tries::new(Duration::ZERO);
        (0..).find(|n| !tries.another(have(*n))).expect("an end")
    }

    #[test]
    fn attempts_are_counted_from_the_last_megabyte() {
        assert_eq!(
            attempts(|_| 18_000_000_000),
            6,
            "what was here is no progress"
        );
        // A megabyte in the fourth attempt: five more after it.
        assert_eq!(attempts(|n| if n < 4 { 10 } else { 1_000_010 }), 9);
        // It begins again each time and never gets further.
        assert_eq!(attempts(|n| if n == 0 { 0 } else { 1_500_000 }), 6);
        // Little by little is progress too.
        assert_eq!(attempts(|n| n.min(40) * 400_000), 44);
    }
}
