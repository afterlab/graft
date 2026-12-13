//! The host's own segments (those it creates for imports): recycled per size class instead of
//! created and unlinked for every transfer.

use super::{Segment, size_class};
use std::{collections::BTreeMap, io};

/// Free segments kept for reuse (count and bytes); the rest are unlinked at once.
const MAX_FREE: usize = 4;
const MAX_FREE_BYTES: u64 = 2 << 30;

pub(crate) struct SegmentPool {
    prefix: String,
    seq: u64,
    free: BTreeMap<u64, Vec<Segment>>,
    pub created: u64,
    pub reused: u64,
}

impl SegmentPool {
    /// Segment names start with `prefix` (`<shm_prefix>-<worker id>-h`).
    pub fn new(prefix: String) -> Self {
        Self {
            prefix,
            seq: 0,
            free: BTreeMap::new(),
            created: 0,
            reused: 0,
        }
    }

    /// A segment of at least `len` bytes (its mapped length is `len`, its capacity the size class).
    pub fn acquire(&mut self, len: u64) -> io::Result<Segment> {
        let class = size_class(len);
        if let Some(mut seg) = self.free.get_mut(&class).and_then(Vec::pop) {
            self.reused += 1;
            seg.set_len(len);
            return Ok(seg);
        }
        self.seq += 1;
        self.created += 1;
        let mut seg = Segment::create(&format!("{}{}", self.prefix, self.seq), class)?;
        seg.set_len(len);
        Ok(seg)
    }

    /// The reader is done with `seg`: keep it for reuse, or unlink it when the pool is full.
    pub(crate) fn give_back(&mut self, seg: Segment) {
        let held: u64 = self.free.values().flatten().map(Segment::capacity).sum();
        let count: usize = self.free.values().map(Vec::len).sum();
        if count >= MAX_FREE || held + seg.capacity() > MAX_FREE_BYTES {
            let _ = seg.unlink();
        } else {
            self.free.entry(seg.capacity()).or_default().push(seg);
        }
    }

    pub fn clear(&mut self) {
        for seg in std::mem::take(&mut self.free).into_values().flatten() {
            let _ = seg.unlink();
        }
    }

    pub fn stats(&self) -> String {
        format!(
            "{} created, {} reused, {} pooled",
            self.created,
            self.reused,
            self.free.values().map(Vec::len).sum::<usize>()
        )
    }
}

impl Drop for SegmentPool {
    fn drop(&mut self) {
        self.clear();
    }
}
