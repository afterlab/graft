//! Per-connection transfer state, touched from the frame reader thread (chunks, `transfer_done`) and
//! from async callers: unfinished chunk streams, the host's segments in flight and its segment pool.

use super::layout::MAX_BUNDLE_BYTES;
use crate::{
    lock,
    shm::{self, Segment, SegmentPool},
};
use graft_protocol::{Chunk, StreamId};
use std::{collections::HashMap, io, sync::Mutex};

/// Streams being received at once (a worker sends one per export, in order).
const MAX_OPEN_STREAMS: usize = 4;

struct Stream {
    data: Vec<u8>,
    next_seq: u32,
    done: bool,
}

struct Inner {
    streams: HashMap<StreamId, Stream>,
    inflight: HashMap<String, Segment>,
    pool: SegmentPool,
}

pub(crate) struct TransferState {
    /// `<shm_prefix>-<worker id>-`: every segment of this worker starts with it.
    worker_prefix: String,
    inner: Mutex<Inner>,
}

impl TransferState {
    pub(crate) fn new(shm_prefix: &str, worker_id: &str) -> Self {
        let worker_prefix = format!("{shm_prefix}-{worker_id}-");
        let pool = SegmentPool::new(format!("{worker_prefix}h"));
        Self {
            worker_prefix,
            inner: Mutex::new(Inner {
                streams: HashMap::new(),
                inflight: HashMap::new(),
                pool,
            }),
        }
    }

    /// Names this worker creates are `<worker prefix><digits>`; anything else is refused.
    pub(crate) fn is_worker_segment(&self, name: &str) -> bool {
        name.strip_prefix(&self.worker_prefix)
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
    }

    /// Add a chunk to its stream; chunks must arrive in sequence. An error drops the stream.
    pub(crate) fn on_chunk(&self, chunk: Chunk) -> Result<(), String> {
        let mut inner = lock(&self.inner);
        if !inner.streams.contains_key(&chunk.stream) && inner.streams.len() >= MAX_OPEN_STREAMS {
            return Err(format!(
                "too many unfinished chunk streams; dropping stream {}",
                chunk.stream
            ));
        }
        let s = inner.streams.entry(chunk.stream).or_insert(Stream {
            data: Vec::new(),
            next_seq: 0,
            done: false,
        });
        let (done, next, size) = (s.done, s.next_seq, s.data.len());
        let bad = if done || chunk.seq != next {
            Some(format!(
                "chunk {} of stream {} is out of order",
                chunk.seq, chunk.stream
            ))
        } else if (size + chunk.data.len()) as u64 > MAX_BUNDLE_BYTES {
            Some(format!(
                "stream {} exceeds the transfer size limit",
                chunk.stream
            ))
        } else {
            None
        };
        if let Some(why) = bad {
            inner.streams.remove(&chunk.stream);
            return Err(why);
        }
        let s = inner
            .streams
            .get_mut(&chunk.stream)
            .expect("inserted above");
        s.data.extend_from_slice(&chunk.data);
        s.next_seq += 1;
        s.done = chunk.last;
        Ok(())
    }

    /// The finished stream's bytes; the stream is gone afterwards.
    pub(crate) fn take_stream(&self, stream: StreamId, bytes: u64) -> Result<Vec<u8>, String> {
        match lock(&self.inner).streams.remove(&stream) {
            Some(s) if s.done && s.data.len() as u64 == bytes => Ok(s.data),
            Some(s) if s.done => Err(format!(
                "chunk stream {stream} holds {} bytes, {bytes} were announced",
                s.data.len()
            )),
            Some(_) => Err(format!("chunk stream {stream} is unfinished")),
            None => Err(format!("chunk stream {stream} is missing")),
        }
    }

    pub(crate) fn drop_stream(&self, stream: StreamId) {
        lock(&self.inner).streams.remove(&stream);
    }

    /// A segment of `len` bytes for an import, from the pool when one of the size class is free.
    pub(crate) fn acquire(&self, len: u64) -> io::Result<Segment> {
        lock(&self.inner).pool.acquire(len)
    }

    /// The segment now belongs to the worker's reading; it returns to the pool on `transfer_done`.
    pub(crate) fn begin_inflight(&self, seg: Segment) {
        lock(&self.inner)
            .inflight
            .insert(seg.name().to_string(), seg);
    }

    /// The worker finished reading `name`. False when it is not one of ours in flight.
    pub(crate) fn on_worker_done(&self, name: &str) -> bool {
        let mut inner = lock(&self.inner);
        match inner.inflight.remove(name) {
            Some(seg) => {
                inner.pool.give_back(seg);
                true
            }
            None => false,
        }
    }

    /// An import failed: the segment is not reused (the worker may still hold it open).
    pub(crate) fn abandon(&self, name: &str) {
        if let Some(seg) = lock(&self.inner).inflight.remove(name) {
            let _ = seg.unlink();
        }
    }

    pub(crate) fn pool_stats(&self) -> String {
        lock(&self.inner).pool.stats()
    }

    /// The worker is gone: drop streams, unlink everything of ours, sweep what it left in the OS
    /// (segments it created and never got a `transfer_done` for). Returns the number swept.
    pub(crate) fn close(&self) -> usize {
        {
            let mut inner = lock(&self.inner);
            inner.streams.clear();
            for (_, seg) in inner.inflight.drain() {
                let _ = seg.unlink();
            }
            inner.pool.clear();
        }
        shm::sweep_prefix(&self.worker_prefix)
    }
}
