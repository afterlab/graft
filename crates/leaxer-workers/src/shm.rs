//! Shared-memory segments. POSIX `shm_open` on Linux/macOS, named file mappings on Windows.
//! Names: `{shm_prefix}-{worker_id}-{seq}`. Ownership: the creator writes, sends the `ShmRef`, and
//! keeps the segment until the reader answers `TransferDone`; then it unlinks. Segments are
//! recycled from a small per-size-class pool.

pub struct Segment {
    pub name: String,
    pub len: u64,
}

impl Segment {
    pub fn create(name: &str, len: u64) -> std::io::Result<Self> {
        let _ = (name, len);
        todo!("workers lane")
    }
    pub fn open(name: &str, len: u64) -> std::io::Result<Self> {
        let _ = (name, len);
        todo!("workers lane")
    }
    pub fn bytes(&self) -> &[u8] {
        todo!("workers lane")
    }
    pub fn unlink(self) -> std::io::Result<()> {
        todo!("workers lane")
    }
}
