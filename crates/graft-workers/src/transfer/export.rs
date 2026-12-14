//! Worker to host: `export` asks the worker to materialise a resident value; the answer is a tensor
//! bundle in shared memory, chunk frames (sent before the reply) or a file, read and validated here.

use super::{HostData, HostValue, TensorBundle, layout};
use crate::pool::{WorkerError, WorkerHandle, conn::Conn};
use graft_protocol::*;
use std::{io::Read, path::Path};

/// Modes tried by `export_auto` / `import_auto`, best first, limited to what the worker offers.
const PREFERENCE: [TransferMode; 3] =
    [TransferMode::Shm, TransferMode::Chunked, TransferMode::File];

fn bad(e: impl std::fmt::Display) -> WorkerError {
    WorkerError::Transfer(e.to_string())
}

impl WorkerHandle {
    /// What the worker said it can do in `hello`.
    pub(crate) fn transfer_modes(&self) -> Vec<TransferMode> {
        self.hello().map(|h| h.transfer).unwrap_or_default()
    }

    /// Host-side segment pool counters of this worker (created, reused, pooled).
    pub fn transfer_stats(&self) -> String {
        self.conn.xfer.pool_stats()
    }

    /// Materialise a resident value on the host through `mode`. Requests run on the worker's executor
    /// thread, so an export waits for the task that is running.
    pub async fn export(
        &self,
        value: ValueId,
        mode: TransferMode,
    ) -> Result<HostValue, WorkerError> {
        if !self.transfer_modes().contains(&mode) {
            return Err(bad(format!(
                "the worker does not offer the {mode:?} transfer mode"
            )));
        }
        let desc = match self
            .conn
            .request(|req| HostMsg::Export { req, value, mode })
            .await?
        {
            WorkerMsg::Exported { desc, .. } => desc,
            other => {
                return Err(WorkerError::Protocol(format!(
                    "unexpected reply to export: {other:?}"
                )));
            }
        };
        materialise(&self.conn, desc)
    }

    /// Shared memory when the worker has it, else chunk frames, else a file; a mode that fails (no
    /// space left in shared memory, say) falls through to the next. Returns the mode that worked.
    pub async fn export_auto(
        &self,
        value: ValueId,
    ) -> Result<(HostValue, TransferMode), WorkerError> {
        let offered = self.transfer_modes();
        let mut last = bad("the worker offers no way to transfer tensors");
        for mode in PREFERENCE.into_iter().filter(|m| offered.contains(m)) {
            match self.export(value, mode).await {
                Ok(v) => return Ok((v, mode)),
                Err(e @ WorkerError::Request(_)) | Err(e @ WorkerError::Transfer(_)) => {
                    self.conn.note(&format!(
                        "export through {mode:?} failed ({e}); trying the next mode"
                    ));
                    last = e;
                }
                Err(e) => return Err(e),
            }
        }
        Err(last)
    }
}

fn materialise(conn: &Conn, desc: ValueDesc) -> Result<HostValue, WorkerError> {
    let ValueDesc { ty, repr, meta } = desc;
    let data = match repr {
        ValueRepr::Inline { .. } | ValueRepr::Bytes { .. } | ValueRepr::List { .. } => {
            HostData::Plain(repr)
        }
        ValueRepr::Shm(r) => HostData::Bundle(read_segment(conn, r)?),
        ValueRepr::Chunked {
            stream,
            bytes,
            tensors,
            meta,
        } => {
            let data = conn.xfer.take_stream(stream, bytes).map_err(bad)?;
            HostData::Bundle(TensorBundle::from_bytes(&tensors, meta, &data).map_err(bad)?)
        }
        ValueRepr::File {
            path,
            delete_after,
            tensors,
            meta,
        } if !tensors.is_empty() => {
            HostData::Bundle(read_file(conn, &path, delete_after, &tensors, meta)?)
        }
        ValueRepr::File { .. } | ValueRepr::Resident { .. } => {
            return Err(bad(
                "the worker answered an export with a value that is not a bundle",
            ));
        }
    };
    Ok(HostValue { ty, meta, data })
}

/// Copy a worker-created segment out and release it (`transfer_done` goes out whatever happens).
fn read_segment(conn: &Conn, r: ShmRef) -> Result<TensorBundle, WorkerError> {
    let result = (|| {
        if !conn.xfer.is_worker_segment(&r.segment) {
            return Err(format!(
                "segment {:?} is not one this worker may create",
                r.segment
            ));
        }
        layout::validate(&r.tensors, r.len)?;
        let seg = crate::shm::Segment::open(&r.segment, r.len)
            .map_err(|e| format!("cannot open segment {}: {e}", r.segment))?;
        TensorBundle::from_bytes(&r.tensors, r.meta.clone(), seg.bytes())
    })();
    let _ = conn.send(&HostMsg::TransferDone { segment: r.segment });
    result.map_err(bad)
}

/// A bundle file must be a plain file inside the worker's temp folder.
fn read_file(
    conn: &Conn,
    path: &str,
    delete_after: bool,
    views: &[TensorView],
    meta: serde_json::Value,
) -> Result<TensorBundle, WorkerError> {
    let temp = Path::new(&conn.config().dirs.temp)
        .canonicalize()
        .map_err(bad)?;
    let path = Path::new(path);
    let result = (|| {
        let real = path
            .canonicalize()
            .map_err(|e| format!("bundle file: {e}"))?;
        if !real.starts_with(&temp)
            || std::fs::symlink_metadata(path)
                .map_err(|e| e.to_string())?
                .file_type()
                .is_symlink()
        {
            return Err(
                "a bundle file must be a plain file in the worker's temp folder".to_string(),
            );
        }
        let mut data = Vec::new();
        std::fs::File::open(&real)
            .and_then(|f| f.take(layout::MAX_BUNDLE_BYTES + 1).read_to_end(&mut data))
            .map_err(|e| e.to_string())?;
        TensorBundle::from_bytes(views, meta, &data)
    })();
    if delete_after {
        // Retried on Windows, where a file the worker has only just closed may still be held a moment.
        let _ = graft_types::fs_util::remove_file(path);
    }
    result.map_err(bad)
}
