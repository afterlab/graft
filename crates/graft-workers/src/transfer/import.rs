//! Host to worker: `import` hands the worker a value. Tensor bundles go through a pooled shared-memory
//! segment (returned on the worker's `transfer_done`), chunk frames (stream = the request id, sent
//! ahead of the `import`) or a private file in the worker's temp folder (the worker reads and deletes it).

use super::{HostData, HostValue, TensorBundle, layout};
use crate::pool::{WorkerError, WorkerHandle};
use graft_protocol::*;
use std::io::Write;

const PREFERENCE: [TransferMode; 3] =
    [TransferMode::Shm, TransferMode::Chunked, TransferMode::File];

fn bad(e: impl std::fmt::Display) -> WorkerError {
    WorkerError::Transfer(e.to_string())
}

impl WorkerHandle {
    /// Give the worker `value`; it becomes a resident value there, under the returned id.
    pub async fn import(
        &self,
        value: &HostValue,
        mode: TransferMode,
    ) -> Result<ValueId, WorkerError> {
        let id = self.conn.host_value_id();
        match &value.data {
            HostData::Plain(repr) => {
                let desc = ValueDesc {
                    ty: value.ty.clone(),
                    repr: repr.clone(),
                    meta: value.meta.clone(),
                };
                self.send_import(id, desc).await
            }
            HostData::Bundle(bundle) => {
                if !self.transfer_modes().contains(&mode) {
                    return Err(bad(format!(
                        "the worker does not offer the {mode:?} transfer mode"
                    )));
                }
                let (views, total) = bundle.layout().map_err(bad)?;
                let (ty, meta) = (value.ty.clone(), value.meta.clone());
                match mode {
                    TransferMode::Shm => {
                        self.import_segment(id, ty, meta, bundle, views, total)
                            .await
                    }
                    TransferMode::Chunked => {
                        self.import_chunked(id, ty, meta, bundle, views, total)
                            .await
                    }
                    TransferMode::File => {
                        self.import_file(id, ty, meta, bundle, views, total).await
                    }
                    TransferMode::Inline => Err(bad("tensors cannot be imported inline")),
                }
            }
        }
    }

    /// Like `export_auto`: the best mode the worker offers, falling through on failure.
    pub async fn import_auto(
        &self,
        value: &HostValue,
    ) -> Result<(ValueId, TransferMode), WorkerError> {
        if matches!(value.data, HostData::Plain(_)) {
            return Ok((
                self.import(value, TransferMode::Inline).await?,
                TransferMode::Inline,
            ));
        }
        let offered = self.transfer_modes();
        let mut last = bad("the worker offers no way to transfer tensors");
        for mode in PREFERENCE.into_iter().filter(|m| offered.contains(m)) {
            match self.import(value, mode).await {
                Ok(id) => return Ok((id, mode)),
                Err(e @ WorkerError::Request(_)) | Err(e @ WorkerError::Transfer(_)) => {
                    self.conn.note(&format!(
                        "import through {mode:?} failed ({e}); trying the next mode"
                    ));
                    last = e;
                }
                Err(e) => return Err(e),
            }
        }
        Err(last)
    }

    /// One `import` request with a descriptor that needs no preparation.
    async fn send_import(&self, id: ValueId, desc: ValueDesc) -> Result<ValueId, WorkerError> {
        match self
            .conn
            .request(|req| HostMsg::Import {
                req,
                value: id,
                desc,
            })
            .await?
        {
            WorkerMsg::Imported { value, .. } => Ok(value),
            other => Err(WorkerError::Protocol(format!(
                "unexpected reply to import: {other:?}"
            ))),
        }
    }

    async fn import_segment(
        &self,
        id: ValueId,
        ty: graft_types::Type,
        meta: ValueMeta,
        bundle: &TensorBundle,
        views: Vec<TensorView>,
        total: u64,
    ) -> Result<ValueId, WorkerError> {
        let mut seg = self
            .conn
            .xfer
            .acquire(total)
            .map_err(|e| bad(format!("cannot create a shared-memory segment: {e}")))?;
        bundle.write_into(&views, seg.bytes_mut());
        let name = seg.name().to_string();
        self.conn.xfer.begin_inflight(seg);
        let desc = ValueDesc {
            ty,
            repr: ValueRepr::Shm(ShmRef {
                segment: name.clone(),
                len: total,
                tensors: views,
                meta: bundle.meta.clone(),
            }),
            meta,
        };
        let result = self.send_import(id, desc).await;
        if result.is_err() {
            self.conn.xfer.abandon(&name);
        }
        result
    }

    async fn import_chunked(
        &self,
        id: ValueId,
        ty: graft_types::Type,
        meta: ValueMeta,
        bundle: &TensorBundle,
        views: Vec<TensorView>,
        total: u64,
    ) -> Result<ValueId, WorkerError> {
        let result = self
            .conn
            .request_with(|req, conn| {
                let mut seq = 0u32;
                bundle
                    .for_each_piece(&views, total, layout::CHUNK_SIZE, |data, last| {
                        let chunk = Chunk {
                            stream: req,
                            seq,
                            last,
                            data: data.to_vec(),
                        };
                        seq += 1;
                        conn.send(&HostMsg::Chunk(chunk)).map_err(|e| e.to_string())
                    })
                    .map_err(bad)?;
                let repr = ValueRepr::Chunked {
                    stream: req,
                    bytes: total,
                    tensors: views.clone(),
                    meta: bundle.meta.clone(),
                };
                Ok(HostMsg::Import {
                    req,
                    value: id,
                    desc: ValueDesc { ty, repr, meta },
                })
            })
            .await?;
        match result {
            WorkerMsg::Imported { value, .. } => Ok(value),
            other => Err(WorkerError::Protocol(format!(
                "unexpected reply to import: {other:?}"
            ))),
        }
    }

    async fn import_file(
        &self,
        id: ValueId,
        ty: graft_types::Type,
        meta: ValueMeta,
        bundle: &TensorBundle,
        views: Vec<TensorView>,
        total: u64,
    ) -> Result<ValueId, WorkerError> {
        let path = std::path::Path::new(&self.conn.config().dirs.temp)
            .join(format!("xfer-h{}-{id}.bundle", std::process::id()));
        write_private_file(&path, bundle, &views, total).map_err(bad)?;
        let repr = ValueRepr::File {
            path: path.to_string_lossy().into_owned(),
            delete_after: true,
            tensors: views,
            meta: bundle.meta.clone(),
        };
        let desc = ValueDesc { ty, repr, meta };
        let result = self.send_import(id, desc).await;
        if result.is_err() {
            let _ = std::fs::remove_file(&path);
        }
        result
    }
}

fn write_private_file(
    path: &std::path::Path,
    bundle: &TensorBundle,
    views: &[TensorView],
    total: u64,
) -> Result<(), String> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options
        .open(path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    bundle.for_each_piece(views, total, layout::CHUNK_SIZE, |data, _| {
        file.write_all(data).map_err(|e| e.to_string())
    })
}
