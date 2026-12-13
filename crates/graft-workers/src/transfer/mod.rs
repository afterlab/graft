//! Moving values between the host and a worker: tensor bundles over shared memory, chunk frames or a
//! file, in both directions, with the ownership handshake and segment pooling (see `shm`). A bundle is
//! named tensors plus JSON metadata (the worker's codec says which value class it rebuilds); it
//! never contains code, so nothing is unpickled on either side.

mod export;
mod import;
pub mod layout;
mod state;

pub(crate) use state::TransferState;

use graft_protocol::{TensorView, ValueMeta, ValueRepr};
use graft_types::Type;
use sha2::{Digest, Sha256};

/// One tensor's bytes on the host (little endian, row-major).
#[derive(Clone, Debug)]
pub struct HostTensor {
    pub name: String,
    /// safetensors dtype name: `F32`, `BF16`, `U8`, …
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

/// Named tensors plus the JSON metadata that says what value they rebuild (the worker's codec).
#[derive(Clone, Debug, Default)]
pub struct TensorBundle {
    pub tensors: Vec<HostTensor>,
    pub meta: serde_json::Value,
}

impl TensorBundle {
    /// Offsets and total length of the bundle in the shared layout.
    pub fn layout(&self) -> Result<(Vec<TensorView>, u64), String> {
        layout::plan(
            self.tensors
                .iter()
                .map(|t| (t.name.as_str(), t.dtype.as_str(), t.shape.as_slice())),
        )
    }

    /// Bytes of tensor data, padding excluded.
    pub fn data_len(&self) -> u64 {
        self.tensors.iter().map(|t| t.data.len() as u64).sum()
    }

    /// SHA-256 of the tensors' bytes in order (padding excluded), hex: what both sides compare.
    pub fn digest(&self) -> String {
        let mut h = Sha256::new();
        for t in &self.tensors {
            h.update(&t.data);
        }
        graft_types::fs_util::hex(&h.finalize())
    }

    /// Write the bundle into `dst` (at least the layout's length) at the offsets of `views`.
    pub(crate) fn write_into(&self, views: &[TensorView], dst: &mut [u8]) {
        for (t, v) in self.tensors.iter().zip(views) {
            dst[v.offset as usize..v.offset as usize + t.data.len()].copy_from_slice(&t.data);
        }
    }

    /// The bundle bytes in order with zero padding, in pieces of at most `piece` bytes.
    pub(crate) fn for_each_piece(
        &self,
        views: &[TensorView],
        total: u64,
        piece: usize,
        mut f: impl FnMut(&[u8], bool) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut buf: Vec<u8> = Vec::with_capacity(piece.min(total as usize));
        let mut pos = 0u64;
        let mut feed = |bytes: &[u8], buf: &mut Vec<u8>| -> Result<(), String> {
            let mut at = 0;
            while at < bytes.len() {
                let take = (piece - buf.len()).min(bytes.len() - at);
                buf.extend_from_slice(&bytes[at..at + take]);
                at += take;
                if buf.len() == piece {
                    f(buf, false)?;
                    buf.clear();
                }
            }
            Ok(())
        };
        for (t, v) in self.tensors.iter().zip(views) {
            if v.offset > pos {
                feed(&vec![0u8; (v.offset - pos) as usize], &mut buf)?;
            }
            feed(&t.data, &mut buf)?;
            pos = v.offset + t.data.len() as u64;
        }
        if total > pos {
            feed(&vec![0u8; (total - pos) as usize], &mut buf)?;
        }
        f(&buf, true)
    }

    /// Copy tensors out of bundle bytes after validating the views against their length.
    pub(crate) fn from_bytes(
        views: &[TensorView],
        meta: serde_json::Value,
        bytes: &[u8],
    ) -> Result<Self, String> {
        layout::validate(views, bytes.len() as u64)?;
        let tensors = views
            .iter()
            .map(|v| {
                let start = v.offset as usize;
                let end = start + layout::tensor_bytes(&v.dtype, &v.shape)? as usize;
                Ok(HostTensor {
                    name: v.name.clone(),
                    dtype: v.dtype.clone(),
                    shape: v.shape.clone(),
                    data: bytes[start..end].to_vec(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self { tensors, meta })
    }
}

/// What a value is on the host.
#[derive(Clone, Debug)]
pub enum HostData {
    /// Inline, bytes or list values (no tensors).
    Plain(ValueRepr),
    Bundle(TensorBundle),
}

/// A value materialised on the host (previews, outputs, the disk cache, cross-environment edges).
#[derive(Clone, Debug)]
pub struct HostValue {
    pub ty: Type,
    pub meta: ValueMeta,
    pub data: HostData,
}

impl HostValue {
    pub fn bundle(&self) -> Option<&TensorBundle> {
        match &self.data {
            HostData::Bundle(b) => Some(b),
            HostData::Plain(_) => None,
        }
    }
}
