//! Value descriptors. Tensors and loaded models stay in the worker that made them; the host holds
//! handles. Bytes move only for previews, outputs, the disk cache or a cross-environment edge.

use graft_types::{ArchId, OpaqueKind, Type};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type ValueId = u64;

/// Schema marker for msgpack `bin` payloads (`serde_bytes`). The JSON schema says
/// `{"type": "string", "format": "binary"}`; the Python generator maps it to `bytes`.
pub(crate) struct BinaryData;

impl schemars::JsonSchema for BinaryData {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "BinaryData".into()
    }

    fn inline_schema() -> bool {
        true
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({ "type": "string", "format": "binary" })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ValueDesc {
    pub ty: Type,
    pub repr: ValueRepr,
    #[serde(default)]
    pub meta: ValueMeta,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "repr", rename_all = "snake_case")]
pub enum ValueRepr {
    /// Int/Float/String/Bool/resolved Seed/ModelRef(+host path)/FileRef/small lists, as JSON.
    Inline {
        value: serde_json::Value,
    },
    /// Lives in a worker. With a descriptor (models, clips, VAEs, upscalers) any worker of the same
    /// environment can rebuild it, so it survives restarts and moves between workers without bytes.
    Resident {
        id: ValueId,
        worker: String,
        #[serde(default)]
        descriptor: Option<Descriptor>,
    },
    Shm(ShmRef),
    /// A tensor bundle sent as `chunk` frames of this stream (the stream id is the `req` of the export
    /// or import). The concatenated chunks are the bundle bytes laid out as described by `tensors`.
    Chunked {
        stream: u64,
        bytes: u64,
        #[serde(default)]
        tensors: Vec<TensorView>,
        #[serde(default)]
        meta: serde_json::Value,
    },
    /// A file in a shared folder. With `tensors` it is a tensor bundle (the bundle bytes, laid out as
    /// described); without, a plain file value.
    File {
        path: String,
        delete_after: bool,
        #[serde(default)]
        tensors: Vec<TensorView>,
        #[serde(default)]
        meta: serde_json::Value,
    },
    /// ≤ 1 MiB.
    Bytes {
        #[serde(with = "serde_bytes")]
        #[schemars(with = "BinaryData")]
        data: Vec<u8>,
    },
    /// `List<T>` of descriptors.
    List {
        items: Vec<ValueDesc>,
    },
}

/// A tensor bundle in a shared-memory segment. The creator keeps the segment alive until the
/// reader answers `TransferDone`. `len` is the bundle length; the segment may be larger (pooled).
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ShmRef {
    pub segment: String,
    pub len: u64,
    pub tensors: Vec<TensorView>,
    /// Non-tensor metadata of the bundle (opaque values).
    #[serde(default)]
    pub meta: serde_json::Value,
}

/// Contiguous, 64-byte aligned, little-endian.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TensorView {
    pub name: String,
    /// safetensors dtype names: `F32`, `F16`, `BF16`, `U8`, `F8_E4M3`, …
    pub dtype: String,
    pub shape: Vec<u64>,
    pub offset: u64,
}

/// How to rematerialise a model: loader entry + file hashes + options + patch stack.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct Descriptor(pub serde_json::Value);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TransferMode {
    Inline,
    Chunked,
    Shm,
    File,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "meta", rename_all = "snake_case")]
pub enum ValueMeta {
    #[default]
    None,
    Image {
        batch: u32,
        height: u32,
        width: u32,
        channels: u32,
    },
    Mask {
        batch: u32,
        height: u32,
        width: u32,
    },
    /// `height`/`width` are latent cells; a video latent adds `frames` (latent frames), an audio
    /// latent `length` (latent frames), a joint latent the shape of each named part.
    Latent {
        arch: ArchId,
        batch: u32,
        channels: u32,
        height: u32,
        width: u32,
        noise_mask: bool,
        #[serde(default)]
        frames: Option<u32>,
        #[serde(default)]
        length: Option<u32>,
        #[serde(default)]
        parts: BTreeMap<String, Vec<u32>>,
    },
    Conditioning {
        arch: ArchId,
        entries: u32,
        tokens: u32,
    },
    Model {
        arch: ArchId,
        name: String,
        #[serde(default)]
        sha256: Option<String>,
        patches: u32,
        #[serde(default)]
        prediction: Option<String>,
    },
    /// `can_encode = false` for decoder-only VAEs.
    Vae {
        arch: ArchId,
        can_encode: bool,
    },
    Audio {
        sample_rate: u32,
        channels: u32,
        samples: u64,
        #[serde(default)]
        batch: Option<u32>,
        #[serde(default)]
        duration_ms: Option<u64>,
        #[serde(default)]
        labels: Vec<String>,
        /// A temp WAV of this sound the worker wrote because a node view plays the port (`stems`
        /// sources, an `audio_range` source): the engine records it as the port's preview output.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preview: Option<String>,
    },
    Video {
        fps: f32,
        frames: u64,
        width: u32,
        height: u32,
        audio: bool,
    },
    Opaque {
        kind: OpaqueKind,
        summary: String,
    },
    Other {
        value: serde_json::Value,
    },
}
