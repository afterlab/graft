//! Bit-exact tensor files: the safetensors layout (8-byte header length, JSON header, raw little-endian
//! data in the original dtype), so a disk hit returns exactly the bytes a miss produced. The tensor order
//! and the bundle's JSON metadata travel in `__metadata__`.

use graft_types::fs_util;
use graft_workers::{HostTensor, TensorBundle};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};

const META_KEY: &str = "graft.bundle";
const ORDER_KEY: &str = "graft.order";
/// Headers larger than this are refused (a corrupt or hostile file).
const MAX_HEADER: u64 = 16 << 20;
/// Tensors are hashed and written, or read and hashed, in pieces of this size.
const PIECE: usize = 1 << 20;

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Writes the file; its size and the hash of the tensors (`TensorBundle::digest`), taken on the way.
pub(crate) fn write(path: &Path, bundle: &TensorBundle) -> io::Result<(u64, String)> {
    let mut header = Map::new();
    let mut offset = 0u64;
    for t in &bundle.tensors {
        let end = offset + t.data.len() as u64;
        header.insert(
            t.name.clone(),
            json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [offset, end]}),
        );
        offset = end;
    }
    let order: Vec<&str> = bundle.tensors.iter().map(|t| t.name.as_str()).collect();
    header.insert(
        "__metadata__".into(),
        json!({META_KEY: bundle.meta.to_string(), ORDER_KEY: serde_json::to_string(&order)?}),
    );
    let mut text = serde_json::to_vec(&Value::Object(header))?;
    while text.len() % 8 != 0 {
        text.push(b' ');
    }
    let mut file = File::create(path)?;
    file.write_all(&(text.len() as u64).to_le_bytes())?;
    file.write_all(&text)?;
    let mut hash = Sha256::new();
    for piece in bundle.tensors.iter().flat_map(|t| t.data.chunks(PIECE)) {
        hash.update(piece);
        file.write_all(piece)?;
    }
    let size = 8 + text.len() as u64 + offset;
    Ok((size, fs_util::hex(&hash.finalize())))
}

/// Reads the file; the bundle and the hash of its tensors, taken on the way.
pub(crate) fn read(path: &Path) -> io::Result<(TensorBundle, String)> {
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut len = [0; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len > MAX_HEADER || 8 + len > size {
        return Err(invalid("tensor file header out of bounds"));
    }
    let data = 8 + len;
    let mut text = vec![0; len as usize];
    file.read_exact(&mut text)?;
    let header: Map<String, Value> = serde_json::from_slice(&text)?;
    let meta_map = header
        .get("__metadata__")
        .and_then(Value::as_object)
        .ok_or_else(|| invalid("no metadata"))?;
    let meta: Value = serde_json::from_str(
        meta_map
            .get(META_KEY)
            .and_then(Value::as_str)
            .unwrap_or("null"),
    )?;
    let order: Vec<String> = serde_json::from_str(
        meta_map
            .get(ORDER_KEY)
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("no tensor order"))?,
    )?;
    let mut hash = Sha256::new();
    let mut tensors = Vec::with_capacity(order.len());
    for name in order {
        let t = header
            .get(&name)
            .ok_or_else(|| invalid(format!("tensor {name} missing from the header")))?;
        let dtype = t["dtype"]
            .as_str()
            .ok_or_else(|| invalid("dtype"))?
            .to_owned();
        let shape: Vec<u64> = serde_json::from_value(t["shape"].clone())?;
        let range: [u64; 2] = serde_json::from_value(t["data_offsets"].clone())?;
        let expect =
            graft_workers::transfer::layout::tensor_bytes(&dtype, &shape).map_err(invalid)?;
        if range[1] < range[0] || range[1] > size - data || range[1] - range[0] != expect {
            return Err(invalid(format!("tensor {name} has bad offsets")));
        }
        file.seek(SeekFrom::Start(data + range[0]))?;
        let mut bytes = vec![0; expect as usize];
        for piece in bytes.chunks_mut(PIECE) {
            file.read_exact(piece)?;
            hash.update(&*piece);
        }
        tensors.push(HostTensor {
            name,
            dtype,
            shape,
            data: bytes,
        });
    }
    let bundle = TensorBundle { tensors, meta };
    Ok((bundle, fs_util::hex(&hash.finalize())))
}
