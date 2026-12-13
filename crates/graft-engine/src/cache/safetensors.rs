//! Bit-exact tensor files: the safetensors layout (8-byte header length, JSON header, raw little-endian
//! data in the original dtype), so a disk hit returns exactly the bytes a miss produced. The tensor order
//! and the bundle's JSON metadata travel in `__metadata__`.

use graft_workers::{HostTensor, TensorBundle};
use serde_json::{Map, Value, json};
use std::{io, path::Path};

const META_KEY: &str = "graft.bundle";
const ORDER_KEY: &str = "graft.order";
/// Headers larger than this are refused (a corrupt or hostile file).
const MAX_HEADER: u64 = 16 << 20;

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub(crate) fn write(path: &Path, bundle: &TensorBundle) -> io::Result<u64> {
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
    let mut out = Vec::with_capacity(8 + text.len() + offset as usize);
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(&text);
    for t in &bundle.tensors {
        out.extend_from_slice(&t.data);
    }
    std::fs::write(path, &out)?;
    Ok(out.len() as u64)
}

pub(crate) fn read(path: &Path) -> io::Result<TensorBundle> {
    let bytes = std::fs::read(path)?;
    let len = u64::from_le_bytes(
        bytes
            .get(..8)
            .ok_or_else(|| invalid("truncated tensor file"))?
            .try_into()
            .expect("8 bytes"),
    );
    if len > MAX_HEADER || 8 + len > bytes.len() as u64 {
        return Err(invalid("tensor file header out of bounds"));
    }
    let header: Map<String, Value> = serde_json::from_slice(&bytes[8..8 + len as usize])?;
    let data = &bytes[8 + len as usize..];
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
        if range[1] < range[0] || range[1] > data.len() as u64 || range[1] - range[0] != expect {
            return Err(invalid(format!("tensor {name} has bad offsets")));
        }
        tensors.push(HostTensor {
            name,
            dtype,
            shape,
            data: data[range[0] as usize..range[1] as usize].to_vec(),
        });
    }
    Ok(TensorBundle { tensors, meta })
}
