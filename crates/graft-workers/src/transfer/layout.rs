//! The byte layout of a tensor bundle, the same for every transport. Tensors are contiguous in order,
//! each starting at a multiple of 64 bytes, little endian, with safetensors dtype names. Python's
//! `graft_worker/transfer/layout.py` is the other half; both validate every view they receive.

use graft_protocol::TensorView;

pub(crate) const ALIGN: u64 = 64;
/// Chunk frames carry at most this much data (the frame limit is 64 MiB).
pub(crate) const CHUNK_SIZE: usize = 16 << 20;
/// A bundle larger than this is refused instead of exhausting memory.
pub(crate) const MAX_BUNDLE_BYTES: u64 = 32 << 30;

pub(crate) fn dtype_size(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        _ => return None,
    })
}

pub fn tensor_bytes(dtype: &str, shape: &[u64]) -> Result<u64, String> {
    let size = dtype_size(dtype).ok_or_else(|| format!("tensor dtype {dtype} is not supported"))?;
    shape
        .iter()
        .try_fold(size, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("tensor shape {shape:?} is too large"))
}

pub fn align(n: u64) -> u64 {
    n.div_ceil(ALIGN) * ALIGN
}

/// Offsets for tensors of the given (name, dtype, shape), in order, and the bundle length.
pub fn plan<'a>(
    tensors: impl Iterator<Item = (&'a str, &'a str, &'a [u64])>,
) -> Result<(Vec<TensorView>, u64), String> {
    let mut views = Vec::new();
    let mut offset = 0u64;
    for (name, dtype, shape) in tensors {
        views.push(TensorView {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            offset,
        });
        offset = align(
            offset
                .checked_add(tensor_bytes(dtype, shape)?)
                .ok_or("bundle too large")?,
        );
        if offset > MAX_BUNDLE_BYTES {
            return Err(format!(
                "a bundle of {} MiB is too large to transfer",
                offset >> 20
            ));
        }
    }
    Ok((views, offset))
}

/// Every view lies inside `len` bytes, is aligned, has a known dtype and a sane shape; names are
/// non-empty and unique.
pub fn validate(views: &[TensorView], len: u64) -> Result<(), String> {
    if len > MAX_BUNDLE_BYTES {
        return Err(format!("bundle length {len} is out of range"));
    }
    let mut seen = std::collections::HashSet::new();
    for v in views {
        if v.name.is_empty() || !seen.insert(v.name.as_str()) {
            return Err(format!(
                "bundle tensor name {:?} is empty or repeated",
                v.name
            ));
        }
        let size = tensor_bytes(&v.dtype, &v.shape)?;
        if v.offset % ALIGN != 0 || v.offset.checked_add(size).is_none_or(|end| end > len) {
            return Err(format!(
                "tensor {} (offset {}, {size} bytes) does not fit a bundle of {len} bytes",
                v.name, v.offset
            ));
        }
    }
    Ok(())
}
