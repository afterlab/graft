//! Header-only readers: safetensors (8-byte little-endian length + JSON) and GGUF (magic, version,
//! metadata, tensor infos). Weights are never read, and every length is bounded before it is used,
//! so a hostile or truncated file costs one small read and a typed error.

use crate::HeaderError;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    ops::Bound,
    path::Path,
};

/// The largest safetensors header accepted (the same bound the reference implementation uses).
const MAX_SAFETENSORS_HEADER: u64 = 100 * 1024 * 1024;
const MAX_GGUF_TENSORS: u64 = 1 << 20;
const MAX_GGUF_ENTRIES: u64 = 1 << 20;
const MAX_GGUF_STRING: u64 = 1 << 20;
const MAX_GGUF_DIMS: u32 = 8;

/// One tensor as the header describes it. `dtype` is already normalised (`bf16`, `fp8_e4m3fn`,
/// `Q8_0`, …) and `shape` is in framework order (GGUF dimensions are reversed to match).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<u64>,
}

impl TensorMeta {
    pub fn elements(&self) -> u64 {
        self.shape.iter().fold(1u64, |a, &d| a.saturating_mul(d))
    }
}

/// GGUF metadata the detection rules and the dtype badge need.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GgufInfo {
    pub version: u32,
    /// `general.architecture` (`flux`, `t5encoder`, …).
    pub architecture: Option<String>,
    /// `general.file_type` (the llama.cpp quantisation enum), when present.
    pub file_type: Option<u32>,
    /// `general.name` (`Qwen3.5-9B`), as the converter wrote it.
    pub name: Option<String>,
}

/// The tensors of a file, sorted by name so prefix queries are range scans.
#[derive(Clone, Debug, Default)]
pub struct Header {
    pub tensors: BTreeMap<String, TensorMeta>,
    pub gguf: Option<GgufInfo>,
    /// The quantisation format of a safetensors file whose raw dtype (`int8`, `uint8`, `fp8_*`) does not say it:
    /// `int8_convrot`, `int8`, `w4a8`, `w6a8`, `nvfp4`, `mxfp8`, `fp8_scaled`, or several joined with `+` for a
    /// mixed file (most layers first).
    pub quant: Option<String>,
}

impl Header {
    pub fn tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }
    /// True when any tensor name starts with `prefix`.
    pub(crate) fn has_prefix(&self, prefix: &str) -> bool {
        self.from_prefix(prefix)
            .next()
            .is_some_and(|(k, _)| k.starts_with(prefix))
    }
    fn from_prefix<'a>(
        &'a self,
        prefix: &str,
    ) -> impl Iterator<Item = (&'a String, &'a TensorMeta)> + 'a {
        self.tensors
            .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
    }
    /// The dtype holding most parameters (small tensors such as norms and scales do not decide).
    /// A GGUF file's `general.file_type` refines a K-quant (`Q4_K` becomes `Q4_K_S`) only when it
    /// agrees with the tensors; the tensors win otherwise, since the metadata is whatever the
    /// converter wrote.
    pub(crate) fn dominant_dtype(&self) -> Option<String> {
        let dominant = self.dominant_tensor_dtype()?;
        if let Some(q) = &self.quant
            && matches!(
                dominant.as_str(),
                "int8" | "uint8" | "fp8_e4m3fn" | "fp8_e5m2"
            )
        {
            return Some(q.clone());
        }
        let named = self
            .gguf
            .as_ref()
            .and_then(|g| g.file_type)
            .and_then(gguf_file_type_name);
        Some(match named {
            Some(n) if n.starts_with(dominant.as_str()) => n.to_owned(),
            _ => dominant,
        })
    }

    fn dominant_tensor_dtype(&self) -> Option<String> {
        let mut by: BTreeMap<&str, u64> = BTreeMap::new();
        for t in self.tensors.values() {
            let e = by.entry(t.dtype.as_str()).or_default();
            *e = e.saturating_add(t.elements());
        }
        by.into_iter()
            .max_by_key(|(_, n)| *n)
            .map(|(d, _)| d.to_owned())
    }
}

/// Whether a safetensors file ends before its last tensor does.
pub fn is_cut(path: &Path) -> bool {
    matches!(
        read_safetensors_header(path),
        Err(HeaderError::Truncated(_))
    )
}

/// Read only the header of a safetensors file.
pub(crate) fn read_safetensors_header(path: &Path) -> Result<Header, HeaderError> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    let mut len_bytes = [0u8; 8];
    f.read_exact(&mut len_bytes)
        .map_err(|_| HeaderError::Malformed("shorter than 8 bytes".into()))?;
    let len = u64::from_le_bytes(len_bytes);
    if len > MAX_SAFETENSORS_HEADER {
        return Err(HeaderError::Malformed(format!(
            "header length {len} exceeds {MAX_SAFETENSORS_HEADER}"
        )));
    }
    if 8 + len > file_len {
        return Err(HeaderError::Truncated(format!(
            "header needs {len} bytes, file has {}",
            file_len - 8
        )));
    }
    let mut json = vec![0u8; len as usize];
    f.read_exact(&mut json)?;
    let data_len = file_len - 8 - len;
    let (mut header, probes, metadata) = parse_safetensors(&json, data_len)?;
    header.quant = quant_badge(&mut f, 8 + len, &header, &probes, metadata.as_ref());
    Ok(header)
}

/// At most this many `comfy_quant` config tensors are read per file, each at most `MAX_QUANT_CONFIG` bytes.
const MAX_QUANT_PROBES: usize = 48;
const MAX_QUANT_CONFIG: u64 = 4096;

/// A small per-layer config tensor to read: (start, end) in the data section.
type Probe = (u64, u64);

fn parse_safetensors(
    json: &[u8],
    data_len: u64,
) -> Result<(Header, Vec<Probe>, Option<serde_json::Value>), HeaderError> {
    let map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(json)
        .map_err(|e| HeaderError::Malformed(format!("header json: {e}")))?;
    let mut tensors = BTreeMap::new();
    let mut probes = Vec::new();
    let mut metadata = None;
    for (name, v) in map {
        if name == "__metadata__" {
            metadata = Some(v);
            continue;
        }
        let dtype = v
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| HeaderError::Malformed(format!("{name}: no dtype")))?;
        let shape: Vec<u64> = v
            .get("shape")
            .and_then(|s| s.as_array())
            .and_then(|a| a.iter().map(|d| d.as_u64()).collect())
            .ok_or_else(|| HeaderError::Malformed(format!("{name}: bad shape")))?;
        let offsets = v.get("data_offsets");
        let start = offsets.and_then(|o| o.get(0)).and_then(|e| e.as_u64());
        let end = offsets.and_then(|o| o.get(1)).and_then(|e| e.as_u64());
        if end.is_some_and(|e| e > data_len) {
            return Err(HeaderError::Truncated(format!(
                "{name} ends past the end of the file"
            )));
        }
        if let (true, Some(s), Some(e)) = (name.ends_with(".comfy_quant"), start, end)
            && s < e
            && e - s <= MAX_QUANT_CONFIG
        {
            probes.push((s, e));
        }
        tensors.insert(
            name,
            TensorMeta {
                dtype: normalise_safetensors_dtype(dtype),
                shape,
            },
        );
    }
    Ok((
        Header {
            tensors,
            gguf: None,
            quant: None,
        },
        probes,
        metadata,
    ))
}

/// The format a `comfy_quant` JSON names, as a badge: `int8_convrot`, `int8`, `fp8_scaled`, `w4a8`, `nvfp4`, ….
fn config_badge(cfg: &serde_json::Value) -> Option<String> {
    let name = cfg.get("format")?.as_str()?.to_ascii_lowercase();
    let convrot = cfg
        .get("convrot")
        .and_then(|c| c.as_bool())
        .unwrap_or(false);
    Some(match name.as_str() {
        "int8_convrot" => "int8_convrot".into(),
        "int8" | "int8_tensorwise" | "int8_rowwise" if convrot => "int8_convrot".into(),
        "int8" | "int8_tensorwise" | "int8_rowwise" => "int8".into(),
        "float8_e4m3fn" | "float8_e5m2" | "fp8_e4m3fn" | "fp8_e5m2" | "fp8" | "fp8_scaled" => {
            "fp8_scaled".into()
        }
        n if n.contains("a8") => n.strip_prefix("asym_").unwrap_or(n).to_owned(),
        other => other.to_owned(),
    })
}

/// Counts of badges joined most-frequent first (`nvfp4+fp8_scaled`).
fn join_badges(counts: BTreeMap<String, u32>) -> Option<String> {
    let mut v: Vec<_> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    (!v.is_empty()).then(|| v.into_iter().map(|(k, _)| k).collect::<Vec<_>>().join("+"))
}

/// Which quantisation format a safetensors file holds, from (in order) its per-layer `comfy_quant` configs (a few
/// small reads, spread over the file), the `_quantization_metadata` header entry, the legacy `scaled_fp8` marker,
/// and finally the scale tensors' names. `None` for a plain float file.
fn quant_badge(
    f: &mut File,
    data_start: u64,
    h: &Header,
    probes: &[Probe],
    metadata: Option<&serde_json::Value>,
) -> Option<String> {
    let mut counts: BTreeMap<String, u32> = BTreeMap::new();
    let step = probes.len().div_ceil(MAX_QUANT_PROBES).max(1);
    for &(s, e) in probes.iter().step_by(step) {
        let mut buf = vec![0u8; (e - s) as usize];
        if f.seek(SeekFrom::Start(data_start + s)).is_err() || f.read_exact(&mut buf).is_err() {
            break;
        }
        let text = String::from_utf8_lossy(&buf);
        if let Some(b) = serde_json::from_str::<serde_json::Value>(text.trim_matches(['\0', ' ']))
            .ok()
            .and_then(|c| config_badge(&c))
        {
            *counts.entry(b).or_default() += 1;
        }
    }
    if let Some(b) = join_badges(counts) {
        return Some(b);
    }
    let layers = metadata
        .and_then(|m| m.get("_quantization_metadata"))
        .and_then(|q| match q {
            serde_json::Value::String(s) => serde_json::from_str::<serde_json::Value>(s).ok(),
            other => Some(other.clone()),
        })
        .and_then(|q| q.get("layers").cloned());
    let mut counts: BTreeMap<String, u32> = BTreeMap::new();
    if let Some(serde_json::Value::Object(layers)) = layers {
        for cfg in layers.values().take(4096) {
            if let Some(b) = config_badge(cfg) {
                *counts.entry(b).or_default() += 1;
            }
        }
    }
    if let Some(b) = join_badges(counts) {
        return Some(b);
    }
    if h.tensors.contains_key("scaled_fp8") {
        return Some("fp8_scaled".into());
    }
    let has = |suffix: &str| h.tensors.keys().any(|k| k.ends_with(suffix));
    match h.dominant_tensor_dtype()?.as_str() {
        "uint8" if has(".weight_scale_2") => Some("nvfp4".into()),
        "int8" if has(".weight_scale") => Some("int8".into()),
        "fp8_e4m3fn" | "fp8_e5m2" if has(".weight_scale") || has(".scale_weight") => {
            Some("fp8_scaled".into())
        }
        _ => None,
    }
}

/// Contract dtype names: `fp16`, `bf16`, `fp8_e4m3fn`, …
fn normalise_safetensors_dtype(raw: &str) -> String {
    match raw {
        "F64" => "fp64",
        "F32" => "fp32",
        "F16" => "fp16",
        "BF16" => "bf16",
        "F8_E4M3" => "fp8_e4m3fn",
        "F8_E5M2" => "fp8_e5m2",
        "I8" => "int8",
        "U8" => "uint8",
        other => return other.to_ascii_lowercase(),
    }
    .to_owned()
}

/// Read only the header of a GGUF file (versions 2 and 3).
pub(crate) fn read_gguf_header(path: &Path) -> Result<Header, HeaderError> {
    let file_len = std::fs::metadata(path)?.len();
    gguf_header(File::open(path)?, file_len)
}

fn gguf_header<F: Read + Seek>(file: F, file_len: u64) -> Result<Header, HeaderError> {
    let mut r = Gguf {
        r: BufReader::with_capacity(1 << 16, file),
        file_len,
    };
    let mut magic = [0u8; 4];
    r.r.read_exact(&mut magic)
        .map_err(|_| HeaderError::Malformed("shorter than 4 bytes".into()))?;
    if &magic != b"GGUF" {
        return Err(HeaderError::Malformed("missing GGUF magic".into()));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(HeaderError::Malformed(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let tensor_count = r.u64()?;
    let entry_count = r.u64()?;
    if tensor_count > MAX_GGUF_TENSORS || entry_count > MAX_GGUF_ENTRIES {
        return Err(HeaderError::Malformed(format!(
            "implausible counts ({tensor_count} tensors, {entry_count} entries)"
        )));
    }
    let mut info = GgufInfo {
        version,
        ..GgufInfo::default()
    };
    for _ in 0..entry_count {
        let key = r.string()?;
        let ty = r.u32()?;
        match (key.as_str(), ty) {
            ("general.architecture", 8) => info.architecture = Some(r.string()?),
            ("general.file_type", 4) => info.file_type = Some(r.u32()?),
            ("general.name", 8) => info.name = Some(r.string()?),
            _ => r.skip_value(ty, 0)?,
        }
    }
    let mut tensors = BTreeMap::new();
    for _ in 0..tensor_count {
        let name = r.string()?;
        let dims = r.u32()?;
        if dims > MAX_GGUF_DIMS {
            return Err(HeaderError::Malformed(format!("{name}: {dims} dimensions")));
        }
        let mut shape = (0..dims).map(|_| r.u64()).collect::<Result<Vec<_>, _>>()?;
        shape.reverse();
        let ty = r.u32()?;
        let offset = r.u64()?;
        if offset > file_len {
            return Err(HeaderError::Truncated(format!(
                "{name} starts past the end of the file"
            )));
        }
        tensors.insert(
            name,
            TensorMeta {
                dtype: gguf_type_name(ty),
                shape,
            },
        );
    }
    Ok(Header {
        tensors,
        gguf: Some(info),
        quant: None,
    })
}

struct Gguf<F> {
    r: BufReader<F>,
    file_len: u64,
}

impl<F: Read + Seek> Gguf<F> {
    fn u32(&mut self) -> Result<u32, HeaderError> {
        let mut b = [0u8; 4];
        self.read(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64, HeaderError> {
        let mut b = [0u8; 8];
        self.read(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn read(&mut self, buf: &mut [u8]) -> Result<(), HeaderError> {
        self.r.read_exact(buf).map_err(|e| match e.kind() {
            std::io::ErrorKind::UnexpectedEof => HeaderError::Truncated("header ends early".into()),
            _ => HeaderError::Io(e),
        })
    }
    fn string(&mut self) -> Result<String, HeaderError> {
        let len = self.u64()?;
        if len > MAX_GGUF_STRING {
            return Err(HeaderError::Malformed(format!("string of {len} bytes")));
        }
        let mut b = vec![0u8; len as usize];
        self.read(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn skip(&mut self, n: u64) -> Result<(), HeaderError> {
        if n > self.file_len {
            return Err(HeaderError::Truncated(
                "value is longer than the file".into(),
            ));
        }
        // Keeps what is buffered: a plain seek throws it away, and a word list is thousands of small skips.
        self.r.seek_relative(n as i64)?;
        Ok(())
    }
    /// Skips a metadata value of GGUF type `ty`. Arrays (tokenizer vocabularies) are skipped without
    /// being materialised.
    fn skip_value(&mut self, ty: u32, depth: u8) -> Result<(), HeaderError> {
        if depth > 2 {
            return Err(HeaderError::Malformed("nested arrays".into()));
        }
        match ty {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4..=6 => self.skip(4),
            10..=12 => self.skip(8),
            8 => {
                let len = self.u64()?;
                self.skip(len)
            }
            9 => {
                let elem = self.u32()?;
                let len = self.u64()?;
                match fixed_size(elem) {
                    Some(size) => self.skip(
                        len.checked_mul(size)
                            .ok_or_else(|| HeaderError::Malformed("array size".into()))?,
                    ),
                    None if len <= MAX_GGUF_ENTRIES * 16 => {
                        (0..len).try_for_each(|_| self.skip_value(elem, depth + 1))
                    }
                    None => Err(HeaderError::Malformed(format!("array of {len} elements"))),
                }
            }
            other => Err(HeaderError::Malformed(format!(
                "unknown metadata type {other}"
            ))),
        }
    }
}

fn fixed_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// ggml tensor type ids.
fn gguf_type_name(ty: u32) -> String {
    match ty {
        0 => "fp32",
        1 => "fp16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "int8",
        25 => "int16",
        26 => "int32",
        27 => "int64",
        28 => "fp64",
        29 => "IQ1_M",
        30 => "bf16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "NVFP4",
        other => return format!("ggml_{other}"),
    }
    .to_owned()
}

/// llama.cpp `LLAMA_FTYPE` names for `general.file_type`.
fn gguf_file_type_name(ft: u32) -> Option<&'static str> {
    Some(match ft {
        0 => "fp32",
        1 => "fp16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "bf16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        39 => "NVFP4",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, io::Cursor, rc::Rc};

    struct Counted(Cursor<Vec<u8>>, Rc<Cell<usize>>);

    impl Read for Counted {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.read(buf)?;
            self.1.set(self.1.get() + n);
            Ok(n)
        }
    }

    impl Seek for Counted {
        fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
            self.0.seek(to)
        }
    }

    /// A language model's file has a list of some 300,000 words in its header: skipping it reads it once.
    #[test]
    fn a_word_list_is_read_once() {
        const WORDS: u64 = 100_000;
        let mut gguf = b"GGUF".to_vec();
        gguf.extend(3u32.to_le_bytes());
        gguf.extend(0u64.to_le_bytes());
        gguf.extend(1u64.to_le_bytes());
        let text = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        text(&mut gguf, "tokenizer.ggml.tokens");
        gguf.extend(9u32.to_le_bytes());
        gguf.extend(8u32.to_le_bytes());
        gguf.extend(WORDS.to_le_bytes());
        for n in 0..WORDS {
            text(&mut gguf, &format!("word{n}"));
        }
        let (len, read) = (gguf.len(), Rc::new(Cell::new(0)));
        gguf_header(Counted(Cursor::new(gguf), read.clone()), len as u64).unwrap();
        assert!(
            read.get() < len + (2 << 16),
            "{} bytes for a header of {len}",
            read.get()
        );
    }
}
