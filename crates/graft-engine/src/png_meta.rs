//! PNG metadata: reading the `graft.manifest` / `graft.graph` iTXt chunks (drop-to-restore,
//! `graft graph from-png`) and embedding them into PNG outputs (the finished run manifest, at job end).

use crate::manifest::{PNG_KEY_GRAPH, PNG_KEY_MANIFEST};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
};

/// Refuse to decode images larger than this many bytes of pixels (a hostile file).
const MAX_PIXELS_BYTES: usize = 1 << 30;

fn err(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

/// The header and every chunk's metadata, read to the end of the file (text chunks may follow the pixels).
fn decode(path: &Path) -> io::Result<png::Info<'static>> {
    let mut dec = png::Decoder::new(BufReader::new(File::open(path)?));
    dec.set_transformations(png::Transformations::IDENTITY);
    let mut reader = dec.read_info().map_err(err)?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| err("image too large"))?;
    if size > MAX_PIXELS_BYTES {
        return Err(err("image too large"));
    }
    let mut pixels = vec![0u8; size];
    let frame = reader.next_frame(&mut pixels).map_err(err)?;
    pixels.truncate(frame.buffer_size());
    reader.finish().map_err(err)?;
    Ok(reader.info().clone())
}

/// Every text chunk of a PNG (tEXt, zTXt and iTXt; compressed text is inflated), by keyword.
pub fn read_text_chunks(path: &Path) -> io::Result<BTreeMap<String, String>> {
    let d = decode(path)?;
    let mut out = BTreeMap::new();
    for t in &d.uncompressed_latin1_text {
        out.insert(t.keyword.clone(), t.text.clone());
    }
    for t in &d.compressed_latin1_text {
        out.insert(t.keyword.clone(), t.get_text().map_err(err)?);
    }
    for t in &d.utf8_text {
        out.insert(t.keyword.clone(), t.get_text().map_err(err)?);
    }
    Ok(out)
}

/// Read `graft.graph` from a PNG (drop-to-restore, `graft graph from-png`).
pub fn graph_from_png(path: &Path) -> io::Result<Option<String>> {
    let mut chunks = read_text_chunks(path)?;
    Ok(chunks.remove(PNG_KEY_GRAPH))
}

/// Read `graft.manifest` from a PNG.
pub fn manifest_from_png(path: &Path) -> io::Result<Option<String>> {
    let mut chunks = read_text_chunks(path)?;
    Ok(chunks.remove(PNG_KEY_MANIFEST))
}

/// Whether a run's manifest is in the PNG: only the chunks before the pixels are looked at, where [`embed`] puts it.
pub(crate) fn carries_manifest(path: &Path) -> bool {
    let png = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    png && manifest_before_pixels(path).unwrap_or(false)
}

fn manifest_before_pixels(path: &Path) -> io::Result<bool> {
    let mut file = BufReader::new(File::open(path)?);
    let mut start = [0u8; 8];
    file.read_exact(&mut start)?;
    if start != *SIGNATURE {
        return Ok(false);
    }
    loop {
        let mut head = [0u8; 8];
        file.read_exact(&mut head)?;
        let length = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
        let kind = &head[4..];
        if kind == b"IDAT" || kind == b"IEND" {
            return Ok(false);
        }
        let mut name = vec![0u8; (length as usize).min(PNG_KEY_MANIFEST.len() + 1)];
        file.read_exact(&mut name)?;
        if text_keyword(kind, &name) == Some(PNG_KEY_MANIFEST.as_bytes()) {
            return Ok(true);
        }
        file.seek_relative(i64::from(length) - name.len() as i64 + 4)?;
    }
}

/// Width and height from the PNG header.
pub fn dimensions(path: &Path) -> Option<(u32, u32)> {
    let dec = png::Decoder::new(BufReader::new(File::open(path).ok()?));
    let reader = dec.read_info().ok()?;
    let info = reader.info();
    Some((info.width, info.height))
}

/// PNG file signature.
const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// The keyword of a tEXt, zTXt or iTXt chunk (the bytes before the first NUL), or None for any other chunk.
fn text_keyword<'a>(kind: &[u8], data: &'a [u8]) -> Option<&'a [u8]> {
    matches!(kind, b"tEXt" | b"zTXt" | b"iTXt")
        .then(|| data.split(|b| *b == 0).next().unwrap_or(data))
}

/// Add compressed iTXt chunks to a PNG without decoding it: every chunk is copied as it is (pixels,
/// tEXt "parameters", pHYs, iCCP, eXIf, unknown chunks), text chunks with the same keywords are dropped
/// and the new chunks go before the first IDAT. A PNG that carries a C2PA manifest (caBX chunk) is left
/// unchanged, since any byte added after signing breaks its hash; Save Image wrote the graph and the
/// manifest into it before signing.
pub fn embed(path: &Path, entries: &[(&str, &str)]) -> io::Result<()> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < SIGNATURE.len() || &bytes[..8] != SIGNATURE {
        return Err(err("not a PNG file"));
    }
    let mut chunks = Vec::new();
    let mut pos = 8;
    while pos < bytes.len() {
        let head = bytes
            .get(pos..pos + 8)
            .ok_or_else(|| err("truncated PNG chunk"))?;
        let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let end = pos
            .checked_add(12 + len)
            .filter(|e| *e <= bytes.len())
            .ok_or_else(|| err("truncated PNG chunk"))?;
        chunks.push((
            &bytes[pos + 4..pos + 8],
            &bytes[pos + 8..pos + 8 + len],
            &bytes[pos..end],
        ));
        pos = end;
        if &head[4..8] == b"IEND" {
            break;
        }
    }
    if chunks.iter().any(|(kind, _, _)| *kind == b"caBX") {
        return Ok(());
    }
    let mut added = Vec::new();
    for (k, v) in entries {
        let mut chunk = png::text_metadata::ITXtChunk::new(*k, *v);
        chunk.compress_text().map_err(err)?;
        png::text_metadata::EncodableTextChunk::encode(&chunk, &mut added).map_err(err)?;
    }
    let mut out = Vec::with_capacity(bytes.len() + added.len());
    out.extend_from_slice(SIGNATURE);
    let mut inserted = false;
    for (kind, data, raw) in chunks {
        if text_keyword(kind, data)
            .is_some_and(|kw| entries.iter().any(|(k, _)| k.as_bytes() == kw))
        {
            continue;
        }
        if !inserted && (kind == b"IDAT" || kind == b"IEND") {
            out.extend_from_slice(&added);
            inserted = true;
        }
        out.extend_from_slice(raw);
    }
    if !inserted {
        return Err(err("PNG has no image data"));
    }
    graft_types::fs_util::write_atomic(path, &out)
}
