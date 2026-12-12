//! PNG metadata: reading the `graft.manifest` / `graft.graph` iTXt chunks (drop-to-restore,
//! `graft graph from-png`) and embedding them into PNG outputs (the finished run manifest, at job end).

use crate::manifest::{PNG_KEY_GRAPH, PNG_KEY_MANIFEST};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader},
    path::Path,
};

/// Refuse to decode images larger than this many bytes of pixels (a hostile file).
const MAX_PIXELS_BYTES: usize = 1 << 30;

fn err(e: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

struct Decoded {
    info: png::Info<'static>,
    pixels: Vec<u8>,
}

fn decode(path: &Path) -> io::Result<Decoded> {
    let mut dec = png::Decoder::new(BufReader::new(File::open(path)?));
    dec.set_transformations(png::Transformations::IDENTITY);
    let mut reader = dec.read_info().map_err(err)?;
    let size = reader.output_buffer_size().ok_or_else(|| err("image too large"))?;
    if size > MAX_PIXELS_BYTES {
        return Err(err("image too large"));
    }
    let mut pixels = vec![0u8; size];
    let frame = reader.next_frame(&mut pixels).map_err(err)?;
    pixels.truncate(frame.buffer_size());
    reader.finish().map_err(err)?;
    Ok(Decoded { info: reader.info().clone(), pixels })
}

/// Every text chunk of a PNG (tEXt, zTXt and iTXt; compressed text is inflated), by keyword.
pub fn read_text_chunks(path: &Path) -> io::Result<BTreeMap<String, String>> {
    let d = decode(path)?;
    let mut out = BTreeMap::new();
    for t in &d.info.uncompressed_latin1_text {
        out.insert(t.keyword.clone(), t.text.clone());
    }
    for t in &d.info.compressed_latin1_text {
        out.insert(t.keyword.clone(), t.get_text().map_err(err)?);
    }
    for t in &d.info.utf8_text {
        out.insert(t.keyword.clone(), t.get_text().map_err(err)?);
    }
    Ok(out)
}

/// The key a PNG made before the rename holds the same text under.
fn legacy_key(key: &str) -> Option<String> {
    graft_types::legacy::old_dotted(key)
}

/// Read `graft.graph` from a PNG (drop-to-restore, `graft graph from-png`).
pub fn graph_from_png(path: &Path) -> io::Result<Option<String>> {
    let mut chunks = read_text_chunks(path)?;
    Ok(chunks.remove(PNG_KEY_GRAPH).or_else(|| legacy_key(PNG_KEY_GRAPH).and_then(|k| chunks.remove(&k))))
}

/// Read `graft.manifest` from a PNG.
pub fn manifest_from_png(path: &Path) -> io::Result<Option<String>> {
    let mut chunks = read_text_chunks(path)?;
    Ok(chunks.remove(PNG_KEY_MANIFEST).or_else(|| legacy_key(PNG_KEY_MANIFEST).and_then(|k| chunks.remove(&k))))
}

/// Width and height from the PNG header.
pub fn dimensions(path: &Path) -> Option<(u32, u32)> {
    let dec = png::Decoder::new(BufReader::new(File::open(path).ok()?));
    let reader = dec.read_info().ok()?;
    let info = reader.info();
    Some((info.width, info.height))
}

/// Rewrite a PNG with compressed iTXt chunks added (pixels unchanged). Existing chunks with the same
/// keywords are replaced; other text chunks are kept.
pub fn embed(path: &Path, entries: &[(&str, &str)]) -> io::Result<()> {
    let d = decode(path)?;
    let mut keep = BTreeMap::new();
    for t in &d.info.utf8_text {
        if !entries.iter().any(|(k, _)| *k == t.keyword) {
            keep.insert(t.keyword.clone(), t.get_text().map_err(err)?);
        }
    }
    let tmp = path.with_extension("png.tmp");
    {
        let file = io::BufWriter::new(File::create(&tmp)?);
        let mut enc = png::Encoder::new(file, d.info.width, d.info.height);
        enc.set_color(d.info.color_type);
        enc.set_depth(d.info.bit_depth);
        if let Some(p) = &d.info.palette {
            enc.set_palette(p.to_vec());
        }
        if let Some(t) = &d.info.trns {
            enc.set_trns(t.to_vec());
        }
        let mut w = enc.write_header().map_err(err)?;
        for (k, v) in keep.iter().map(|(k, v)| (k.as_str(), v.as_str())).chain(entries.iter().copied()) {
            let mut chunk = png::text_metadata::ITXtChunk::new(k, v);
            chunk.compress_text().map_err(err)?;
            w.write_text_chunk(&chunk).map_err(err)?;
        }
        w.write_image_data(&d.pixels).map_err(err)?;
        w.finish().map_err(err)?;
    }
    std::fs::rename(&tmp, path)
}
