//! PNG metadata without decoding pixels: a chunk scanner that reads the header, the two iTXt
//! chunks an output carries (`graft.manifest`, `graft.graph`, [graph-format §5]) and the text chunks
//! other tools write (A1111/Forge `parameters`, ComfyUI `workflow` and `prompt`, as tEXt, zTXt or
//! iTXt). Dropped files are untrusted, so the file size, every chunk length and the inflated text are
//! bounded.
//!
//! The writer is used by the dev sample tool and the mask painter, never by the engine (the engine
//! writes its own outputs).

use graft_engine::{PNG_KEY_GRAPH, PNG_KEY_MANIFEST};
use std::{
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

/// Larger files are refused (an output PNG of a few thousand pixels is well below this).
pub const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
/// Largest inflated text chunk read; a manifest with a large graph stays far below it.
const MAX_TEXT_BYTES: u64 = 32 * 1024 * 1024;
/// Largest side the viewer decodes (the decoded RGBA must fit in memory twice).
pub const MAX_SIDE: u32 = 16_384;

const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

#[derive(Clone, Debug, Default)]
pub struct PngMeta {
    pub width: u32,
    pub height: u32,
    pub has_alpha: bool,
    /// The `graft.manifest` text, when present.
    pub manifest: Option<String>,
    /// The `graft.graph` text, when present.
    pub graph: Option<String>,
    /// The A1111/Forge/Civitai `parameters` text, when present.
    pub parameters: Option<String>,
    /// ComfyUI's `workflow` (UI format) and `prompt` (API format) JSON, when present.
    pub comfy_workflow: Option<String>,
    pub comfy_prompt: Option<String>,
}

impl PngMeta {
    fn set(&mut self, keyword: &str, text: String) {
        match keyword {
            PNG_KEY_MANIFEST => self.manifest = Some(text),
            PNG_KEY_GRAPH => self.graph = Some(text),
            "parameters" => self.parameters = Some(text),
            "workflow" => self.comfy_workflow = Some(text),
            "prompt" => self.comfy_prompt = Some(text),
            _ => {}
        }
    }
}

fn bad(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_owned())
}

/// Read the header and the Graft text chunks of the PNG at `path`.
pub fn read_png_meta(path: &Path) -> io::Result<PngMeta> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    if length > MAX_FILE_BYTES {
        return Err(bad("file is larger than the viewer accepts"));
    }
    read_png_meta_from(BufReader::new(file))
}

/// The same from PNG bytes (a pasted image).
pub fn read_png_meta_bytes(bytes: &[u8]) -> io::Result<PngMeta> {
    read_png_meta_from(io::Cursor::new(bytes))
}

fn read_png_meta_from(mut reader: impl Read + Seek) -> io::Result<PngMeta> {
    let mut signature = [0u8; 8];
    reader.read_exact(&mut signature)?;
    if signature != SIGNATURE {
        return Err(bad("not a PNG file"));
    }
    let mut meta = PngMeta::default();
    let mut saw_header = false;
    loop {
        let mut head = [0u8; 8];
        if reader.read_exact(&mut head).is_err() {
            break;
        }
        let size = u64::from(u32::from_be_bytes([head[0], head[1], head[2], head[3]]));
        let kind = [head[4], head[5], head[6], head[7]];
        match &kind {
            b"IHDR" if size == 13 => {
                let mut ihdr = [0u8; 13];
                reader.read_exact(&mut ihdr)?;
                meta.width = u32::from_be_bytes([ihdr[0], ihdr[1], ihdr[2], ihdr[3]]);
                meta.height = u32::from_be_bytes([ihdr[4], ihdr[5], ihdr[6], ihdr[7]]);
                meta.has_alpha = matches!(ihdr[9], 4 | 6);
                saw_header = true;
                reader.seek(SeekFrom::Current(4))?;
            }
            b"iTXt" if size <= MAX_TEXT_BYTES => {
                let mut body = vec![0u8; size as usize];
                reader.read_exact(&mut body)?;
                reader.seek(SeekFrom::Current(4))?;
                if let Some((keyword, text)) = parse_itxt(&body)? {
                    meta.set(&keyword, text);
                }
            }
            b"tEXt" | b"zTXt" if size <= MAX_TEXT_BYTES => {
                let mut body = vec![0u8; size as usize];
                reader.read_exact(&mut body)?;
                reader.seek(SeekFrom::Current(4))?;
                // A foreign text chunk that cannot be read is skipped, never an error for the file.
                if let Some((keyword, text)) = parse_latin1_text(&body, kind == *b"zTXt") {
                    meta.set(&keyword, text);
                }
            }
            b"IEND" => break,
            _ => {
                if size > u64::from(u32::MAX) {
                    return Err(bad("chunk too large"));
                }
                reader.seek(SeekFrom::Current(size as i64 + 4))?;
            }
        }
        if !saw_header {
            return Err(bad("PNG header chunk missing"));
        }
    }
    if !saw_header {
        return Err(bad("PNG header chunk missing"));
    }
    Ok(meta)
}

/// tEXt `keyword\0 text` or zTXt `keyword\0 method deflated-text`, Latin-1 (UTF-8 when it decodes,
/// as several tools write UTF-8 into tEXt). Only the keywords [`PngMeta::set`] keeps are read.
fn parse_latin1_text(body: &[u8], compressed: bool) -> Option<(String, String)> {
    let end = body.iter().position(|b| *b == 0)?;
    let keyword = String::from_utf8_lossy(&body[..end]).into_owned();
    if !matches!(keyword.as_str(), "parameters" | "workflow" | "prompt") {
        return None;
    }
    let rest = &body[end + 1..];
    let bytes = if compressed {
        let [0, payload @ ..] = rest else { return None };
        let mut out = Vec::new();
        flate2::read::ZlibDecoder::new(payload)
            .take(MAX_TEXT_BYTES + 1)
            .read_to_end(&mut out)
            .ok()?;
        if out.len() as u64 > MAX_TEXT_BYTES {
            return None;
        }
        out
    } else {
        rest.to_vec()
    };
    let text = String::from_utf8(bytes)
        .unwrap_or_else(|e| e.into_bytes().iter().map(|b| char::from(*b)).collect());
    Some((keyword, text))
}

/// `keyword\0 flag method language\0 translated\0 text`, the text inflated when flagged.
fn parse_itxt(body: &[u8]) -> io::Result<Option<(String, String)>> {
    let Some(end) = body.iter().position(|b| *b == 0) else {
        return Ok(None);
    };
    let keyword = String::from_utf8_lossy(&body[..end]).into_owned();
    let rest = &body[end + 1..];
    let [flag, method, rest @ ..] = rest else {
        return Ok(None);
    };
    let Some(lang_end) = rest.iter().position(|b| *b == 0) else {
        return Ok(None);
    };
    let rest = &rest[lang_end + 1..];
    let Some(translated_end) = rest.iter().position(|b| *b == 0) else {
        return Ok(None);
    };
    let payload = &rest[translated_end + 1..];
    let bytes = if *flag == 1 {
        if *method != 0 {
            return Err(bad("unknown iTXt compression method"));
        }
        let mut out = Vec::new();
        flate2::read::ZlibDecoder::new(payload)
            .take(MAX_TEXT_BYTES + 1)
            .read_to_end(&mut out)?;
        if out.len() as u64 > MAX_TEXT_BYTES {
            return Err(bad("embedded text is larger than the viewer accepts"));
        }
        out
    } else {
        payload.to_vec()
    };
    let text = String::from_utf8(bytes).map_err(|_| bad("embedded text is not UTF-8"))?;
    Ok(Some((keyword, text)))
}

/// Write an 8-bit PNG with the two compressed iTXt chunks (the engine's output layout). Used by
/// the dev sample tool.
#[cfg(feature = "dev")]
pub fn write_png_with_meta(
    path: &Path,
    (width, height): (u32, u32),
    color: png::ColorType,
    pixels: &[u8],
    manifest: &str,
    graph: &str,
) -> io::Result<()> {
    let to_io = |e: png::EncodingError| io::Error::other(e.to_string());
    let mut encoder = png::Encoder::new(io::BufWriter::new(File::create(path)?), width, height);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(to_io)?;
    for (key, text) in [(PNG_KEY_MANIFEST, manifest), (PNG_KEY_GRAPH, graph)] {
        let mut chunk = png::text_metadata::ITXtChunk::new(key, text);
        chunk.compress_text().map_err(to_io)?;
        writer.write_text_chunk(&chunk).map_err(to_io)?;
    }
    writer.write_image_data(pixels).map_err(to_io)?;
    writer.finish().map_err(to_io)?;
    Ok(())
}

/// Write a plain 8-bit grayscale PNG (the mask painter's output).
pub fn write_gray_png(path: &Path, (width, height): (u32, u32), pixels: &[u8]) -> io::Result<()> {
    let to_io = |e: png::EncodingError| io::Error::other(e.to_string());
    let mut encoder = png::Encoder::new(io::BufWriter::new(File::create(path)?), width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(to_io)?;
    writer.write_image_data(pixels).map_err(to_io)?;
    writer.finish().map_err(to_io)?;
    Ok(())
}
