//! Finding outputs and making their thumbnails (off the UI thread).

use gpui_kit::*;
use image::{Frame, RgbaImage, imageops};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

/// The gallery lists recent outputs, not a whole folder tree.
pub const LIMIT: usize = 400;
/// Longest side of a thumbnail in image pixels.
const THUMB_SIDE: u32 = 192;
/// Files larger than this get no thumbnail (still listed).
const MAX_DECODE_BYTES: u64 = 256 << 20;
/// Checkerboard cell, in thumbnail pixels (the greys are the viewer's checker tokens).
const CHECK: u32 = 8;
/// The manifest written next to every output file.
pub const SIDECAR_SUFFIX: &str = ".graft-manifest.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    Video,
    Audio,
}

impl Kind {
    pub fn of(path: &Path) -> Option<Kind> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff" => Kind::Image,
            "mp4" | "webm" | "mov" | "mkv" | "avi" => Kind::Video,
            "wav" | "mp3" | "flac" | "ogg" | "m4a" => Kind::Audio,
            _ => return None,
        })
    }
}

#[derive(Clone)]
pub struct Entry {
    pub id: u64,
    pub path: PathBuf,
    pub name: String,
    /// Lower-case name, for the search.
    pub key: String,
    pub kind: Kind,
    pub bytes: u64,
    pub modified: Option<SystemTime>,
    pub size: Option<(u32, u32)>,
    pub has_alpha: bool,
    pub thumb: Option<Arc<RenderImage>>,
    /// Why there is no thumbnail, when an image could not be read.
    pub problem: Option<String>,
}

pub fn sidecar_of(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(SIDECAR_SUFFIX);
    PathBuf::from(name)
}

/// The media files directly in `dir`, newest first.
pub fn scan(dir: &Path) -> Vec<PathBuf> {
    let Ok(read) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<(SystemTime, PathBuf)> = read
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| Kind::of(p).is_some())
        .filter_map(|p| Some((fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    found.into_iter().take(LIMIT).map(|(_, p)| p).collect()
}

/// The gallery entry for `path`: its metadata and, for an image, a thumbnail.
pub fn load(id: u64, path: PathBuf) -> Option<Entry> {
    let kind = Kind::of(&path)?;
    let meta = fs::metadata(&path).ok()?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut entry = Entry {
        id,
        key: name.to_lowercase(),
        name,
        kind,
        bytes: meta.len(),
        modified: meta.modified().ok(),
        size: None,
        has_alpha: false,
        thumb: None,
        problem: None,
        path,
    };
    if kind == Kind::Image {
        match thumbnail(&entry.path, entry.bytes) {
            Ok((size, has_alpha, thumb)) => {
                entry.size = Some(size);
                entry.has_alpha = has_alpha;
                entry.thumb = Some(thumb);
            }
            Err(e) => entry.problem = Some(e),
        }
    }
    Some(entry)
}

fn thumbnail(path: &Path, bytes: u64) -> Result<((u32, u32), bool, Arc<RenderImage>), String> {
    if bytes > MAX_DECODE_BYTES {
        return Err("too large for a thumbnail".into());
    }
    let mut reader = image::ImageReader::open(path).map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(1 << 30);
    reader.limits(limits);
    let image = reader
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .decode()
        .map_err(|e| e.to_string())?;
    let (w, h) = (image.width(), image.height());
    let scale = (THUMB_SIDE as f32 / w.max(h).max(1) as f32).min(1.0);
    let small = imageops::thumbnail(
        &image.into_rgba8(),
        ((w as f32 * scale) as u32).max(1),
        ((h as f32 * scale) as u32).max(1),
    );
    let has_alpha = small.pixels().any(|p| p.0[3] < 255);
    let shown = if has_alpha {
        over_checkerboard(&small)
    } else {
        small
    };
    Ok(((w, h), has_alpha, render_image(shown)))
}

/// The pixels composited over a grey checkerboard, so transparent parts read as transparent.
pub fn over_checkerboard(rgba: &RgbaImage) -> RgbaImage {
    let grey = |role| {
        let c = graft_tokens::color(role);
        [c.r, c.g, c.b].map(|v| (v * 255.0).round() as u32)
    };
    let (light, dark) = (
        grey(graft_tokens::ColorRole::ViewerCheckerLight),
        grey(graft_tokens::ColorRole::ViewerCheckerDark),
    );
    let mut out = rgba.clone();
    for (x, y, p) in out.enumerate_pixels_mut() {
        let back = if ((x / CHECK) + (y / CHECK)) % 2 == 0 {
            light
        } else {
            dark
        };
        let a = p.0[3] as u32;
        for c in 0..3 {
            p.0[c] = ((p.0[c] as u32 * a + back[c] * (255 - a) + 127) / 255) as u8;
        }
        p.0[3] = 255;
    }
    out
}

/// RGBA pixels to a GPUI image (BGRA in memory).
fn render_image(mut rgba: RgbaImage) -> Arc<RenderImage> {
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    Arc::new(RenderImage::new(vec![Frame::new(rgba)]))
}
