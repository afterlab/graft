//! One output in the gallery: its file, what the engine said about it (an `OutputRecord`) or what the
//! file itself says (sidecar manifest, embedded manifest and graph), and a small thumbnail. Full
//! pixels are decoded on demand for the two selected outputs only, so a long gallery stays cheap.

use gpui_kit::*;
use image::{Frame, RgbaImage, imageops};
use graft_engine::{OutputKind, OutputRecord, RunManifest};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use super::png_meta::{self, MAX_FILE_BYTES, MAX_SIDE, PngMeta};

/// Sidecar suffix next to every output file ([graph-format §5]).
pub const SIDECAR_SUFFIX: &str = ".graft-manifest.json";
/// Longest side of a gallery thumbnail, in image pixels (twice the largest display size).
const THUMB_SIDE: u32 = 256;
/// Directory scans stop here; the gallery is a recent-outputs list, not a file manager.
pub const SCAN_LIMIT: usize = 400;

pub type ItemId = u64;

#[derive(Clone)]
pub enum ManifestState {
    /// No sidecar and nothing embedded (a preview, a file from elsewhere).
    Missing,
    Loaded(Arc<RunManifest>),
    /// A manifest exists but cannot be read; the reason is shown instead of the diff.
    Invalid(String),
}

#[derive(Clone)]
pub struct OutputItem {
    pub id: ItemId,
    /// Gallery order (ascending); newer outputs get smaller numbers than everything before them.
    pub seq: i64,
    pub path: PathBuf,
    pub name: String,
    pub mime: String,
    pub bytes: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub has_alpha: bool,
    pub kind: OutputKind,
    /// The producer's file metadata (`null` when none) and the record's duration.
    pub meta: serde_json::Value,
    pub duration_ms: Option<u64>,
    /// The first lines of a text, JSON or value output.
    pub preview: Option<String>,
    pub job: Option<String>,
    pub node: Option<String>,
    pub port: Option<String>,
    pub index: u32,
    pub manifest: ManifestState,
    /// The graph that reproduces this output: `graft.graph` from the PNG, else the manifest's.
    pub graph: Option<Arc<str>>,
    pub thumb: Option<Arc<RenderImage>>,
    /// Why the pixels cannot be shown, when they cannot.
    pub problem: Option<String>,
}

impl OutputItem {
    /// PNG is the one image container the app draws itself; everything else opens with the system app.
    pub fn viewable(&self) -> bool {
        self.mime == "image/png" && self.problem.is_none()
    }

    /// Which viewer takes this output: the pixel viewer (PNG) or the media slot.
    pub fn media(&self) -> super::route::MediaKind {
        super::route::MediaKind::for_mime(&self.mime)
    }

    pub fn dims_label(&self) -> String {
        match (self.width, self.height) {
            (Some(w), Some(h)) => format!("{w}\u{d7}{h}"),
            _ => String::new(),
        }
    }

    /// How the person knows the node that made this output: its title in the run's graph, else its type's
    /// name (`Sampler` for `graft.core@1/Sampler`), else the id.
    pub fn node_title(&self, node: &str) -> String {
        let n = self.manifest().and_then(|m| m.graph.get("nodes")?.get(node).cloned());
        let titled = n.as_ref().and_then(|n| n.get("title")?.as_str().map(str::to_owned));
        let typed = || n.as_ref().and_then(|n| n.get("type")?.as_str()?.rsplit('/').next()?.split('@').next().map(str::to_owned));
        titled.or_else(typed).filter(|t| !t.is_empty()).unwrap_or_else(|| node.to_owned())
    }

    pub fn manifest(&self) -> Option<&Arc<RunManifest>> {
        match &self.manifest {
            ManifestState::Loaded(m) => Some(m),
            _ => None,
        }
    }
}

/// Decoded pixels of one output: what the canvas paints and what compare and the mask painter read.
pub struct Loaded {
    pub render: Arc<RenderImage>,
    pub rgba: Arc<RgbaImage>,
}

pub fn mime_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("mp4") => "video/mp4",
        Some("webm") => "video/webm",
        Some("txt") => "text/plain",
        Some("json") => "application/json",
        _ => "application/octet-stream",
    }
}

pub fn sidecar_of(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(SIDECAR_SUFFIX);
    PathBuf::from(name)
}

/// RGBA pixels to a GPUI image (BGRA in memory).
pub fn render_image(rgba: &RgbaImage) -> Arc<RenderImage> {
    let mut bgra = rgba.clone();
    for pixel in bgra.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    Arc::new(RenderImage::new(vec![Frame::new(bgra)]))
}

/// Decode a PNG with bounded dimensions and memory.
pub fn decode_rgba(path: &Path) -> Result<RgbaImage, String> {
    let length = fs::metadata(path).map_err(|e| e.to_string())?.len();
    if length > MAX_FILE_BYTES {
        return Err("file is larger than the viewer accepts".into());
    }
    let mut reader = image::ImageReader::open(path).map_err(|e| e.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(1 << 30);
    reader.limits(limits);
    let reader = reader.with_guessed_format().map_err(|e| e.to_string())?;
    reader.decode().map_err(|e| e.to_string()).map(|img| img.into_rgba8())
}

pub fn decode_loaded(path: &Path) -> Result<Loaded, String> {
    let rgba = decode_rgba(path)?;
    Ok(Loaded { render: render_image(&rgba), rgba: Arc::new(rgba) })
}

fn read_manifest(path: &Path, embedded: Option<&str>) -> ManifestState {
    let sidecar = sidecar_of(path);
    let text = match fs::read_to_string(&sidecar) {
        Ok(text) => Some((text, "sidecar")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => embedded.map(|t| (t.to_owned(), "embedded")),
        Err(e) => return ManifestState::Invalid(format!("sidecar manifest: {e}")),
    };
    match text {
        None => ManifestState::Missing,
        Some((text, origin)) => match serde_json::from_str::<RunManifest>(&text) {
            Ok(m) if m.format == "graft.manifest" => ManifestState::Loaded(Arc::new(m)),
            Ok(_) => ManifestState::Invalid(format!("{origin} manifest has another format tag")),
            Err(e) => ManifestState::Invalid(format!("{origin} manifest: {e}")),
        },
    }
}

/// Build the gallery entry for `path` (`record`: what the engine reported, when it did). Reads the file
/// and decodes a thumbnail; call it off the UI thread.
pub fn load_item(id: ItemId, path: PathBuf, record: Option<&OutputRecord>) -> OutputItem {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    // A record can carry the output port's wildcard type (`image/*`) rather than the file's own
    // type; the file name decides then.
    let mime = record.map(|r| r.mime.clone()).filter(|m| !m.contains('*') && !m.is_empty()).unwrap_or_else(|| mime_for(&path).to_owned());
    let bytes = record.map(|r| r.bytes).or_else(|| fs::metadata(&path).ok().map(|m| m.len())).unwrap_or(0);
    let mut item = OutputItem {
        id,
        seq: 0,
        name,
        mime,
        bytes,
        width: record.and_then(|r| r.width),
        height: record.and_then(|r| r.height),
        has_alpha: false,
        kind: record.map_or(OutputKind::Saved, |r| r.kind),
        meta: record.map_or(serde_json::Value::Null, |r| r.meta.clone()),
        duration_ms: record.and_then(|r| r.duration_ms),
        preview: None,
        job: record.map(|r| r.job.0.clone()),
        node: record.map(|r| r.node.clone()),
        port: record.map(|r| r.port.clone()),
        index: record.map_or(0, |r| r.index),
        manifest: ManifestState::Missing,
        graph: None,
        thumb: None,
        problem: None,
        path,
    };
    let mut meta = PngMeta::default();
    if item.mime == "image/png" {
        match png_meta::read_png_meta(&item.path) {
            Ok(m) => meta = m,
            Err(e) => item.problem = Some(e.to_string()),
        }
        if item.problem.is_none() {
            item.width = Some(meta.width);
            item.height = Some(meta.height);
            item.has_alpha = meta.has_alpha;
            match decode_rgba(&item.path) {
                Ok(rgba) => {
                    let (w, h) = rgba.dimensions();
                    let scale = (THUMB_SIDE as f32 / w.max(h) as f32).min(1.0);
                    let small = imageops::thumbnail(&rgba, ((w as f32 * scale) as u32).max(1), ((h as f32 * scale) as u32).max(1));
                    item.thumb = Some(render_image(&small));
                }
                Err(e) => item.problem = Some(e),
            }
        }
    }
    if item.media().readable() {
        item.preview = super::route::text_preview(&item.path);
    }
    item.manifest = read_manifest(&item.path, meta.manifest.as_deref());
    item.graph = meta.graph.map(Arc::from).or_else(|| item.manifest().and_then(|m| serde_json::to_string(&m.graph).ok()).map(Arc::from));
    item
}

/// The output files in `dir` (not below it), newest first: files that have a sidecar manifest plus
/// every PNG. Sidecars themselves and mask folders are skipped.
pub fn scan_dir(dir: &Path) -> Vec<PathBuf> {
    let Ok(read) = fs::read_dir(dir) else { return Vec::new() };
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = read
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            !name.ends_with(SIDECAR_SUFFIX) && (mime_for(p) == "image/png" || sidecar_of(p).exists())
        })
        .filter_map(|p| Some((fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    found.into_iter().take(SCAN_LIMIT).map(|(_, p)| p).collect()
}
