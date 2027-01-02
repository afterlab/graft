//! One output of the Outputs panel: its file, what the engine said about it (an `OutputRecord`) or what the
//! file itself says (sidecar manifest, embedded manifest and graph), and a small thumbnail. A file is listed by its
//! name alone; its thumbnail is made when its row is on screen, its details are read when it is selected, and full
//! pixels are decoded for the two selected outputs only, so a list of thousands stays cheap.

use gpui_kit::*;
use image::{Frame, RgbaImage, imageops};
use graft_core::OutputMark;
use graft_engine::records::{self, Records};
use graft_engine::{OutputRecord, RunManifest};
use graft_tokens as tk;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use super::png_meta::{self, MAX_FILE_BYTES, MAX_SIDE, PngMeta};
use super::route::MediaKind;
use super::thumbs::{self, Facts};

/// Sidecar suffix next to every output file ([graph-format §5]).
pub const SIDECAR_SUFFIX: &str = ".graft-manifest.json";
/// Longest side of a thumbnail, in image pixels (twice the usual display size).
const THUMB_SIDE: u32 = 256;

pub type ItemId = u64;

#[derive(Clone)]
pub enum ManifestState {
    /// Not read yet: the output is only listed.
    Unread,
    /// Nobody knows what made it: a file from elsewhere, or one that was changed since.
    Missing,
    Loaded(Arc<RunManifest>),
    /// A manifest exists but cannot be read; the reason is shown instead of the diff.
    Invalid(String),
}

/// The small picture of an output in the grid.
#[derive(Clone)]
pub enum Thumb {
    /// Not asked for: its row was not on screen yet.
    Unseen,
    Asked,
    Ready(Arc<RenderImage>),
    /// The file has none (a sound, a text, a broken file).
    Absent,
}

impl Thumb {
    pub fn image(&self) -> Option<&Arc<RenderImage>> {
        match self {
            Thumb::Ready(image) => Some(image),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct OutputItem {
    pub id: ItemId,
    /// List order (ascending); newer outputs get smaller numbers than everything before them.
    pub seq: i64,
    pub path: PathBuf,
    pub name: String,
    /// The name in lower case, for the search.
    pub key: String,
    pub mime: String,
    pub bytes: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// The producer's file metadata (`null` when none) and the record's duration.
    pub meta: serde_json::Value,
    pub duration_ms: Option<u64>,
    /// The first lines of a text, JSON or value output.
    pub preview: Option<String>,
    pub job: Option<String>,
    pub manifest: ManifestState,
    /// Files that go to the trash with it lie beside it (its details file, a poster, maps).
    pub company: bool,
    /// The graph that reproduces this output: `graft.graph` from the PNG, else the manifest's.
    pub graph: Option<Arc<str>>,
    pub thumb: Thumb,
    /// When the grid last drew it (counted in paints): the longest unseen thumbnails leave the memory first.
    pub seen: u64,
    /// When the file was last written.
    pub modified: Option<std::time::SystemTime>,
    /// Why the pixels cannot be shown, when they cannot.
    pub problem: Option<String>,
    /// What the person thinks of it.
    pub mark: Option<OutputMark>,
}

impl OutputItem {
    /// Pictures of every format the app decodes: the pixel viewer shows, compares and masks them.
    pub fn viewable(&self) -> bool {
        self.media() == MediaKind::Image && self.problem.is_none()
    }

    /// Which viewer takes this output: the pixel viewer (pictures) or the media slot.
    pub fn media(&self) -> MediaKind {
        MediaKind::for_mime(&self.mime)
    }

    /// Whether the manifest, the graph and the first lines were read.
    pub fn is_read(&self) -> bool {
        !matches!(self.manifest, ManifestState::Unread)
    }

    /// Takes over what the file says of itself.
    pub fn learn(&mut self, details: Details) {
        self.see(&details.facts);
        self.problem = self.problem.take().or(details.problem);
        (self.preview, self.manifest, self.graph) = (details.preview, details.manifest, details.graph);
        self.company = details.company;
    }

    /// Fills in the size and length the record did not say.
    pub fn see(&mut self, facts: &Facts) {
        self.width = self.width.or(facts.width);
        self.height = self.height.or(facts.height);
        self.duration_ms = self.duration_ms.or(facts.duration_ms);
    }

    pub fn dims_label(&self) -> String {
        match (self.width, self.height) {
            (Some(w), Some(h)) => format!("{w}\u{d7}{h}"),
            _ => String::new(),
        }
    }

    pub fn manifest(&self) -> Option<&Arc<RunManifest>> {
        match &self.manifest {
            ManifestState::Loaded(m) => Some(m),
            _ => None,
        }
    }
}

/// What a file says of itself: read when it is selected.
pub struct Details {
    pub facts: Facts,
    pub company: bool,
    pub preview: Option<String>,
    pub manifest: ManifestState,
    pub graph: Option<Arc<str>>,
    pub problem: Option<String>,
}

/// A thumbnail and what was learned while making it.
#[derive(Default)]
pub struct Small {
    pub picture: Option<Arc<RenderImage>>,
    pub facts: Facts,
    /// Why a picture cannot be shown.
    pub problem: Option<String>,
}

/// The mime of the file at `path` by its extension; a `.ply` or `.spz` is a splat only when its header is one (it is read).
pub fn mime_for(path: &Path) -> &'static str {
    if crate::media::material::load::is_material(path) {
        return crate::media::material::MIME;
    }
    if let Some(mime) = crate::media::splat::mime_of(path) {
        return mime;
    }
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("bmp") => "image/bmp",
        Some("tif" | "tiff") => "image/tiff",
        Some("svg") => "image/svg+xml",
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        Some("ogg") => "audio/ogg",
        Some("m4a") => "audio/mp4",
        Some("mp4") => "video/mp4",
        Some("webm") => "video/webm",
        Some("mov") => "video/quicktime",
        Some("mkv") => "video/x-matroska",
        Some("avi") => "video/x-msvideo",
        Some("glb") => "model/gltf-binary",
        Some("gltf") => "model/gltf+json",
        Some("obj") => "model/obj",
        Some("txt") => "text/plain",
        Some("abc") => "text/vnd.abc",
        Some("json") => "application/json",
        _ => "application/octet-stream",
    }
}

pub fn sidecar_of(path: &Path) -> PathBuf {
    graft_engine::manifest::sidecar_path(path)
}

/// The preview Save Mesh writes beside a mesh, and Save splat beside a splat: `cup.glb.png`, `scan.ply.png`.
fn poster_of(mesh: &Path) -> PathBuf {
    let mut name = mesh.as_os_str().to_owned();
    name.push(".png");
    PathBuf::from(name)
}

/// The texture maps Save Mesh writes beside an OBJ, as `cup_base_color.png`.
const MESH_MAPS: [&str; 5] = ["base_color", "metallic_roughness", "normal", "occlusion", "emissive"];

/// Whether files of this mime get a poster beside them (meshes and splats).
fn has_poster(mime: &str) -> bool {
    crate::media::mesh::MIMES.contains(&mime) || mime == crate::media::splat::MIME
}

/// The files Save Mesh writes beside a mesh (its poster, and the material and the maps of an OBJ) and Save splat beside a
/// splat (its poster). None for other outputs.
pub fn mesh_files(path: &Path) -> Vec<PathBuf> {
    let mime = mime_for(path);
    if !has_poster(mime) {
        return Vec::new();
    }
    let mut files = vec![poster_of(path)];
    if mime == "model/obj" {
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        files.push(path.with_extension("mtl"));
        files.extend(MESH_MAPS.iter().map(|map| path.with_file_name(format!("{stem}_{map}.png"))));
    }
    files
}

/// The files that go with an output when it is deleted: what Save Mesh or Save material wrote beside it.
pub fn output_files(path: &Path) -> Vec<PathBuf> {
    if crate::media::material::load::is_material(path) {
        crate::media::material::load::map_files(path)
    } else {
        mesh_files(path)
    }
}

/// Whether the picture `path` belongs to a mesh beside it, so it is no output of its own.
fn belongs_to_mesh(path: &Path) -> bool {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let Some(stem) = name.strip_suffix(".png") else { return false };
    let mesh = |name: &str| {
        let beside = path.with_file_name(name);
        beside.exists() && has_poster(mime_for(&beside))
    };
    mesh(stem)
        || MESH_MAPS
            .iter()
            .filter_map(|map| stem.strip_suffix(map)?.strip_suffix('_'))
            .any(|model| mesh(&format!("{model}.obj")))
}

/// RGBA pixels to a GPUI image (BGRA in memory).
pub fn render_image(rgba: &RgbaImage) -> Arc<RenderImage> {
    let mut bgra = rgba.clone();
    for pixel in bgra.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    Arc::new(RenderImage::new(vec![Frame::new(bgra)]))
}

/// Decode a picture with bounded dimensions and memory (an animation: its first frame).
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

fn read_manifest(records: Option<&Records>, path: &Path, embedded: Option<String>) -> ManifestState {
    match records::details_or(records, path, || embedded) {
        Ok(None) => ManifestState::Missing,
        Ok(Some(found)) => match serde_json::from_str::<RunManifest>(&found.text) {
            Ok(m) if m.format == "graft.manifest" => ManifestState::Loaded(Arc::new(m)),
            Ok(_) => ManifestState::Invalid(format!("{} has another format", found.from.place())),
            Err(e) => ManifestState::Invalid(format!("{}: {e}", found.from.place())),
        },
        Err(e) => ManifestState::Invalid(format!("the details file beside it: {e}")),
    }
}

/// Decoded pixels made small, over a checkerboard where they are transparent.
fn shrink(rgba: &RgbaImage) -> RgbaImage {
    let (w, h) = rgba.dimensions();
    let scale = (THUMB_SIDE as f32 / w.max(h).max(1) as f32).min(1.0);
    let side = |length: u32| ((length as f32 * scale) as u32).max(1);
    let small = imageops::thumbnail(rgba, side(w), side(h));
    if small.pixels().any(|p| p.0[3] < 255) {
        crate::media::still::image::over_checkerboard(&small)
    } else {
        small
    }
}

/// The first frame of a clip, small, and its length and size.
fn video_poster(path: &Path, facts: &mut Facts) -> Option<RgbaImage> {
    let info = crate::media::probe(path).ok()?;
    *facts = Facts { width: Some(info.width), height: Some(info.height), duration_ms: Some((info.duration_s * 1000.0) as u64) };
    let size = info.decode_size(THUMB_SIDE);
    let buffer = crate::media::video::decoder::frame_buffer(size);
    let frame = crate::media::video::decoder::decode_one(path, 0, info.fps, size, buffer).ok()?;
    let mut rgba = frame.bgra;
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    RgbaImage::from_raw(frame.width, frame.height, rgba).map(|rgba| shrink(&rgba))
}

/// The list entry of `path` (`record`: what the engine reported, when it did): its name and kind, nothing decoded. It
/// looks at the disk, so call it off the UI thread.
pub fn list_item(id: ItemId, path: PathBuf, record: Option<&OutputRecord>) -> OutputItem {
    let mut name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    // A record can carry the output port's wildcard type (`image/*`) rather than the file's own
    // type; the file name decides then.
    let mime = record.map(|r| r.mime.clone()).filter(|m| !m.contains('*') && !m.is_empty()).unwrap_or_else(|| mime_for(&path).to_owned());
    // Saved materials are all `material.json`: named with their folder.
    if MediaKind::for_mime(&mime) == MediaKind::Material
        && name == "material.json"
        && let Some(folder) = path.parent().and_then(Path::file_name)
    {
        name = format!("{}/material.json", folder.to_string_lossy());
    }
    let on_disk = fs::metadata(&path).ok();
    OutputItem {
        id,
        seq: 0,
        key: name.to_lowercase(),
        name,
        mime,
        bytes: record.map(|r| r.bytes).or_else(|| on_disk.as_ref().map(|m| m.len())).unwrap_or(0),
        width: record.and_then(|r| r.width),
        height: record.and_then(|r| r.height),
        meta: record.map_or(serde_json::Value::Null, |r| r.meta.clone()),
        duration_ms: record.and_then(|r| r.duration_ms),
        preview: None,
        job: record.map(|r| r.job.0.clone()),
        manifest: ManifestState::Unread,
        company: false,
        graph: None,
        thumb: Thumb::Unseen,
        seen: 0,
        modified: on_disk.and_then(|m| m.modified().ok()),
        problem: None,
        mark: None,
        path,
    }
}

/// Reads what the file of kind `mime` says of itself: manifest, graph, first lines and a PNG's size. Off the UI thread.
pub fn read_details(records: Option<&Records>, path: &Path, mime: &str) -> Details {
    let kind = MediaKind::for_mime(mime);
    let (mut meta, mut facts, mut problem) = (PngMeta::default(), Facts::default(), None);
    if mime == "image/png" {
        match png_meta::read_png_meta(path) {
            Ok(m) => {
                (facts.width, facts.height) = (Some(m.width), Some(m.height));
                meta = m;
            }
            Err(e) => problem = Some(e.to_string()),
        }
    } else if kind == MediaKind::Image
        && let Ok(size) = image::image_dimensions(path)
    {
        (facts.width, facts.height) = (Some(size.0), Some(size.1));
    }
    let manifest = read_manifest(records, path, meta.manifest.take());
    let graph = meta.graph.map(|text| records.map_or_else(|| text.clone(), |r| r.with_paths(path, text.clone())));
    let graph = graph.map(Arc::from).or_else(|| match &manifest {
        ManifestState::Loaded(m) => serde_json::to_string(&m.graph).ok().map(Arc::from),
        _ => None,
    });
    let company = super::trash::together(records, path).len() > 1;
    Details { facts, company, preview: kind.readable().then(|| super::route::text_preview(path)).flatten(), manifest, graph, problem }
}

/// Makes the thumbnail of the file of kind `mime`, or takes it from the store on disk. Off the UI thread.
pub fn read_thumb(path: &Path, mime: &str) -> Small {
    let store = thumbs::store();
    if let Some((picture, facts)) = store.and_then(|s| s.read(path)) {
        return Small { picture: Some(render_image(&picture)), facts, problem: None };
    }
    let (mut facts, mut problem) = (Facts::default(), None);
    let picture = match MediaKind::for_mime(mime) {
        MediaKind::Image => match decode_rgba(path) {
            Ok(rgba) => {
                (facts.width, facts.height) = (Some(rgba.width()), Some(rgba.height()));
                Some(shrink(&rgba))
            }
            Err(e) => {
                problem = Some(e);
                None
            }
        },
        MediaKind::Svg => svg_thumb(path, &mut facts, &mut problem),
        MediaKind::Material => material_thumb(path, &mut facts),
        MediaKind::Video => video_poster(path, &mut facts),
        MediaKind::Audio => waveform_thumb(path, &mut facts),
        // Its poster is a small PNG already, and can be written after the mesh: never kept in the store.
        MediaKind::Mesh | MediaKind::Splat => {
            let picture = decode_rgba(&poster_of(path)).ok().map(|rgba| render_image(&shrink(&rgba)));
            return Small { picture, facts, problem };
        }
        _ => None,
    };
    if let (Some(store), Some(picture)) = (store, &picture) {
        store.write(path, picture, &facts);
    }
    Small { picture: picture.map(|p| render_image(&p)), facts, problem }
}

/// A sound's length and its waveform, over the whole tile. None for a sound the player does not read either.
fn waveform_thumb(path: &Path, facts: &mut Facts) -> Option<RgbaImage> {
    let pcm = crate::media::audio::decode_file(path).ok()?;
    facts.duration_ms = Some((pcm.duration_s() * 1000.0) as u64);
    let side = THUMB_SIDE;
    let peaks = crate::media::audio::Summary::build(&pcm).peaks(0.0..pcm.frames() as f64, side as usize, Some(&pcm));
    let pixel = |role| {
        let c = tk::color(role);
        image::Rgba([c.r, c.g, c.b, 1.0].map(|v| (v * 255.0).round() as u8))
    };
    let (ground, wave) = (pixel(tk::ColorRole::SurfaceSunken), pixel(tk::ColorRole::Muted));
    // A quiet sound fills the tile as a loud one does: its shape tells it from the others.
    let loudest = peaks.iter().fold(0.05f32, |most, p| most.max(p.max.abs()).max(p.min.abs()));
    let half = side as f32 / 2.0;
    let y = |v: f32| (half - v / loudest * half * 0.8).clamp(0.0, side as f32 - 1.0) as u32;
    let mut picture = RgbaImage::from_pixel(side, side, ground);
    for (x, p) in peaks.iter().enumerate() {
        // Two pixels at least, so silence is a line.
        for y in y(p.max)..=(y(p.min) + 1).min(side - 1) {
            picture.put_pixel(x as u32, y, wave);
        }
    }
    Some(picture)
}

/// A material's size and thumbnail, the sphere wearing it.
fn material_thumb(path: &Path, facts: &mut Facts) -> Option<RgbaImage> {
    let material = crate::media::material::load::load(path).ok()?;
    let base = material.map(crate::media::material::load::Map::BaseColor);
    (facts.width, facts.height) = (base.map(|t| t.width), base.map(|t| t.height));
    Some(crate::media::material::still(&material, THUMB_SIDE))
}

/// A drawing's size and thumbnail, drawn small. A file that cannot be read keeps neither and says why; one that takes
/// too much work even this small keeps its size, and the viewer, which may take longer, says the rest.
fn svg_thumb(path: &Path, facts: &mut Facts, problem: &mut Option<String>) -> Option<RgbaImage> {
    let svg = match graft_std::svg::Svg::load(path) {
        Ok(svg) => svg,
        Err(e) => {
            *problem = Some(e);
            return None;
        }
    };
    (facts.width, facts.height) = (Some(svg.width.round() as u32), Some(svg.height.round() as u32));
    let scale = THUMB_SIDE as f32 / svg.width.max(svg.height);
    let size = ((svg.width * scale).round().max(1.0) as u32, (svg.height * scale).round().max(1.0) as u32);
    let drawn = match svg.render(size, scale, (0.0, 0.0), graft_std::svg::THUMB_SECONDS) {
        Ok(drawn) => drawn,
        Err(e) => {
            tracing::info!(target: "graft_ui::media", "{} has no thumbnail: {e}", path.display());
            return None;
        }
    };
    let pixels = drawn.pixels().iter().flat_map(|p| {
        let c = p.demultiply();
        [c.red(), c.green(), c.blue(), c.alpha()]
    });
    RgbaImage::from_raw(size.0, size.1, pixels.collect()).map(|rgba| shrink(&rgba))
}

/// The thumbnail of the file at `path`, or none (a sound, a file that is gone). Call it off the UI thread.
pub fn thumb_of(path: PathBuf) -> Option<Arc<RenderImage>> {
    read_thumb(&path, mime_for(&path)).picture
}

/// An output with everything read at once, for the tests.
#[cfg(test)]
pub fn load_item(id: ItemId, path: PathBuf, record: Option<&OutputRecord>) -> OutputItem {
    let mut item = list_item(id, path, record);
    item.learn(read_details(None, &item.path, &item.mime));
    let small = read_thumb(&item.path, &item.mime);
    item.thumb = small.picture.map_or(Thumb::Absent, Thumb::Ready);
    item.see(&small.facts);
    item.problem = item.problem.take().or(small.problem);
    item
}

/// Whether Graft saved the file at `path`.
pub(super) fn is_output(records: Option<&Records>, path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|about| about.is_file() && records::is_output(records, path, &about))
}

/// The output files in `dir` (not below it, but for a material's folder), newest first: every image, clip, sound and
/// mesh, and any other file Graft saved. Details files, a mesh's poster and textures, and mask
/// folders are skipped.
pub fn scan_dirs(records: Option<&Records>, dirs: &[(PathBuf, bool)]) -> Vec<PathBuf> {
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = dirs
        .iter()
        .filter_map(|(dir, ours)| Some((fs::read_dir(dir).ok()?, *ours)))
        .flat_map(|(files, ours)| files.map(move |f| (f, ours)))
        .filter_map(|(f, ours)| Some((f.ok()?, ours)))
        .filter_map(|(e, ours)| {
            let kind = e.file_type().ok()?;
            if kind.is_file() {
                Some((e.path(), ours))
            } else {
                // Save material writes a folder; its `material.json` is the output.
                let json = e.path().join("material.json");
                (kind.is_dir() && json.is_file()).then_some((json, ours))
            }
        })
        .filter(|(p, ours)| {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let media = matches!(
                MediaKind::for_mime(mime_for(p)),
                MediaKind::Image
                    | MediaKind::Svg
                    | MediaKind::Video
                    | MediaKind::Audio
                    | MediaKind::Mesh
                    | MediaKind::Splat
                    | MediaKind::Material
            );
            !name.ends_with(SIDECAR_SUFFIX) && ((media && !ours && !belongs_to_mesh(p)) || is_output(records, p))
        })
        .filter_map(|(p, _)| Some((fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    found.into_iter().map(|(_, p)| p).collect()
}

#[cfg(test)]
mod tests {
    use super::{PathBuf, load_item, scan_dirs};
    use crate::viewer::route::Group;
    use std::{fs, path::Path};

    /// A one-second test clip, or none where ffmpeg is not installed.
    fn clip(dir: &Path) -> Option<PathBuf> {
        let paths = crate::media::ffmpeg().ok()?;
        let path = dir.join("clip.mp4");
        let made = crate::media::ffmpeg::ffmpeg_command(&paths)
            .args(["-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10:duration=1", "-pix_fmt", "yuv420p", "-y"])
            .arg(&path)
            .status()
            .ok()?;
        made.success().then_some(path)
    }

    #[test]
    fn a_clip_gets_its_first_frame_and_its_length() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-clip-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        if let Some(path) = clip(&dir) {
            let item = load_item(1, path, None);
            assert!(item.thumb.image().is_some(), "the grid shows a picture, not a grey tile");
            assert_eq!((item.width, item.height), (Some(160), Some(90)));
            assert!(item.duration_ms.is_some_and(|ms| (900..=1100).contains(&ms)));
            assert!(item.modified.is_some());
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A sound's tile is its waveform with its length; one that cannot be read has none.
    #[test]
    fn a_sound_gets_its_waveform_and_its_length() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-sound-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        // Half a second of silence, then half a second of noise: 8 kHz, 16 bit, one channel.
        let samples = (0..8000i32).map(|n| if n < 4000 { 0i16 } else { ((n * 7919) % 20_000 - 10_000) as i16 });
        let data: Vec<u8> = samples.flat_map(i16::to_le_bytes).collect();
        let mut wav = Vec::new();
        wav.extend(b"RIFF");
        wav.extend((36 + data.len() as u32).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        for field in [16u32, 0x0001_0001, 8000, 16_000, 0x0010_0002] {
            wav.extend(field.to_le_bytes());
        }
        wav.extend(b"data");
        wav.extend((data.len() as u32).to_le_bytes());
        wav.extend(data);
        fs::write(dir.join("one.wav"), wav).unwrap();
        fs::write(dir.join("broken.wav"), b"x").unwrap();
        let item = load_item(1, dir.join("one.wav"), None);
        assert_eq!(item.duration_ms, Some(1000));
        let tile = item.thumb.image().expect("a waveform").as_bytes(0).unwrap().to_vec();
        let ink = |x: usize| (0..256).filter(|y| tile[(y * 256 + x) * 4..][..3] != tile[..3]).count();
        assert!(ink(40) <= 3 && ink(200) > 60, "silence {}, sound {}", ink(40), ink(200));
        assert!(load_item(2, dir.join("broken.wav"), None).thumb.image().is_none());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A drawing is listed with the pictures, with its size and a thumbnail; a broken one is listed too.
    #[test]
    fn a_drawing_is_listed_with_its_size_and_a_thumbnail() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-svg-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("mark.svg"), r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect width="20" height="20" fill="#f00"/></svg>"##).unwrap();
        fs::write(dir.join("broken.svg"), "<p>").unwrap();
        assert_eq!(scan_dirs(None, &[(dir.clone(), false)]).len(), 2);
        let item = load_item(1, dir.join("mark.svg"), None);
        assert_eq!(Group::of(item.media()), Group::Images);
        assert_eq!((item.width, item.height), (Some(40), Some(20)));
        assert!(item.thumb.image().is_some() && item.problem.is_none() && !item.viewable());
        let broken = load_item(2, dir.join("broken.svg"), None);
        assert!(broken.thumb.image().is_none() && broken.problem.is_some());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A drawing made to overflow the stack is listed as one that cannot be drawn: before, one in Outputs ended Graft at
    /// every start. One that would be drawn for hours is listed at once without a thumbnail; its viewer says why.
    #[test]
    fn a_hostile_drawing_is_listed_at_once() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-hostile-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let svg = |body: &str| format!(r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">{body}</svg>"#);
        let chain: String = (0..20_000)
            .map(|i| format!(r##"<pattern id="p{i}" width="1" height="1"><rect width="9" height="9" fill="url(#p{})"/></pattern>"##, i + 1))
            .collect();
        let blurs = r#"<feGaussianBlur stdDeviation="9"/>"#.repeat(900);
        let blurred = r##"<rect width="40" height="20" filter="url(#f)"/>"##.repeat(900);
        for (name, body, says) in [
            ("chain.svg", chain + r##"<rect width="9" height="9" fill="url(#p0)"/>"##, Some("deep")),
            ("blurs.svg", format!(r#"<filter id="f">{blurs}</filter>{blurred}"#), None),
        ] {
            fs::write(dir.join(name), svg(&body)).unwrap();
            let began = std::time::Instant::now();
            let item = load_item(1, dir.join(name), None);
            assert!(began.elapsed().as_secs() < 10, "{name}");
            assert!(item.thumb.image().is_none(), "{name}");
            match says {
                Some(says) => assert!(item.problem.is_some_and(|e| e.contains(says)), "{name}"),
                None => assert_eq!((item.problem, item.width), (None, Some(40))),
            }
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A saved material's folder is one output, named with its folder, with its size and the sphere as thumbnail;
    /// its maps are not outputs, and deleting it takes them and the folder.
    #[test]
    fn a_material_folder_is_listed_once() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-material-{}", std::process::id()));
        let json = crate::media::material::load::tests::material(&dir.join("brick_00001"), "opengl", &[("normal", [128, 128, 255])]);
        assert_eq!(scan_dirs(None, &[(dir.clone(), false)]), [json.clone()]);
        let item = load_item(1, json.clone(), None);
        assert_eq!(item.name, "brick_00001/material.json");
        assert_eq!(Group::of(item.media()), Group::Images);
        assert_eq!((item.width, item.height), (Some(4), Some(4)));
        assert!(item.thumb.image().is_some() && !item.viewable());
        assert_eq!(super::output_files(&json).len(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A saved mesh is one output with its poster as the thumbnail: neither the poster nor the textures of an OBJ
    /// are listed. A picture of the person's own stays.
    #[test]
    fn a_mesh_is_listed_once_with_its_poster() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-mesh-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for name in ["cup.glb", "cup.obj", "cup.mtl", "scene.gltf"] {
            fs::write(dir.join(name), b"x").unwrap();
        }
        for name in ["cup.glb.png", "cup.obj.png", "cup_base_color.png", "mine_base_color.png", "cup.png"] {
            image::RgbImage::new(8, 8).save(dir.join(name)).unwrap();
        }
        let mut names: Vec<_> = scan_dirs(None, &[(dir.clone(), false)])
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["cup.glb", "cup.obj", "cup.png", "mine_base_color.png", "scene.gltf"]);
        for (name, poster) in [("cup.glb", true), ("cup.obj", true), ("scene.gltf", false)] {
            let item = load_item(1, dir.join(name), None);
            assert_eq!(Group::of(item.media()), Group::Mesh, "{name} is under 3D");
            assert_eq!(item.thumb.image().is_some(), poster, "{name}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A saved splat is one output under 3D with its poster as the thumbnail; a mesh PLY beside it is no output (no sidecar).
    #[test]
    fn a_splat_is_listed_once_with_its_poster() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-splat-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("scan.ply"), include_bytes!("../media/splat/fixtures/scene.ply")).unwrap();
        fs::write(dir.join("bunny.ply"), "ply\nformat binary_little_endian 1.0\nelement vertex 0\nproperty float x\nend_header\n").unwrap();
        image::RgbImage::new(8, 8).save(dir.join("scan.ply.png")).unwrap();
        let names: Vec<_> = scan_dirs(None, &[(dir.clone(), false)]).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["scan.ply"]);
        let item = load_item(1, dir.join("scan.ply"), None);
        assert_eq!((item.mime.as_str(), Group::of(item.media())), (crate::media::splat::MIME, Group::Mesh));
        assert!(item.thumb.image().is_some());
        assert_eq!(super::mesh_files(&dir.join("scan.ply")), [dir.join("scan.ply.png")]);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Every raster format Graft writes or a person drops is shown, compared and painted like a PNG.
    #[test]
    fn every_picture_format_is_viewable() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-formats-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let picture = image::RgbImage::from_pixel(60, 40, image::Rgb([200, 30, 30]));
        for name in ["a.png", "a.jpg", "a.webp", "a.gif", "a.bmp", "a.tiff"] {
            let path = dir.join(name);
            picture.save(&path).unwrap();
            let item = load_item(1, path.clone(), None);
            assert!(item.viewable() && item.thumb.image().is_some(), "{name}: {:?}", item.problem);
            assert_eq!((item.width, item.height), (Some(60), Some(40)), "{name}");
            let pixels = crate::viewer::pixels::read(&path, crate::viewer::pixels::Need::Whole).unwrap();
            assert_eq!((pixels.dims, pixels.has_alpha), ((60, 40), false), "{name}");
        }
        fs::write(dir.join("broken.jpg"), b"no picture").unwrap();
        assert!(!load_item(1, dir.join("broken.jpg"), None).viewable());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The scan lists every file, and listing one does not open it.
    #[test]
    fn thousands_of_outputs_are_all_listed_at_once() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-many-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for i in 0..5000 {
            fs::write(dir.join(format!("out_{i:05}.png")), b"x").unwrap();
        }
        let began = std::time::Instant::now();
        let items: Vec<_> = scan_dirs(None, &[(dir.clone(), false)]).into_iter().map(|p| super::list_item(1, p, None)).collect();
        assert_eq!(items.len(), 5000);
        assert!(items.iter().all(|i| !i.is_read() && i.problem.is_none()), "nothing was decoded");
        assert!(began.elapsed().as_secs() < 10, "{:?}", began.elapsed());
        fs::remove_dir_all(&dir).unwrap();
    }
}
