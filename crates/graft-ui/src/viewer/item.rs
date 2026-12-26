//! One output of the Outputs panel: its file, what the engine said about it (an `OutputRecord`) or what the
//! file itself says (sidecar manifest, embedded manifest and graph), and a small thumbnail. Full
//! pixels are decoded on demand for the two selected outputs only, so a long list stays cheap.

use gpui_kit::*;
use image::{Frame, RgbaImage, imageops};
use graft_engine::{OutputRecord, RunManifest};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use super::png_meta::{self, MAX_FILE_BYTES, MAX_SIDE, PngMeta};

/// Sidecar suffix next to every output file ([graph-format §5]).
pub const SIDECAR_SUFFIX: &str = ".graft-manifest.json";
/// Longest side of a thumbnail, in image pixels (twice the usual display size).
const THUMB_SIDE: u32 = 256;
/// Directory scans stop here; the panel lists recent outputs, it is not a file manager.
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
    /// List order (ascending); newer outputs get smaller numbers than everything before them.
    pub seq: i64,
    pub path: PathBuf,
    pub name: String,
    pub mime: String,
    pub bytes: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub has_alpha: bool,
    /// The producer's file metadata (`null` when none) and the record's duration.
    pub meta: serde_json::Value,
    pub duration_ms: Option<u64>,
    /// The first lines of a text, JSON or value output.
    pub preview: Option<String>,
    pub job: Option<String>,
    pub manifest: ManifestState,
    /// The graph that reproduces this output: `graft.graph` from the PNG, else the manifest's.
    pub graph: Option<Arc<str>>,
    pub thumb: Option<Arc<RenderImage>>,
    /// When the file was last written.
    pub modified: Option<std::time::SystemTime>,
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
    let mut name = path.as_os_str().to_owned();
    name.push(SIDECAR_SUFFIX);
    PathBuf::from(name)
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

/// A thumbnail of decoded pixels, over a checkerboard where they are transparent.
fn thumbnail(rgba: &RgbaImage) -> Arc<RenderImage> {
    let (w, h) = rgba.dimensions();
    let scale = (THUMB_SIDE as f32 / w.max(h).max(1) as f32).min(1.0);
    let side = |length: u32| ((length as f32 * scale) as u32).max(1);
    let small = imageops::thumbnail(rgba, side(w), side(h));
    if small.pixels().any(|p| p.0[3] < 255) {
        render_image(&crate::media::still::image::over_checkerboard(&small))
    } else {
        render_image(&small)
    }
}

/// The first frame of a clip as its thumbnail, and its length and size when the record did not say.
fn video_poster(item: &mut OutputItem) {
    let Ok(info) = crate::media::probe(&item.path) else { return };
    item.duration_ms.get_or_insert((info.duration_s * 1000.0) as u64);
    item.width.get_or_insert(info.width);
    item.height.get_or_insert(info.height);
    let size = info.decode_size(THUMB_SIDE);
    let buffer = crate::media::video::decoder::frame_buffer(size);
    let Ok(frame) = crate::media::video::decoder::decode_one(&item.path, 0, info.fps, size, buffer) else { return };
    let mut rgba = frame.bgra;
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel.swap(0, 2);
    }
    if let Some(rgba) = RgbaImage::from_raw(frame.width, frame.height, rgba) {
        item.thumb = Some(thumbnail(&rgba));
    }
}

/// Build the list entry for `path` (`record`: what the engine reported, when it did). Reads the file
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
        meta: record.map_or(serde_json::Value::Null, |r| r.meta.clone()),
        duration_ms: record.and_then(|r| r.duration_ms),
        preview: None,
        job: record.map(|r| r.job.0.clone()),
        manifest: ManifestState::Missing,
        graph: None,
        thumb: None,
        modified: fs::metadata(&path).and_then(|m| m.modified()).ok(),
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
                Ok(rgba) => item.thumb = Some(thumbnail(&rgba)),
                Err(e) => item.problem = Some(e),
            }
        }
    }
    // The media viewer shows the other image formats (and says what is wrong with a broken one).
    if item.media() == super::route::MediaKind::Image && item.mime != "image/png"
        && let Ok(rgba) = decode_rgba(&item.path)
    {
        (item.width, item.height) = (Some(rgba.width()), Some(rgba.height()));
        item.has_alpha = rgba.pixels().any(|p| p.0[3] < 255);
        item.thumb = Some(thumbnail(&rgba));
    }
    if item.media() == super::route::MediaKind::Svg {
        svg_thumb(&mut item);
    }
    if item.media() == super::route::MediaKind::Material {
        material_thumb(&mut item);
    }
    if item.media() == super::route::MediaKind::Video {
        video_poster(&mut item);
    }
    if matches!(item.media(), super::route::MediaKind::Mesh | super::route::MediaKind::Splat) {
        item.thumb = decode_rgba(&poster_of(&item.path)).ok().map(|rgba| thumbnail(&rgba));
    }
    if item.media().readable() {
        item.preview = super::route::text_preview(&item.path);
    }
    item.manifest = read_manifest(&item.path, meta.manifest.as_deref());
    item.graph = meta.graph.map(Arc::from).or_else(|| item.manifest().and_then(|m| serde_json::to_string(&m.graph).ok()).map(Arc::from));
    item
}

/// A material's size and thumbnail, the sphere wearing it; it is named with its folder, as they are all
/// `material.json`.
fn material_thumb(item: &mut OutputItem) {
    if let Some(folder) = item.path.parent().and_then(Path::file_name)
        && item.name == "material.json"
    {
        item.name = format!("{}/material.json", folder.to_string_lossy());
    }
    let Ok(material) = crate::media::material::load::load(&item.path) else {
        return;
    };
    let base = material.map(crate::media::material::load::Map::BaseColor);
    item.width = base.map(|t| t.width);
    item.height = base.map(|t| t.height);
    item.thumb = Some(render_image(&crate::media::material::still(&material, THUMB_SIDE)));
}

/// A drawing's size and thumbnail, drawn small. A file that cannot be read keeps neither and says why; one that takes
/// too much work even this small keeps its size, and the viewer, which may take longer, says the rest.
fn svg_thumb(item: &mut OutputItem) {
    let svg = match graft_std::svg::Svg::load(&item.path) {
        Ok(svg) => svg,
        Err(e) => {
            item.problem = Some(e);
            return;
        }
    };
    item.width = Some(svg.width.round() as u32);
    item.height = Some(svg.height.round() as u32);
    let side = SVG_THUMB as f32;
    let scale = side / svg.width.max(svg.height);
    let size = ((svg.width * scale).round().max(1.0) as u32, (svg.height * scale).round().max(1.0) as u32);
    let drawn = match svg.render(size, scale, (0.0, 0.0), graft_std::svg::THUMB_SECONDS) {
        Ok(drawn) => drawn,
        Err(e) => {
            tracing::info!(target: "graft_ui::media", "{} has no thumbnail: {e}", item.name);
            return;
        }
    };
    let pixels = drawn.pixels().iter().flat_map(|p| {
        let c = p.demultiply();
        [c.red(), c.green(), c.blue(), c.alpha()]
    });
    if let Some(rgba) = image::RgbaImage::from_raw(size.0, size.1, pixels.collect()) {
        item.has_alpha = true;
        item.thumb = Some(thumbnail(&crate::media::still::image::over_checkerboard(&rgba)));
    }
}

/// The long side a drawing is drawn at for its thumbnail.
const SVG_THUMB: u32 = 256;

/// The thumbnail of the file at `path`, or none (a sound, a file that is gone). Call it off the UI thread.
pub fn thumb_of(path: PathBuf) -> Option<Arc<RenderImage>> {
    load_item(0, path, None).thumb
}

/// The output files in `dir` (not below it, but for a material's folder), newest first: every image, clip, sound and
/// mesh, and any other file that has a sidecar manifest. Sidecars themselves, a mesh's poster and textures, and mask
/// folders are skipped.
pub fn scan_dirs(dirs: &[(PathBuf, bool)]) -> Vec<PathBuf> {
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
                super::route::MediaKind::for_mime(mime_for(p)),
                super::route::MediaKind::Image
                    | super::route::MediaKind::Svg
                    | super::route::MediaKind::Video
                    | super::route::MediaKind::Audio
                    | super::route::MediaKind::Mesh
                    | super::route::MediaKind::Splat
                    | super::route::MediaKind::Material
            );
            !name.ends_with(SIDECAR_SUFFIX) && ((media && !ours && !belongs_to_mesh(p)) || sidecar_of(p).exists())
        })
        .filter_map(|(p, _)| Some((fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    found.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    found.into_iter().take(SCAN_LIMIT).map(|(_, p)| p).collect()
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
            assert!(item.thumb.is_some(), "the grid shows a picture, not a grey tile");
            assert_eq!((item.width, item.height), (Some(160), Some(90)));
            assert!(item.duration_ms.is_some_and(|ms| (900..=1100).contains(&ms)));
            assert!(item.modified.is_some());
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A drawing is listed with the pictures, with its size and a thumbnail; a broken one is listed too.
    #[test]
    fn a_drawing_is_listed_with_its_size_and_a_thumbnail() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-svg-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("mark.svg"), r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect width="20" height="20" fill="#f00"/></svg>"##).unwrap();
        fs::write(dir.join("broken.svg"), "<p>").unwrap();
        assert_eq!(scan_dirs(&[(dir.clone(), false)]).len(), 2);
        let item = load_item(1, dir.join("mark.svg"), None);
        assert_eq!(Group::of(item.media()), Group::Images);
        assert_eq!((item.width, item.height), (Some(40), Some(20)));
        assert!(item.thumb.is_some() && item.problem.is_none() && !item.viewable());
        let broken = load_item(2, dir.join("broken.svg"), None);
        assert!(broken.thumb.is_none() && broken.problem.is_some());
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
            assert!(item.thumb.is_none(), "{name}");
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
        assert_eq!(scan_dirs(&[(dir.clone(), false)]), [json.clone()]);
        let item = load_item(1, json.clone(), None);
        assert_eq!(item.name, "brick_00001/material.json");
        assert_eq!(Group::of(item.media()), Group::Images);
        assert_eq!((item.width, item.height), (Some(4), Some(4)));
        assert!(item.thumb.is_some() && !item.viewable());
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
        let mut names: Vec<_> = scan_dirs(&[(dir.clone(), false)])
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["cup.glb", "cup.obj", "cup.png", "mine_base_color.png", "scene.gltf"]);
        for (name, poster) in [("cup.glb", true), ("cup.obj", true), ("scene.gltf", false)] {
            let item = load_item(1, dir.join(name), None);
            assert_eq!(Group::of(item.media()), Group::Mesh, "{name} is under 3D");
            assert_eq!(item.thumb.is_some(), poster, "{name}");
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
        let names: Vec<_> = scan_dirs(&[(dir.clone(), false)]).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["scan.ply"]);
        let item = load_item(1, dir.join("scan.ply"), None);
        assert_eq!((item.mime.as_str(), Group::of(item.media())), (crate::media::splat::MIME, Group::Mesh));
        assert!(item.thumb.is_some());
        assert_eq!(super::mesh_files(&dir.join("scan.ply")), [dir.join("scan.ply.png")]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
