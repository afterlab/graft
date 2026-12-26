//! Which viewer a file gets (contract §10): the kind from its concrete mime and metadata, and the
//! source a viewer is given.

use std::path::{Path, PathBuf};

/// The mime of a value summary (contract §5.3).
pub const VALUE_MIME: &str = "application/vnd.graft.value+json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaKind {
    Image,
    Mask,
    LatentPreview,
    Video,
    Audio,
    /// A 3-D mesh (GLB, glTF, OBJ).
    Mesh,
    /// A vector drawing.
    Svg,
    /// A saved material: `material.json` and its maps.
    Material,
    /// 3-D Gaussians (3DGS PLY, SPZ).
    Splat,
    Text,
    Json,
    Value,
    Unknown,
}

impl MediaKind {
    /// Short name for badges and tiles.
    pub fn label(self) -> &'static str {
        match self {
            MediaKind::Image => "Image",
            MediaKind::Mask => "Mask",
            MediaKind::LatentPreview => "Latent",
            MediaKind::Video => "Video",
            MediaKind::Audio => "Audio",
            MediaKind::Mesh => "3D",
            MediaKind::Svg => "SVG",
            MediaKind::Material => "Material",
            MediaKind::Splat => "Splat",
            MediaKind::Text => "Text",
            MediaKind::Json => "JSON",
            MediaKind::Value => "Value",
            MediaKind::Unknown => "File",
        }
    }

    /// Kinds shown as a picture (decoded to a texture).
    pub fn is_picture(self) -> bool {
        matches!(
            self,
            MediaKind::Image | MediaKind::Mask | MediaKind::LatentPreview
        )
    }
}

/// The viewer kind for a concrete `mime` and the file's `meta` (contract §5.1: `role` says which PNG is
/// a mask or a latent preview). Mime parameters and case are ignored.
pub fn kind_for(mime: &str, meta: &serde_json::Value) -> MediaKind {
    let mime = mime
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let role = meta.get("role").and_then(|r| r.as_str()).unwrap_or("");
    match mime.as_str() {
        crate::media::svg::MIME => MediaKind::Svg,
        crate::media::material::MIME => MediaKind::Material,
        m if m.starts_with("image/") => match role {
            "mask" => MediaKind::Mask,
            "latent_preview" => MediaKind::LatentPreview,
            _ => MediaKind::Image,
        },
        m if m.starts_with("video/") => MediaKind::Video,
        m if m.starts_with("audio/") => MediaKind::Audio,
        m if crate::media::mesh::MIMES.contains(&m) => MediaKind::Mesh,
        crate::media::splat::MIME => MediaKind::Splat,
        VALUE_MIME => MediaKind::Value,
        "application/json" | "text/json" => MediaKind::Json,
        m if m.ends_with("+json") => MediaKind::Json,
        m if m.starts_with("text/") => MediaKind::Text,
        _ => MediaKind::Unknown,
    }
}

/// A file to show: its path, concrete mime and the `FileValue.meta` object (`null` when unknown).
#[derive(Clone, Debug, PartialEq)]
pub struct MediaSource {
    pub path: PathBuf,
    pub mime: String,
    pub meta: serde_json::Value,
}

impl MediaSource {
    pub fn new(path: impl Into<PathBuf>, mime: impl Into<String>, meta: serde_json::Value) -> Self {
        Self {
            path: path.into(),
            mime: mime.into(),
            meta,
        }
    }

    /// A source whose mime comes from the file extension (dropped and picked files); a `.ply` or `.spz` whose header is a
    /// splat's is a splat.
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let mime = crate::media::splat::mime_of(&path).unwrap_or_else(|| mime_for_file(&path)).to_owned();
        Self {
            path,
            mime,
            meta: serde_json::Value::Null,
        }
    }

    pub fn kind(&self) -> MediaKind {
        kind_for(&self.mime, &self.meta)
    }

    /// A positive integer from the meta object (`width`, `height`, ...).
    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        let v = self.meta.get(key)?.as_u64()?;
        u32::try_from(v).ok().filter(|v| *v > 0)
    }

    pub fn file_name(&self) -> String {
        self.path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
    }
}

/// The mime of a file on disk: by its extension, except that a `.json` file that says it is a material
/// is one.
pub fn mime_for_file(path: &Path) -> &'static str {
    if crate::media::material::load::is_material(path) {
        crate::media::material::MIME
    } else {
        mime_for_extension(path)
    }
}

/// The mime for a file extension; `application/octet-stream` when unknown.
pub fn mime_for_extension(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "mp4" | "m4v" => "video/mp4",
        "webm" => "video/webm",
        "mkv" => "video/x-matroska",
        "mov" => "video/quicktime",
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "mp3" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "opus" => "audio/opus",
        "svg" => "image/svg+xml",
        "glb" => "model/gltf-binary",
        "gltf" => "model/gltf+json",
        "obj" => "model/obj",
        "json" => "application/json",
        "txt" | "log" => "text/plain",
        "md" => "text/markdown",
        "csv" => "text/csv",
        "abc" => "text/vnd.abc",
        _ => "application/octet-stream",
    }
}
