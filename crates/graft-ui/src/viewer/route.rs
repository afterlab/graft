//! Which viewer an output goes to. Images the app draws itself (PNG) go to the pixel viewer; every
//! other record is a media output (video, audio, text, JSON, a typed value) and goes to the media
//! slot of the viewer, which shows what the record and the file tell without decoding anything on
//! the UI thread. The media slot is the one place a player attaches to; "Open with system app" stays
//! on every media output.

use serde_json::Value;
use std::{fs::File, io::Read, path::Path};

/// How much of a text or JSON file the preview reads.
const PREVIEW_BYTES: u64 = 8 * 1024;
/// How many lines of it the slot and the thumbnail show.
pub const PREVIEW_LINES: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    Audio,
    /// A 3-D mesh (GLB, glTF, OBJ): the mesh viewer.
    Mesh,
    /// A vector drawing: the SVG viewer.
    Svg,
    /// A saved material: the material viewer.
    Material,
    /// 3-D Gaussians (3DGS PLY, SPZ): the splat viewer.
    Splat,
    Text,
    Json,
    /// `application/vnd.graft.value+json`: a typed value a node produced.
    Value,
    Other,
}

impl MediaKind {
    /// The kind a concrete MIME type names.
    pub fn for_mime(mime: &str) -> Self {
        match mime {
            "application/vnd.graft.value+json" => Self::Value,
            m if crate::media::mesh::MIMES.contains(&m) => Self::Mesh,
            crate::media::splat::MIME => Self::Splat,
            "application/json" => Self::Json,
            crate::media::material::MIME => Self::Material,
            crate::media::svg::MIME => Self::Svg,
            m if m.starts_with("image/") => Self::Image,
            m if m.starts_with("video/") => Self::Video,
            m if m.starts_with("audio/") => Self::Audio,
            m if m.starts_with("text/") => Self::Text,
            _ => Self::Other,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Mesh => "3D model",
            Self::Svg => "SVG",
            Self::Material => "material",
            Self::Splat => "splat",
            Self::Text => "text",
            Self::Json => "JSON",
            Self::Value => "value",
            Self::Other => "file",
        }
    }

    /// Kinds whose first lines can be read as text.
    pub fn readable(self) -> bool {
        matches!(self, Self::Text | Self::Json | Self::Value)
    }
}

/// What the kind filter tells apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Images,
    Video,
    Audio,
    Mesh,
    Other,
}

impl Group {
    pub const ALL: [Group; 5] = [Group::Images, Group::Video, Group::Audio, Group::Mesh, Group::Other];

    pub fn of(kind: MediaKind) -> Group {
        match kind {
            MediaKind::Image | MediaKind::Svg | MediaKind::Material => Group::Images,
            MediaKind::Video => Group::Video,
            MediaKind::Audio => Group::Audio,
            MediaKind::Mesh | MediaKind::Splat => Group::Mesh,
            _ => Group::Other,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Group::Images => "Images",
            Group::Video => "Video",
            Group::Audio => "Audio",
            Group::Mesh => "3D",
            Group::Other => "Text and Values",
        }
    }
}

/// The first lines of a text-like file, read through a bounded buffer.
pub fn text_preview(path: &Path) -> Option<String> {
    let mut buffer = Vec::new();
    File::open(path).ok()?.take(PREVIEW_BYTES).read_to_end(&mut buffer).ok()?;
    let text = String::from_utf8_lossy(&buffer);
    Some(text.lines().take(PREVIEW_LINES).collect::<Vec<_>>().join("\n"))
}

/// What the producer's file metadata (`FileValue.meta`) says, as short facts: size, duration, frame
/// rate, sample rate, channels, codec.
pub fn facts(meta: &Value, width: Option<u32>, height: Option<u32>, duration_ms: Option<u64>) -> Vec<String> {
    let num = |key: &str| meta.get(key).and_then(Value::as_f64);
    let mut out = Vec::new();
    let (w, h) = (width.or_else(|| num("width").map(|v| v as u32)), height.or_else(|| num("height").map(|v| v as u32)));
    if let (Some(w), Some(h)) = (w, h) {
        out.push(format!("{w}\u{d7}{h}"));
    }
    if let Some(ms) = duration_ms.or_else(|| num("duration_ms").map(|v| v as u64)) {
        out.push(format!("{:.1} s", ms as f64 / 1000.0));
    }
    if let Some(fps) = num("fps") {
        out.push(format!("{fps:.2} fps"));
    }
    if let Some(frames) = num("frames") {
        out.push(format!("{} frames", frames as u64));
    }
    if let Some(rate) = num("sample_rate") {
        out.push(format!("{} Hz", rate as u64));
    }
    if let Some(channels) = num("channels") {
        out.push(format!("{} ch", channels as u64));
    }
    if let Some(codec) = meta.get("codec").and_then(Value::as_str) {
        out.push(codec.to_owned());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::MediaKind as Output;
    use crate::media::kind::{MediaKind, kind_for, mime_for_extension};
    use crate::viewer::item::mime_for;
    use serde_json::{Value, json};
    use std::path::Path;

    /// A saved material goes to its own viewer, told by what its `.json` file says; other JSON stays JSON.
    #[test]
    fn a_material_has_a_viewer_of_its_own_and_other_json_stays() {
        let mime = crate::media::material::MIME;
        assert_eq!(kind_for(mime, &Value::Null), MediaKind::Material);
        assert_eq!(Output::for_mime(mime), Output::Material);
        assert_eq!(kind_for("application/vnd.other+json", &Value::Null), MediaKind::Json);
        let dir = std::env::temp_dir().join(format!("graft-route-material-{}", std::process::id()));
        let json = crate::media::material::load::tests::material(&dir, "opengl", &[]);
        std::fs::write(dir.join("other.json"), "{\"maps\": {}}").unwrap();
        assert_eq!(mime_for(&json), mime);
        assert_eq!(crate::media::MediaSource::from_path(&json).kind(), MediaKind::Material);
        assert_eq!(mime_for(&dir.join("other.json")), "application/json");
        assert_eq!(mime_for_extension(&json), "application/json");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// SVG goes to its own viewer; every other mime goes where it did before.
    #[test]
    fn svg_has_a_viewer_of_its_own_and_nothing_else_moves() {
        use MediaKind::{Audio, Image, Json, Mesh, Svg, Text, Unknown, Video};
        for (mime, kind, output) in [
            ("image/svg+xml", Svg, Output::Svg),
            ("image/png", Image, Output::Image),
            ("image/jpeg", Image, Output::Image),
            ("image/webp", Image, Output::Image),
            ("image/gif", Image, Output::Image),
            ("video/mp4", Video, Output::Video),
            ("video/webm", Video, Output::Video),
            ("audio/flac", Audio, Output::Audio),
            ("audio/mpeg", Audio, Output::Audio),
            ("model/gltf-binary", Mesh, Output::Mesh),
            ("model/gltf+json", Mesh, Output::Mesh),
            ("model/obj", Mesh, Output::Mesh),
            ("application/json", Json, Output::Json),
            ("application/vnd.graft.value+json", MediaKind::Value, Output::Value),
            ("text/plain", Text, Output::Text),
            ("text/markdown", Text, Output::Text),
            ("text/vnd.abc", Text, Output::Text),
            ("application/octet-stream", Unknown, Output::Other),
        ] {
            assert_eq!(kind_for(mime, &Value::Null), kind, "{mime}");
            assert_eq!(Output::for_mime(mime), output, "{mime}");
        }
        assert_eq!(kind_for("image/png", &json!({"role": "mask"})), MediaKind::Mask);
        for name in ["a.svg", "a.SVG"] {
            assert_eq!(mime_for_extension(Path::new(name)), "image/svg+xml");
            assert_eq!(mime_for(Path::new(name)), "image/svg+xml");
        }
        assert!(!MediaKind::Svg.is_picture(), "no texture is decoded for it");
    }
}
