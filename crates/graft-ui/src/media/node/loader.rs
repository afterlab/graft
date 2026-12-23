//! Loader widgets: what file families they accept, a dropped or picked file's check, the frame
//! range overlay of a video loader.

use std::path::{Path, PathBuf};

use crate::media::kind::{MediaKind, kind_for, mime_for_file};

/// The sibling inputs of a `video` widget that cut the clip (`frame_count` 0 = to the end).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRange {
    pub start_frame: u64,
    pub frame_count: u64,
    pub every_nth: u64,
}

impl FrameRange {
    /// "frames 10 to 40, every 2nd", or None when the range is the whole clip.
    pub fn label(&self) -> Option<String> {
        let every = self.every_nth.max(1);
        if self.start_frame == 0 && self.frame_count == 0 && every == 1 {
            return None;
        }
        let span = if self.frame_count == 0 {
            format!("from frame {}", self.start_frame)
        } else {
            format!(
                "frames {} to {}",
                self.start_frame,
                self.start_frame + self.frame_count
            )
        };
        Some(if every > 1 {
            format!("{span}, every {every}{}", ordinal(every))
        } else {
            span
        })
    }
}

fn ordinal(n: u64) -> &'static str {
    match (n % 10, n % 100) {
        (_, 11..=13) => "th",
        (1, _) => "st",
        (2, _) => "nd",
        (3, _) => "rd",
        _ => "th",
    }
}

pub(super) struct Loader {
    pub kind: MediaKind,
    pub extensions: Vec<String>,
    pub path: Option<PathBuf>,
    pub range: Option<FrameRange>,
}

impl Loader {
    pub fn new(kind: MediaKind, extensions: Vec<String>) -> Self {
        Self {
            kind,
            extensions,
            path: None,
            range: None,
        }
    }

    /// Whether the widget takes this file: its family by extension, and the widget's extension list.
    pub fn accepts(&self, path: &Path) -> Result<(), String> {
        let mime = mime_for_file(path);
        let kind = kind_for(mime, &serde_json::Value::Null);
        // A material's `.json` is still a text file to a text input.
        let family = |k: MediaKind| matches!(k, MediaKind::Text | MediaKind::Json | MediaKind::Material);
        let ok = match self.kind {
            MediaKind::Text | MediaKind::Json => family(kind),
            wanted => kind == wanted,
        };
        let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        if !ok {
            return Err(format!("{name} is not {}", noun(self.kind)));
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if self.kind == MediaKind::Text
            && !self.extensions.is_empty()
            && !self.extensions.iter().any(|e| e.trim_start_matches('.').eq_ignore_ascii_case(&ext))
        {
            return Err(format!("{name}: this input takes {}", self.extensions.join(", ")));
        }
        Ok(())
    }

    /// What the drop zone asks for: "Drop an image here".
    pub fn prompt(&self) -> String {
        format!("Drop {} here", noun(self.kind))
    }
}

/// The file a loader takes, with its article.
fn noun(kind: MediaKind) -> &'static str {
    match kind {
        MediaKind::Image | MediaKind::Mask => "an image",
        MediaKind::Video => "a video",
        MediaKind::Audio => "an audio file",
        MediaKind::Svg => "an SVG file",
        MediaKind::Material => "a material (material.json)",
        MediaKind::Text | MediaKind::Json => "a text file",
        _ => "a file",
    }
}

#[cfg(test)]
mod material_tests {
    use super::{Loader, MediaKind};

    /// Load material takes a material's `.json` and refuses other JSON; a text input still takes a material's file.
    #[test]
    fn a_material_loader_takes_materials_only() {
        let dir = std::env::temp_dir().join(format!("graft-loader-material-{}", std::process::id()));
        let json = crate::media::material::load::tests::material(&dir, "opengl", &[]);
        std::fs::write(dir.join("other.json"), "{}").unwrap();
        let loader = Loader::new(MediaKind::Material, Vec::new());
        assert!(loader.accepts(&json).is_ok() && loader.accepts(&dir.join("other.json")).is_err());
        assert!(Loader::new(MediaKind::Text, Vec::new()).accepts(&json).is_ok());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
