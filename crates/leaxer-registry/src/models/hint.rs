//! Folder hints of ComfyUI-style layouts: the first path components say what a file is meant to be.
//! The header decides the architecture; the hint decides the kind for formats that are never parsed
//! (pickles, `.cube`) and for files no rule recognises.

use super::RootLayout;
use std::path::Path;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FolderHint {
    pub kind: Option<String>,
    pub subtype: Option<String>,
}

/// The hint for a root-relative path.
pub fn folder_hint(layout: RootLayout, relative: &Path) -> FolderHint {
    if layout == RootLayout::Flat {
        return FolderHint::default();
    }
    let mut parts = relative.components().filter_map(|c| c.as_os_str().to_str());
    let Some(first) = parts.next() else { return FolderHint::default() };
    // The first component is a folder only when the file sits below it.
    if relative.components().count() < 2 {
        return FolderHint::default();
    }
    let (kind, subtype) = match first {
        "checkpoints" => ("checkpoint", None),
        "diffusion_models" | "unet" => ("diffusion_model", None),
        "vae" => ("vae", None),
        "loras" => ("lora", None),
        "clip" | "text_encoders" => ("text_encoder", None),
        "upscale_models" => ("upscale", None),
        "sams" => ("sam", None),
        "luts" => ("lut", None),
        "ultralytics" => match parts.next() {
            Some(sub @ ("bbox" | "segm")) if relative.components().count() > 2 => ("detector", Some(sub)),
            _ => ("detector", None),
        },
        other => (other, None),
    };
    FolderHint { kind: Some(kind.to_owned()), subtype: subtype.map(str::to_owned) }
}
