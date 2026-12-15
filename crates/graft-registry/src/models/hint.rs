//! Folder hints of ComfyUI-style layouts: the first path components say what a file is meant to be.
//! The header decides the architecture; the hint decides the kind for formats that are never parsed
//! (pickles, `.cube`) and for files no rule recognises.

use super::RootLayout;
use std::path::Path;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FolderHint {
    pub kind: Option<String>,
    pub subtype: Option<String>,
    /// The lower-cased file name, for the few variants a header cannot tell apart (FLUX.1 Krea dev and Kontext dev
    /// have the shapes of FLUX.1 dev).
    pub name: Option<String>,
}

/// The hint for a root-relative path.
pub(crate) fn folder_hint(layout: RootLayout, relative: &Path) -> FolderHint {
    FolderHint {
        name: relative
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase),
        ..folder_hint_of(layout, relative)
    }
}

fn folder_hint_of(layout: RootLayout, relative: &Path) -> FolderHint {
    if layout == RootLayout::Flat {
        return FolderHint::default();
    }
    let mut parts = relative.components().filter_map(|c| c.as_os_str().to_str());
    let Some(first) = parts.next() else {
        return FolderHint::default();
    };
    // The first component is a folder only when the file sits below it.
    if relative.components().count() < 2 {
        return FolderHint::default();
    }
    // A T2I-Adapter folder at any depth (`t2i_adapter/`, `sd15/t2i_adapter/`): the releases are pickles, so the folder is
    // the only hint there is.
    let parent = relative
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|f| f.to_str());
    if matches!(parent, Some("t2i_adapter" | "t2i_adapters")) {
        return FolderHint {
            kind: Some("controlnet".into()),
            subtype: Some("t2i_adapter".into()),
            name: None,
        };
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
        "controlnet" => ("controlnet", None),
        // T2I-Adapter releases ship pickles only; the control plugin reads them weights-only.
        "t2i_adapter" | "t2i_adapters" => ("controlnet", Some("t2i_adapter")),
        "ipadapter" => ("ipadapter", None),
        "clip_vision" => ("clip_vision", None),
        // Folders of the model families and tools in the release plan; the kind is an open-set string.
        "embeddings" => ("embedding", None),
        "facerestore_models" => ("face_restore", None),
        "style_models" => ("style_model", None),
        "audio_encoders" => ("audio_encoder", None),
        "vocoders" => ("vocoder", None),
        "audio_vae" => ("audio_vae", None),
        "latent_upscale_models" => ("latent_upscaler", None),
        "model_patches" => ("model_patch", None),
        "stem_separators" => ("stem_separator", None),
        "tts" => ("tts", None),
        "restoration_models" => ("restoration", None),
        "frame_interpolation" => ("frame_interp", None),
        "mesh_models" => ("mesh_model", None),
        "segmenters" => ("segmenter", None),
        "matting" => ("matting", None),
        "captioners" => ("captioner", None),
        "identity" | "instantid" => ("identity_adapter", None),
        "annotators" => {
            return FolderHint {
                kind: Some("annotator".into()),
                subtype: annotator_subtype(relative),
                name: None,
            };
        }
        "ultralytics" => match parts.next() {
            Some(sub @ ("bbox" | "segm")) if relative.components().count() > 2 => {
                ("detector", Some(sub))
            }
            _ => ("detector", None),
        },
        other => (other, None),
    };
    FolderHint {
        kind: Some(kind.to_owned()),
        subtype: subtype.map(str::to_owned),
        name: None,
    }
}

/// Annotator files that are never parsed take their subtype from their name: ONNX pose models
/// (`dwpose_det` for a detector stem: `det` or a `yolo` family name; `dwpose_pose` for a `pose`
/// stem or a pose model in a `*pose*` folder) and pickled edge and line models (`hed`,
/// `lineart_coarse`, `lineart` by stem). Anything else is left unset.
fn annotator_subtype(relative: &Path) -> Option<String> {
    let stem = relative.file_stem()?.to_str()?.to_ascii_lowercase();
    let ext = relative
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let folder = relative
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|f| f.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let sub = if ext.as_deref() == Some("onnx") {
        if stem.contains("det") || stem.starts_with("yolo") {
            "dwpose_det"
        } else if stem.contains("pose") || folder.contains("pose") {
            "dwpose_pose"
        } else {
            return None;
        }
    } else if stem.contains("hed") {
        "hed"
    } else if stem.contains("lineart") && stem.contains("coarse") {
        "lineart_coarse"
    } else if stem.contains("lineart") {
        "lineart"
    } else {
        return None;
    };
    Some(sub.to_owned())
}
