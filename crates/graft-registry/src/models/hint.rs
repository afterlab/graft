//! Folder hints of ComfyUI-style layouts: the folder names say what a file is meant to be. The kind folder may sit below
//! other folders (`restore/frame_interpolation/` when the root holds one models folder per family).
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
    // The kind folder, at the root or one level down: a root may hold one models folder per family or tool
    // (`ltx/vae/`, `restore/frame_interpolation/`). No deeper, so a repo's own `vae/` folder says nothing.
    let folders: Vec<&str> = std::iter::once(first).chain(parts).collect();
    let folders = &folders[..folders.len() - 1];
    (0..folders.len().min(2))
        .find_map(|i| kind_folder(folders[i], folders.get(i + 1).copied(), relative))
        .unwrap_or_else(|| FolderHint {
            kind: Some(first.to_owned()),
            subtype: None,
            name: None,
        })
}

/// What a kind folder says about the files below it; `None` for a folder of any other name. `next` is the folder inside it.
fn kind_folder(folder: &str, next: Option<&str>, relative: &Path) -> Option<FolderHint> {
    let (kind, subtype) = match folder {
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
        "mesh_models" => (
            "mesh_model",
            hunyuan3d_release(relative).then_some("hunyuan3d"),
        ),
        "segmenters" => ("segmenter", None),
        "matting" => ("matting", None),
        "captioners" => ("captioner", None),
        "identity" | "instantid" => ("identity_adapter", None),
        "annotators" => {
            return Some(FolderHint {
                kind: Some("annotator".into()),
                subtype: annotator_subtype(relative),
                name: None,
            });
        }
        "ultralytics" => (
            "detector",
            next.filter(|sub| matches!(*sub, "bbox" | "segm")),
        ),
        _ => return None,
    };
    Some(FolderHint {
        kind: Some(kind.to_owned()),
        subtype: subtype.map(str::to_owned),
        name: None,
    })
}

/// The pickled Hunyuan3D 2.1 shape release: a `.ckpt` whose name or folder says Hunyuan3D
/// (`hunyuan3d-dit-v2-1/model.fp16.ckpt`), or that still has the release's bare file name. The release's separate
/// autoencoder (`hunyuan3d-vae-v2-1/`) is not a shape model.
fn hunyuan3d_release(relative: &Path) -> bool {
    let path = relative.to_string_lossy().to_ascii_lowercase();
    let Some(stem) = path.strip_suffix(".ckpt") else {
        return false;
    };
    let says = |part: &str| part.replace(['-', '_', ' ', '.'], "").contains("hunyuan3d");
    let file = stem.rsplit(['/', '\\']).next().unwrap_or(stem);
    let mut parts = stem.split(['/', '\\']);
    !parts.clone().any(|p| says(p) && p.contains("vae"))
        && (parts.any(says) || file == "model" || file == "model.fp16")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kind_folder_counts_at_the_root_and_one_level_down() {
        let hint = |path: &str| {
            let h = folder_hint(RootLayout::Comfy, Path::new(path));
            (h.kind.unwrap_or_default(), h.subtype.unwrap_or_default())
        };
        for (path, kind, subtype) in [
            (
                "frame_interpolation/rife_v4.25.safetensors",
                "frame_interp",
                "",
            ),
            (
                "restore/frame_interpolation/rife_v4.25.safetensors",
                "frame_interp",
                "",
            ),
            ("comfy/upscale_models/4x.pth", "upscale", ""),
            ("ultralytics/bbox/face.pt", "detector", "bbox"),
            ("comfy/ultralytics/segm/person.pt", "detector", "segm"),
            ("comfy/ultralytics/face.pt", "detector", ""),
            ("tools/annotators/ControlNetHED.pth", "annotator", "hed"),
            // the outer kind folder wins, and a repo's own folders further down say nothing
            ("controlnet/vae/x.safetensors", "controlnet", ""),
            (
                "captioner/some.plugin/repo/vae/x.safetensors",
                "captioner",
                "",
            ),
            // a file or a folder of no known name
            ("family/frame_interpolation", "family", ""),
            ("unknown/x.safetensors", "unknown", ""),
        ] {
            assert_eq!(hint(path), (kind.to_owned(), subtype.to_owned()), "{path}");
        }
        let loose = folder_hint(RootLayout::Comfy, Path::new("vae.safetensors"));
        assert_eq!(loose.kind, None);
    }
}
