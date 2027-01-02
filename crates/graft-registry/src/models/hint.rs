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
    /// The file belongs to the built-in assistant ([`ASSISTANT_FOLDERS`]).
    pub assistant: bool,
}

/// The folders below `llm/` the assistant's downloads go to, one per model of its list (the ids in graft-assistant's
/// models.toml, held equal by a test there). Their files are language models, whatever else their headers fit: a Qwen3.5 9B
/// would otherwise fill the text encoder inputs of workflows. A file of any other folder is what it was before.
pub const ASSISTANT_FOLDERS: &[&str] = &[
    "qwen4-35b-a3b",
    "qwen3.8-27b",
    "qwen3.5-9b-q8",
    "gemma-4-12b",
    "qwen3.5-9b",
    "qwen3.5-4b",
];

/// The folder that files of a kind go into, where it is not called like the kind: [`kind_folder`] the other way round.
pub(super) const KIND_FOLDERS: &[(&str, &str)] = &[
    ("checkpoint", "checkpoints"),
    ("diffusion_model", "diffusion_models"),
    ("vae", "vae"),
    ("lora", "loras"),
    ("text_encoder", "text_encoders"),
    ("upscale", "upscale_models"),
    ("sam", "sams"),
    ("lut", "luts"),
    ("controlnet", "controlnet"),
    ("ipadapter", "ipadapter"),
    ("clip_vision", "clip_vision"),
    ("embedding", "embeddings"),
    ("face_restore", "facerestore_models"),
    ("style_model", "style_models"),
    ("audio_encoder", "audio_encoders"),
    ("vocoder", "vocoders"),
    ("audio_vae", "audio_vae"),
    ("latent_upscaler", "latent_upscale_models"),
    ("model_patch", "model_patches"),
    ("stem_separator", "stem_separators"),
    ("tts", "tts"),
    ("restoration", "restoration_models"),
    ("frame_interp", "frame_interpolation"),
    ("mesh_model", "mesh_models"),
    ("segmenter", "segmenters"),
    ("matting", "matting"),
    ("captioner", "captioners"),
    ("identity_adapter", "identity"),
    ("annotator", "annotators"),
    ("detector", "ultralytics"),
];

pub(super) fn folder_for(kind: &str) -> Option<&'static str> {
    let mut all = KIND_FOLDERS.iter();
    all.find(|(k, _)| *k == kind).map(|(_, folder)| *folder)
}

/// Whether the file lies in `llm/<id>/`, at the root or below other folders.
fn is_assistants(relative: &Path) -> bool {
    let folders: Vec<&str> = (relative.parent().into_iter())
        .flat_map(Path::components)
        .filter_map(|c| c.as_os_str().to_str())
        .collect();
    matches!(folders.as_slice(), [.., "llm", id] if ASSISTANT_FOLDERS.contains(id))
}

/// The hint for a root-relative path.
pub(crate) fn folder_hint(layout: RootLayout, relative: &Path) -> FolderHint {
    FolderHint {
        name: relative
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase),
        assistant: is_assistants(relative),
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
            ..FolderHint::default()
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
            ..FolderHint::default()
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
            hunyuan3d_release(relative)
                .then_some("hunyuan3d")
                .or_else(|| sharp_release(relative).then_some("sharp"))
                .or_else(|| flito_release(relative).then_some("flito")),
        ),
        "segmenters" => ("segmenter", None),
        "matting" => ("matting", None),
        "captioners" => ("captioner", None),
        "identity" | "instantid" => ("identity_adapter", None),
        "annotators" => {
            return Some(FolderHint {
                kind: Some("annotator".into()),
                subtype: annotator_subtype(relative),
                ..FolderHint::default()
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
        ..FolderHint::default()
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

/// The pickled Apple Sharp release: a `.pt` whose file name says Sharp (`sharp_2572gikvuh.pt`, or a renamed copy such as
/// `apple-sharp.pt`).
fn sharp_release(relative: &Path) -> bool {
    let path = relative.to_string_lossy().to_ascii_lowercase();
    let file = path.rsplit(['/', '\\']).next().unwrap_or(&path);
    file.strip_suffix(".pt")
        .is_some_and(|stem| stem.split(['-', '_', ' ', '.']).any(|word| word == "sharp"))
}

/// Apple's own FLiTo release (apple/FLiTo): Lightning checkpoints named `flito_*.ckpt` (the generators) and `lito_*.ckpt` (the
/// tokenizer and its heads). Graft does not open them; it reads FLiTo from the diffusers folder.
fn flito_release(relative: &Path) -> bool {
    let path = relative.to_string_lossy().to_ascii_lowercase();
    let file = path.rsplit(['/', '\\']).next().unwrap_or(&path);
    file.strip_suffix(".ckpt")
        .is_some_and(|stem| stem.starts_with("flito_") || stem.starts_with("lito_"))
}

/// Annotator files that are never parsed take their subtype from their name (a generic name such as
/// `pytorch_model.bin` from its folder's): the ONNX pose, face and person models and the pickled edge,
/// line and segmentation models. A name that says nothing known is left unset, so pickers still offer it.
fn annotator_subtype(relative: &Path) -> Option<String> {
    let lower = |s: Option<&std::ffi::OsStr>| {
        s.and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default()
    };
    let folder = lower(relative.parent().and_then(|p| p.file_name()));
    let mut stem = lower(relative.file_stem());
    if matches!(stem.as_str(), "model" | "pytorch_model") {
        stem = folder.clone();
    }
    let has = |words: &[&str]| words.iter().any(|w| stem.contains(w));
    let sub = if lower(relative.extension()) == "onnx" {
        // InsightFace names its detectors `det_10g`, `det_500m` and its recognisers `w600k_r50`, `glintr100`.
        let face_detector = stem
            .strip_prefix("det_")
            .is_some_and(|s| s.starts_with(|c: char| c.is_ascii_digit()));
        if has(&["yunet"]) {
            "yunet"
        } else if face_detector || has(&["scrfd"]) {
            "scrfd"
        } else if has(&["arcface", "glintr", "w600k"]) {
            "arcface"
        } else if has(&["face"]) || stem.starts_with(|c: char| c.is_ascii_digit()) {
            return None; // another face model, or InsightFace's landmark models (`2d106det`, `1k3d68`)
        } else if has(&["det"]) || stem.starts_with("yolo") {
            "dwpose_det"
        } else if has(&["pose"]) || folder.contains("pose") {
            "dwpose_pose"
        } else {
            return None;
        }
    } else if has(&["pidinet"]) {
        "pidinet"
    } else if has(&["hed"]) {
        "hed"
    } else if has(&["mlsd"]) {
        "mlsd"
    } else if stem == "netg" || (has(&["lineart"]) && has(&["anime"])) {
        "lineart_anime"
    } else if stem == "sk_model2" || (has(&["lineart"]) && has(&["coarse"])) {
        "lineart_coarse"
    } else if stem == "sk_model" || has(&["lineart"]) {
        "lineart"
    } else if has(&["upernet"]) {
        "upernet"
    } else if has(&["bisenet"]) || stem == "79999_iter" {
        "bisenet"
    } else {
        return None;
    };
    Some(sub.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_in_the_folder_for_its_kind_is_of_that_kind() {
        for (kind, folder) in KIND_FOLDERS {
            let path = format!("{folder}/x.pth");
            let hint = folder_hint(RootLayout::Comfy, Path::new(&path));
            assert_eq!(hint.kind.as_deref(), Some(*kind), "{folder}");
        }
    }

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
            ("annotators/table5_pidinet.pth", "annotator", "pidinet"),
            ("annotators/mlsd_large_512_fp32.pth", "annotator", "mlsd"),
            ("annotators/netG.pth", "annotator", "lineart_anime"),
            ("annotators/lineart_anime.pth", "annotator", "lineart_anime"),
            ("annotators/sk_model.pth", "annotator", "lineart"),
            ("annotators/sk_model2.pth", "annotator", "lineart_coarse"),
            (
                "annotators/upernet-convnext-small/pytorch_model.bin",
                "annotator",
                "upernet",
            ),
            ("annotators/79999_iter.pth", "annotator", "bisenet"),
            ("annotators/yolox_l.onnx", "annotator", "dwpose_det"),
            (
                "annotators/pose/dw-ll_ucoco_384.onnx",
                "annotator",
                "dwpose_pose",
            ),
            ("annotators/scrfd_10g_bnkps.onnx", "annotator", "scrfd"),
            ("annotators/det_10g.onnx", "annotator", "scrfd"),
            ("annotators/glintr100.onnx", "annotator", "arcface"),
            ("annotators/w600k_r50.onnx", "annotator", "arcface"),
            (
                "annotators/face_detection_yunet_2023mar.onnx",
                "annotator",
                "yunet",
            ),
            // names that say nothing known, or another face model
            ("annotators/dw-ll_ucoco_384.onnx", "annotator", ""),
            ("annotators/2d106det.onnx", "annotator", ""),
            ("annotators/genderage.onnx", "annotator", ""),
            ("annotators/facedet.onnx", "annotator", ""),
            ("annotators/something.pth", "annotator", ""),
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
