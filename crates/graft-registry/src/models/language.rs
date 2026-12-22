//! Language models the assistant can write with, told from a file's header: Qwen3, Qwen3-VL, Qwen3.5, Qwen3.8, Qwen4
//! 35B-A3B and Gemma 4 12B, with the part that writes text. Many text encoders of picture models are such models without it, or with it.

use super::{
    Detected, FileFormat, Header,
    detect::detect,
    header::{read_gguf_header, read_safetensors_header},
    hint::FolderHint,
};
use crate::HeaderError;
use std::path::{Path, PathBuf};

const KNOWN: &str = "Qwen3, Qwen3-VL, Qwen3.5, Qwen3.8, Qwen4 35B-A3B and Gemma 4 12B";

/// What the header of a language model says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LanguageModel {
    /// `Qwen3.5 9B`.
    pub title: String,
    /// The file that lets it look at pictures: its own (`mmproj*.gguf`) beside it.
    pub pictures: Option<PathBuf>,
    /// It can look at pictures, with that file or by itself.
    pub sees: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Qwen3,
    Qwen3Vl,
    /// Qwen3.8 has the same layers.
    Qwen35,
    /// Qwen4: hyper-connections, experts and sparse attention (`qwen4exp` in GGUF).
    Qwen4,
    Gemma4,
}

struct Shape {
    family: Family,
    layers: usize,
    hidden: u64,
    writes: bool,
    /// The file has its picture part in it.
    sees: bool,
}

/// What the file is, when the assistant can work with it; else a sentence that says what it is instead.
pub fn language_model(path: &Path) -> Result<LanguageModel, String> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let format = FileFormat::from_extension(extension);
    let read: fn(&Path) -> Result<Header, HeaderError> = match format {
        Some(FileFormat::Gguf) => read_gguf_header,
        Some(FileFormat::Safetensors) => read_safetensors_header,
        _ => {
            return Err(format!(
                "{name} is no language model. The assistant reads .gguf and .safetensors files."
            ));
        }
    };
    let h = read(path).map_err(|e| format!("{name} cannot be read: {e}"))?;
    if is_picture_part(&h) {
        return Err(format!(
            "{name} is the picture part of a language model. Choose the model itself, the file beside it."
        ));
    }
    let shape = match (shape_of(&h), &h.gguf) {
        (Some(shape), _) => shape,
        (None, Some(g)) if h.tensor("token_embd.weight").is_some() => {
            let what = g.name.as_ref().or(g.architecture.as_ref());
            let what = what.map_or("another model", String::as_str);
            return Err(format!(
                "{name} is {what}. The assistant works with {KNOWN}."
            ));
        }
        _ => return Err(format!("{name} is {}", other(&h, format))),
    };
    if !shape.writes {
        let title = shape.title(None);
        return Err(format!(
            "{name} is {title} without the part that writes text (a text encoder for pictures). The assistant needs the whole model."
        ));
    }
    let pictures = (h.gguf.is_some() && !shape.sees && shape.family != Family::Qwen3)
        .then(|| pictures_beside(path, shape.hidden))
        .flatten();
    let given = h.gguf.as_ref().and_then(|g| g.name.as_deref());
    Ok(LanguageModel {
        title: shape.title(given),
        sees: shape.sees || pictures.is_some(),
        pictures,
    })
}

/// What a file is that is no language model, in plain words.
fn other(h: &Header, format: Option<FileFormat>) -> String {
    let d = detect(
        format.unwrap_or(FileFormat::Other),
        Some(h),
        &FolderHint::default(),
    );
    let what = match d.kind.as_str() {
        "checkpoint" | "diffusion_model" => "a model that makes pictures, clips or sound",
        "vae" => "a VAE, which turns pictures into latents and back",
        "lora" => "a LoRA, which changes another model",
        "controlnet" => "a ControlNet, which guides a picture model",
        "text_encoder" => "a text encoder for pictures, which cannot write",
        _ => "no language model Graft knows",
    };
    format!("{what}. The assistant works with {KNOWN}.")
}

impl Shape {
    fn title(&self, given: Option<&str>) -> String {
        // The converter's name says more than the shape: a model someone trained further has one of its own.
        let given = given.map(|g| g.replace(['-', '_'], " "));
        let given = given.map(|g| g.split_whitespace().collect::<Vec<_>>().join(" "));
        // Under three letters it is a folder the converter was run in ("Hf" in Gemma 4's release), no name.
        if let Some(name) = given.filter(|g| (3..=60).contains(&g.chars().count())) {
            return name;
        }
        let size = match (self.family, self.layers, self.hidden) {
            (Family::Qwen3, 28, 1024) => "0.6B",
            (Family::Qwen3, 28, 2048) => "1.7B",
            (Family::Qwen3Vl, 28, 2048) => "2B",
            (Family::Qwen3 | Family::Qwen3Vl, 36, 2560) => "4B",
            (Family::Qwen3 | Family::Qwen3Vl, 36, 4096) => "8B",
            (Family::Qwen3, 40, 5120) => "14B",
            (Family::Qwen3 | Family::Qwen3Vl, 64, 5120) => "32B",
            (Family::Qwen35, 24, 1024) => "0.8B",
            (Family::Qwen35, 24, 2048) => "2B",
            (Family::Qwen35, 32, 2560) => "4B",
            (Family::Qwen35, 32, 4096) => "9B",
            (Family::Qwen35, 64 | 65, 5120) => return "Qwen3.8 27B".into(),
            // GGUF counts the block that guesses ahead.
            (Family::Qwen4, 40 | 41, 2048) => "35B-A3B",
            (Family::Gemma4, ..) => "12B",
            _ => "",
        };
        let family = match self.family {
            Family::Qwen3 => "Qwen3",
            Family::Qwen3Vl => "Qwen3-VL",
            Family::Qwen35 => "Qwen3.5",
            Family::Qwen4 => "Qwen4",
            Family::Gemma4 => "Gemma 4",
        };
        format!("{family} {size}").trim_end().to_owned()
    }
}

fn shape_of(h: &Header) -> Option<Shape> {
    if h.gguf.is_some() {
        gguf(h)
    } else {
        safetensors(h)
    }
}

/// Whether a model without an output layer in its file uses its word table for it, as the small releases do; the others
/// need one, and a file without it is a text encoder.
fn tied(family: Family, hidden: u64) -> bool {
    family == Family::Gemma4 || (hidden < 4096 && family != Family::Qwen4)
}

fn gguf(h: &Header) -> Option<Shape> {
    let family = match h.gguf.as_ref()?.architecture.as_deref()? {
        "qwen3" => Family::Qwen3,
        "qwen3vl" => Family::Qwen3Vl,
        "qwen35" => Family::Qwen35,
        "qwen4exp" => Family::Qwen4,
        "gemma4" => Family::Gemma4,
        _ => return None,
    };
    let hidden = *h.tensor("token_embd.weight")?.shape.get(1)?;
    if family == Family::Gemma4 && hidden != 3840 {
        return None;
    }
    Some(Shape {
        family,
        layers: layers(h, "blk."),
        hidden,
        writes: h.tensor("output.weight").is_some() || tied(family, hidden),
        sees: false,
    })
}

/// The releases and the single files of picture models: `model.layers.*`, `model.language_model.layers.*`, or bare.
fn safetensors(h: &Header) -> Option<Shape> {
    let prefix = [
        "model.language_model.",
        "language_model.model.",
        "model.",
        "",
    ]
    .into_iter()
    .find(|p| {
        h.tensor(&format!("{p}embed_tokens.weight")).is_some()
            && h.has_prefix(&format!("{p}layers.0."))
    })?;
    let has = |name: &str| h.tensor(&format!("{prefix}{name}")).is_some();
    let hidden = *(h.tensor(&format!("{prefix}embed_tokens.weight"))?.shape).get(1)?;
    let sees = ["visual.", "model.visual.", "model.embed_vision."]
        .into_iter()
        .any(|p| h.has_prefix(p));
    let family = if h.has_prefix(&format!("{prefix}layers.0.attn_hyper_connection.")) {
        Family::Qwen4
    } else if h.has_prefix(&format!("{prefix}layers.0.linear_attn.")) {
        Family::Qwen35
    } else if has("layers.0.layer_scalar") && hidden == 3840 {
        Family::Gemma4
    } else if has("layers.0.pre_feedforward_layernorm.weight")
        || !has("layers.0.self_attn.q_norm.weight")
    {
        return None;
    } else if sees {
        Family::Qwen3Vl
    } else {
        Family::Qwen3
    };
    let head = ["lm_head.weight", "model.lm_head.weight"]
        .iter()
        .any(|k| h.tensor(k).is_some());
    Some(Shape {
        family,
        layers: layers(h, &format!("{prefix}layers.")),
        hidden,
        // A file cut off after some layers (an export for a picture model) has no last norm either; Qwen4's is in its last mixer.
        writes: (has("norm.weight") || has("hyper_connection_mixer.hc_norm.weight"))
            && (head || tied(family, hidden)),
        sees,
    })
}

fn layers(h: &Header, prefix: &str) -> usize {
    let number = |k: &String| k.strip_prefix(prefix)?.split('.').next()?.parse().ok();
    h.tensors
        .keys()
        .filter_map(number)
        .max()
        .map_or(0, |n: usize| n + 1)
}

fn is_picture_part(h: &Header) -> bool {
    let arch = h.gguf.as_ref().and_then(|g| g.architecture.as_deref());
    arch == Some("clip")
}

/// The picture part beside a model: the `mmproj*.gguf` in its folder that ends in the model's width (the last layer of
/// Qwen's, the projection of Gemma's). One whose width cannot be told counts when it is the only one.
fn pictures_beside(model: &Path, hidden: u64) -> Option<PathBuf> {
    let mut parts: Vec<(PathBuf, Option<u64>)> = std::fs::read_dir(model.parent()?)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let name = name.to_ascii_lowercase();
            name.contains("mmproj") && name.ends_with(".gguf")
        })
        .filter_map(|p| {
            let h = read_gguf_header(&p).ok().filter(is_picture_part)?;
            let last = ["mm.2.weight", "mm.input_projection.weight"]
                .into_iter()
                .find_map(|name| h.tensor(name));
            let width = last.and_then(|t| t.shape.first());
            Some((p, width.copied()))
        })
        .collect();
    parts.sort();
    let fits = parts.iter().find(|(_, w)| *w == Some(hidden));
    let only = parts
        .first()
        .filter(|(_, w)| parts.len() == 1 && w.is_none());
    fits.or(only).map(|(p, _)| p.clone())
}

impl Detected {
    /// Whether a file of the index may be a language model, so that its header is worth reading for it.
    pub fn may_write(&self) -> bool {
        let of_kind = |k: &str| matches!(k, "text_encoder" | Self::LANGUAGE);
        self.identities().any(|d| of_kind(d.kind.as_str())) || self.unsupported.is_some()
    }
}

#[cfg(test)]
#[path = "language_tests.rs"]
pub(super) mod tests;
