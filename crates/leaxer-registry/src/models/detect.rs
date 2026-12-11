//! The detection table (`docs/contracts/types.md` §6): header-only rules that turn a tensor list
//! into kind, architecture, prediction type, dtype, capabilities and, for files the prototype cannot
//! run, an `unsupported` reason. Every answer names the rule that matched.

use super::{
    detect_adapter::detect_adapter, detect_text::detect_text_encoder, fingerprint::fingerprint, hint::FolderHint, Detected,
    FileFormat, Header, TensorMeta,
};
use crate::HeaderError;

/// Bumped whenever a rule changes; a persisted index detected under an older version is re-detected
/// (hashes are kept).
pub const DETECT_VERSION: u32 = 3;

/// Optional key prefixes of the same tensor in different packagings (full checkpoint, bare model).
const MODEL_PREFIXES: &[&str] = &["", "model.diffusion_model.", "diffusion_model.", "transformer."];
const VAE_PREFIXES: &[&str] = &["", "first_stage_model.", "vae.", "autoencoder."];

/// `name` under the first prefix that has it, with that prefix.
pub(super) fn find<'a>(h: &'a Header, prefixes: &[&'static str], name: &str) -> Option<(&'static str, &'a TensorMeta)> {
    prefixes.iter().find_map(|p| h.tensor(&format!("{p}{name}")).map(|t| (*p, t)))
}

/// Detection for a file whose header was read, or for formats that are never parsed.
pub fn detect(format: FileFormat, header: Option<&Header>, hint: &FolderHint) -> Detected {
    let Some(h) = header else { return detect_unparsed(format, hint) };
    let mut d = sdxl_checkpoint(h)
        .or_else(|| other_checkpoint(h))
        .or_else(|| flux_transformer(h))
        .or_else(|| vae(h))
        .or_else(|| detect_text_encoder(h))
        .or_else(|| detect_adapter(h))
        .unwrap_or_else(|| unrecognised(h, hint));
    d.dtype = h.dominant_dtype();
    if d.subtype.is_none() {
        d.subtype = hint.subtype.clone();
    }
    d
}

/// A file whose header is damaged or cut short (an interrupted download).
pub fn detect_unreadable(err: &HeaderError, hint: &FolderHint) -> Detected {
    let kind = hint.kind.clone().unwrap_or_else(|| "unknown".into());
    Detected::new(kind, "header unreadable").unsupported(err.to_string())
}

fn detect_unparsed(format: FileFormat, hint: &FolderHint) -> Detected {
    let kind = hint.kind.clone().unwrap_or_else(|| "unknown".into());
    let mut d = match format {
        FileFormat::Cube => Detected::new("lut", "extension .cube"),
        FileFormat::Pickle => {
            let rule = "pickle: kind from the folder (the file is never parsed)";
            let d = Detected::new(kind.as_str(), rule);
            match kind.as_str() {
                "detector" | "sam" | "upscale" => d,
                _ => d.unsupported("pickle file outside the detector, SAM and upscale folders (never parsed)"),
            }
        }
        _ => Detected::new(kind, "no header rule for this file type").unsupported("unrecognised file type"),
    };
    d.subtype = hint.subtype.clone();
    d
}

fn unrecognised(h: &Header, hint: &FolderHint) -> Detected {
    let kind = hint.kind.clone().unwrap_or_else(|| "unknown".into());
    Detected::new(kind, "no detection rule matched (kind from the folder)").unsupported(fingerprint(h))
}

/// SDXL base checkpoint: the second text encoder and a 2816-wide `label_emb` (the pooled-text +
/// size-conditioning input of the base UNet; the refiner has 2560).
fn sdxl_checkpoint(h: &Header) -> Option<Detected> {
    let clip_g = h.has_prefix("conditioner.embedders.1.model.transformer.resblocks.");
    let label = find(h, MODEL_PREFIXES, "label_emb.0.0.weight");
    let width = label.and_then(|(_, t)| t.shape.get(1).copied());
    if !clip_g {
        return (width == Some(2816)).then(|| {
            Detected::new("diffusion_model", "SDXL UNet: label_emb.0.0.weight has 2816 inputs")
                .arch("sdxl")
                .unsupported("SDXL UNet without text encoders and VAE (not a checkpoint)")
        });
    }
    let (rule, d) = match width {
        Some(2816) => ("SDXL checkpoint: conditioner.embedders.1 resblocks + label_emb (2816 inputs)", None),
        Some(w) => ("SDXL-style checkpoint, label_emb is not the base width", Some(format!("SDXL refiner or variant (label_emb has {w} inputs)"))),
        None => ("SDXL-style text encoders without a UNet", Some("no label_emb: not a full SDXL checkpoint".to_owned())),
    };
    if let Some(why) = d {
        return Some(Detected::new("checkpoint", rule).unsupported(why));
    }
    let (prediction, marker) = prediction(h);
    let mut det = Detected::new("checkpoint", format!("{rule}; {marker}")).arch("sdxl");
    det.prediction = Some(prediction.to_owned());
    // The embedded VAE (`first_stage_model.*`) gives the checkpoint's `vae` output its capabilities,
    // by the same rule as a separate SD-family VAE file.
    let (decoder, encoder, quant) = (
        h.has_prefix("first_stage_model.decoder."),
        h.has_prefix("first_stage_model.encoder."),
        h.has_prefix("first_stage_model.quant_conv."),
    );
    if decoder {
        det.capabilities.push("decoder".into());
        if encoder && quant {
            det.capabilities.push("encoder".into());
        }
        det.rule = format!("{}; embedded VAE: {}", det.rule, encoder_note(encoder, quant, "sdxl"));
    } else {
        det.rule = format!("{}; no embedded VAE", det.rule);
    }
    Some(det)
}

/// `v`, `v_ztsnr`, `edm_v` or `eps`, with the marker that decided it.
fn prediction(h: &Header) -> (&'static str, &'static str) {
    if h.tensor("edm_vpred.sigma_max").is_some() {
        ("edm_v", "marker edm_vpred.sigma_max")
    } else if h.tensor("v_pred").is_some() && h.tensor("ztsnr").is_some() {
        ("v_ztsnr", "markers v_pred + ztsnr")
    } else if h.tensor("v_pred").is_some() {
        ("v", "marker v_pred")
    } else {
        ("eps", "no v_pred marker")
    }
}

/// Checkpoints of other families (SD 1.x/2.x with a `cond_stage_model`) are recognised so the reason
/// names them; the file stays unsupported.
fn other_checkpoint(h: &Header) -> Option<Detected> {
    (h.has_prefix("model.diffusion_model.input_blocks.") && h.has_prefix("cond_stage_model."))
        .then(|| Detected::new("checkpoint", "SD 1.x/2.x checkpoint: cond_stage_model + input_blocks").unsupported("SD 1.x/2.x checkpoint (the prototype runs SDXL)"))
}

/// FLUX.1 transformer (safetensors or GGUF): dev has the guidance embedder, schnell does not; the
/// width of `img_in` separates fill (384) and the 128-wide control variants.
fn flux_transformer(h: &Header) -> Option<Detected> {
    find(h, MODEL_PREFIXES, "double_blocks.0.img_attn.qkv.weight")?;
    let in_width = find(h, MODEL_PREFIXES, "img_in.weight").and_then(|(_, t)| t.shape.get(1).copied());
    let guidance = find(h, MODEL_PREFIXES, "guidance_in.in_layer.weight").is_some();
    let d = match in_width {
        Some(384) => Detected::new("diffusion_model", "FLUX.1 transformer: img_in.weight is 384 wide (fill)").arch("flux1.fill").unsupported("FLUX.1 Fill (no prototype loader)"),
        Some(128) => Detected::new("diffusion_model", "FLUX.1 transformer: img_in.weight is 128 wide (depth/canny/kontext)")
            .arch("flux1.depth")
            .unsupported("FLUX.1 control variant with a 128-wide input (no prototype loader)"),
        _ if guidance => Detected::new("diffusion_model", "FLUX.1 transformer: double_blocks + guidance_in (dev)").arch("flux1.dev"),
        _ => Detected::new("diffusion_model", "FLUX.1 transformer: double_blocks, no guidance_in (schnell)").arch("flux1.schnell"),
    };
    Some(d)
}

/// KL autoencoders: 4 latent channels is the SD family (taken as `sdxl`), 16 the FLUX autoencoder.
fn vae(h: &Header) -> Option<Detected> {
    if h.has_prefix("model.diffusion_model.") {
        return None; // a checkpoint of some family, not a bare autoencoder
    }
    let (p, conv) = find(h, VAE_PREFIXES, "decoder.conv_in.weight")?;
    let channels = conv.shape.get(1).copied().unwrap_or(0);
    let encoder = h.has_prefix(&format!("{p}encoder."));
    let quant = h.has_prefix(&format!("{p}quant_conv."));
    let (arch, encodes, rule) = match (conv.shape.len(), channels) {
        (4, 4) if conv.shape[0] == 512 => ("sdxl", encoder && quant, "SD-family VAE: decoder.conv_in.weight [512, 4, 3, 3]"),
        (4, 16) if conv.shape[0] == 512 => ("flux1", encoder, "FLUX autoencoder: decoder.conv_in.weight [512, 16, 3, 3]"),
        _ => {
            return Some(
                Detected::new("vae", format!("autoencoder: decoder.conv_in.weight {:?}", conv.shape))
                    .unsupported(format!("autoencoder with {}-d convolutions and {channels} latent channels", conv.shape.len().saturating_sub(2))),
            )
        }
    };
    let mut d = Detected::new("vae", rule).arch(arch);
    d.capabilities.push("decoder".into());
    if encodes {
        d.capabilities.push("encoder".into());
    }
    d.rule = format!("{}; {}", d.rule, encoder_note(encoder, quant, arch));
    Some(d)
}

fn encoder_note(encoder: bool, quant: bool, arch: &str) -> &'static str {
    match (encoder, quant, arch) {
        (false, _, _) => "no encoder.* keys: decoder only",
        (true, false, "sdxl") => "encoder.* without quant_conv.*: decoder only",
        (true, _, "sdxl") => "encoder.* and quant_conv.*: can encode",
        _ => "encoder.* present: can encode",
    }
}
