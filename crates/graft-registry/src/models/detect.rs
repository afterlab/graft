//! The detection table (`docs/contracts/types.md` §6): header-only rules that turn a tensor list
//! into kind, architecture, prediction type, dtype, capabilities and, for files the prototype cannot
//! run, an `unsupported` reason. Every answer names the rule that matched.

use super::detect_plugin::PluginModelRule;
use super::{
    Detected, FileFormat, Header, TensorMeta, detect_adapter::detect_adapter,
    detect_control::detect_control, detect_text::detect_text_encoder, fingerprint::fingerprint,
    hint::FolderHint, wan::wan_lineage,
};
use crate::HeaderError;

/// Bumped whenever a rule changes; a persisted index detected under an older version is re-detected
/// (hashes are kept).
pub(crate) const DETECT_VERSION: u32 = 23;

/// Optional key prefixes of the same tensor in different packagings (full checkpoint, bare model).
const MODEL_PREFIXES: &[&str] = &[
    "",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
];
const VAE_PREFIXES: &[&str] = &["", "first_stage_model.", "vae.", "autoencoder."];

/// `name` under the first prefix that has it, with that prefix.
pub(super) fn find<'a>(
    h: &'a Header,
    prefixes: &[&'static str],
    name: &str,
) -> Option<(&'static str, &'a TensorMeta)> {
    prefixes
        .iter()
        .find_map(|p| h.tensor(&format!("{p}{name}")).map(|t| (*p, t)))
}

/// Detection for a file whose header was read, or for formats that are never parsed.
pub fn detect(format: FileFormat, header: Option<&Header>, hint: &FolderHint) -> Detected {
    detect_with(format, header, hint, &[])
}

/// [`detect`] with the rules plugins add. A file is everything a rule knows it as: a workflow keeps what it was saved
/// with, whatever rules come later. Graft's own rules come first, then the plugins' in their order.
pub(crate) fn detect_with(
    format: FileFormat,
    header: Option<&Header>,
    hint: &FolderHint,
    plugin_rules: &[PluginModelRule],
) -> Detected {
    let Some(h) = header else {
        return detect_unparsed(format, hint);
    };
    let dtype = h.dominant_dtype();
    let named = |mut d: Detected| {
        d.dtype = dtype.clone();
        flux_lineage(&mut d, hint);
        wan_lineage(&mut d, hint);
        vae_lineage(&mut d, hint);
        d.subtype = d.subtype.or_else(|| hint.subtype.clone());
        d
    };
    // The first one is right; what the others say stays for the workflows that saved it (`Detected::offered`).
    let rules = [
        detect_control,
        sdxl_checkpoint,
        sd15_checkpoint,
        other_checkpoint,
        flux_transformer,
        vae,
        detect_text_encoder,
        detect_adapter,
    ];
    let own: Vec<Detected> = rules.iter().filter_map(|r| r(h).map(named)).collect();
    let supported = own.first().is_some_and(|d| d.unsupported.is_none());
    let known = own.iter().filter(|d| supported && d.unsupported.is_none());
    // A LoRA rule names the modules a LoRA trains, which the model itself has too: it only applies to adapter files.
    let plugins = plugin_rules
        .iter()
        .filter(|r| r.spec.kind.as_str() != "lora" || is_adapter(h))
        .filter_map(|r| r.apply(h).map(named));
    let found = known.cloned().chain(plugins).reduce(Detected::and);
    if hint.assistant {
        return assistants(found, dtype);
    }
    found
        .or_else(|| own.first().cloned())
        .unwrap_or_else(|| named(unrecognised(h, hint)))
}

/// A file the assistant downloaded: a language model first. What else its header says stays, so that a workflow which
/// names the file still finds it, but no input is offered it ([`Detected::offered`]).
fn assistants(found: Option<Detected>, dtype: Option<String>) -> Detected {
    let mut d = Detected::new(Detected::LANGUAGE, "a model of the assistant (its folder)");
    d.dtype = dtype;
    d.also = found.map_or_else(Vec::new, |mut f| {
        let rest = std::mem::take(&mut f.also);
        std::iter::once(f).chain(rest).collect()
    });
    d
}

/// A file whose header is damaged or cut short (an interrupted download).
pub(crate) fn detect_unreadable(err: &HeaderError, hint: &FolderHint) -> Detected {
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
            match (kind.as_str(), hint.subtype.as_deref()) {
                ("detector" | "sam" | "upscale" | "annotator" | "face_restore", _) => d,
                // The Demucs v4 releases (htdemucs, the four htdemucs_ft files, htdemucs_6s) are pickles named by their signature,
                // read by the stems pack with an allow-listed unpickler.
                ("stems", _) if hint.name.as_deref().is_some_and(is_demucs_release) => Detected::new(
                    "stems",
                    "pickle in a stems folder named as a Demucs v4 release (<8 hex>-<8 hex>.th; never parsed here, read with an allow-listed unpickler)",
                )
                .arch("demucs"),
                // The MMAudio flow transformers are released as pickles only (`mmaudio_small_16k.pth`, `mmaudio_large_44k_v2.pth`),
                // read weights-only by the mmaudio pack; the name says the mode. Their companions in the same folder (audio VAE,
                // vocoder, Synchformer, CLIP) stay unsupported, so the picker offers only the flow transformers.
                ("mmaudio", _) if hint.name.as_deref().and_then(mmaudio_release_arch).is_some() => Detected::new(
                    "mmaudio",
                    "pickle in an mmaudio folder named as an MMAudio flow transformer release (mmaudio_<size>_<16k|44k>[_v2].pth; never parsed here, read weights-only)",
                )
                .arch(hint.name.as_deref().and_then(mmaudio_release_arch).unwrap_or_default()),
                // MOSS-SoundEffect's DAC decoder is released as a pickle only (`vae_128d_48k.pth`), read weights-only by the music pack.
                ("vae", _) if hint.name.as_deref().is_some_and(is_moss_dac) => Detected::new(
                    "vae",
                    "pickle in a vae folder named as MOSS-SoundEffect's DAC release (vae_128d_48k.pth; never parsed here; read weights-only)",
                )
                .arch("moss_sfx"),
                // SD 1.x full T2I-Adapters (the releases are pickles only), read weights-only by the control plugin
                ("controlnet", Some("t2i_adapter")) => Detected::new(
                    "controlnet",
                    "pickle in a t2i_adapter folder: SD 1.x T2I-Adapter (never parsed here; read weights-only)",
                )
                .arch("sd15"),
                // The EVA02-CLIP releases (PuLID's face encoder) are pickles only, read weights-only by the control plugin.
                ("clip_vision", _) if hint.name.as_deref().is_some_and(is_eva02_clip) => {
                    let mut d = Detected::new(
                        "clip_vision",
                        "pickle in clip_vision named EVA02-CLIP: PuLID's face encoder (never parsed here; read weights-only)",
                    );
                    d.subtype = Some("eva02_clip".into());
                    return d;
                }
                // Hunyuan3D 2.1's shape model is released as a pickled checkpoint, read weights-only by the 3D pack.
                ("mesh_model", Some("hunyuan3d")) => {
                    return Detected::new(
                        "mesh_model",
                        "pickle in mesh_models named as the Hunyuan3D 2.1 shape release (never parsed here; read weights-only)",
                    )
                    .arch("hunyuan3d");
                }
                // Apple Sharp is released as a pickle only (`sharp_2572gikvuh.pt`), read weights-only by the 3D pack.
                ("mesh_model", Some("sharp")) => {
                    return Detected::new(
                        "mesh_model",
                        "pickle in mesh_models named as the Apple Sharp release (sharp_*.pt; never parsed here; read weights-only)",
                    )
                    .arch("sharp");
                }
                // Apple's own FLiTo release is Lightning checkpoints (`flito_1step.ckpt`, `lito_new_ft_voxel.ckpt`, ...): listed as
                // FLiTo, with the reason Graft does not open them and the folder it reads instead.
                ("mesh_model", Some("flito")) => {
                    return Detected::new(
                        "mesh_model",
                        "pickle in mesh_models named as Apple's FLiTo release (flito_*.ckpt, lito_*.ckpt; never parsed)",
                    )
                    .arch("flito")
                    .unsupported(
                        "Apple's Lightning checkpoint of FLiTo (a pickle of the training state), which Graft does not open: Graft reads FLiTo from the diffusers folder flito_1step_diffusers (OzzyGT/flito_1step_diffusers on Hugging Face)",
                    );
                }
                // InstantID's adapter is released as a pickle only (`ip-adapter.bin`), read weights-only by the control plugin.
                ("identity_adapter", _) if hint.name.as_deref().is_some_and(is_instantid) => {
                    let mut d = Detected::new(
                        "identity_adapter",
                        "pickle in an identity folder named as InstantID's adapter (never parsed here; read weights-only)",
                    )
                    .arch("sdxl");
                    d.subtype = Some("instantid".into());
                    return d;
                }
                _ => d.unsupported(
                    "pickle file outside the detector, SAM, upscale, annotator, face_restore and t2i_adapter folders, and neither an EVA02-CLIP-L file in clip_vision, an InstantID adapter in identity, a Hunyuan3D 2.1 checkpoint, the Apple Sharp release or Apple's FLiTo release in mesh_models, a Demucs v4 release in stems, an MMAudio flow transformer in mmaudio nor MOSS-SoundEffect's DAC decoder in vae (never parsed)",
                ),
            }
        }
        FileFormat::Onnx => {
            let d = Detected::new(
                kind.as_str(),
                "ONNX graph: kind from the folder (never parsed; run by onnxruntime)",
            );
            if kind == "annotator" {
                d
            } else {
                d.unsupported("ONNX file outside the annotators folder")
            }
        }
        _ => Detected::new(kind, "no header rule for this file type")
            .unsupported("unrecognised file type"),
    };
    d.subtype = hint.subtype.clone();
    d
}

/// MOSS-SoundEffect v2.0's DAC decoder by the lower-cased file name: the release's `vae_128d_48k.pth`, or a name that ends in it.
fn is_moss_dac(name: &str) -> bool {
    name.ends_with("vae_128d_48k.pth")
}

/// `EVA02_CLIP_L_336_psz14_s6B.pt` and its siblings, by the lower-cased file name. The other sizes of the
/// release (B, E) are not PuLID's encoder.
fn is_eva02_clip(name: &str) -> bool {
    name.replace('-', "_").starts_with("eva02_clip_l_")
}

/// InstantID's adapter by the lower-cased file name: the release's `ip-adapter.bin`, or a name that says InstantID.
fn is_instantid(name: &str) -> bool {
    let name = name.replace(['-', '_', ' '], "");
    name.starts_with("ipadapter.") || name.contains("instantid")
}

/// A Demucs v4 release by the lower-cased file name: `<signature>-<checksum>.th`, eight hex digits each
/// (`955717e8-8726e21a.th` is htdemucs, `f7e0c4bc-ba3fe64a.th` the drums model of htdemucs_ft).
fn is_demucs_release(name: &str) -> bool {
    let hex8 = |s: &str| s.len() == 8 && s.bytes().all(|b| b.is_ascii_hexdigit());
    name.strip_suffix(".th")
        .and_then(|stem| stem.split_once('-'))
        .is_some_and(|(sig, sum)| hex8(sig) && hex8(sum))
}

/// The arch of an MMAudio flow transformer release by the lower-cased file name: `mmaudio_<size>_16k.pth` is
/// `mmaudio_16k`, `mmaudio_<size>_44k[_v2].pth` is `mmaudio_44k`. The companions (`v1-16.pth`, `best_netG.pt`, ...) are neither.
fn mmaudio_release_arch(name: &str) -> Option<&'static str> {
    let stem = name
        .strip_suffix(".pth")
        .or_else(|| name.strip_suffix(".pt"))?;
    let mut parts = stem.strip_prefix("mmaudio_")?.split('_');
    let _size = parts.next().filter(|s| !s.is_empty())?;
    match (parts.next(), parts.next(), parts.next()) {
        (Some("16k"), None | Some("v2"), None) => Some("mmaudio_16k"),
        (Some("44k"), None | Some("v2"), None) => Some("mmaudio_44k"),
        _ => None,
    }
}

/// Whether the tensor names are an adapter's (LoRA, LoKr, LoHa or weight differences).
fn is_adapter(h: &Header) -> bool {
    h.tensors.keys().any(|k| {
        // `.diff` ends a key or comes before its `_b`: the `model.diffusion_model.` prefix also holds those letters.
        ["lora_", ".lora", "_lora", "lokr_", "hada_"]
            .iter()
            .any(|w| k.contains(w))
            || k.ends_with(".diff")
            || k.ends_with(".diff_b")
    })
}

fn unrecognised(h: &Header, hint: &FolderHint) -> Detected {
    let kind = hint.kind.clone().unwrap_or_else(|| "unknown".into());
    Detected::new(kind, "no detection rule matched (kind from the folder)")
        .unsupported(fingerprint(h))
}

/// SDXL base checkpoint: the second text encoder and a 2816-wide `label_emb` (the pooled-text +
/// size-conditioning input of the base UNet; the refiner has 2560).
fn sdxl_checkpoint(h: &Header) -> Option<Detected> {
    let clip_g = h.has_prefix("conditioner.embedders.1.model.transformer.resblocks.");
    let label = find(h, MODEL_PREFIXES, "label_emb.0.0.weight");
    let width = label.and_then(|(_, t)| t.shape.get(1).copied());
    if !clip_g {
        return (width == Some(2816)).then(|| {
            Detected::new(
                "diffusion_model",
                "SDXL UNet: label_emb.0.0.weight has 2816 inputs",
            )
            .arch("sdxl")
            .unsupported("SDXL UNet without text encoders and VAE (not a checkpoint)")
        });
    }
    let (rule, d) = match width {
        Some(2816) if unet_inputs(h).is_some_and(|n| n != 4) => {
            return Some(special_unet(h, "SDXL").arch("sdxl"));
        }
        Some(2816) => (
            "SDXL checkpoint: conditioner.embedders.1 resblocks + label_emb (2816 inputs)",
            None,
        ),
        Some(w) => (
            "SDXL-style checkpoint, label_emb is not the base width",
            Some(format!(
                "SDXL refiner or variant (label_emb has {w} inputs)"
            )),
        ),
        None => (
            "SDXL-style text encoders without a UNet",
            Some("no label_emb: not a full SDXL checkpoint".to_owned()),
        ),
    };
    if let Some(why) = d {
        return Some(Detected::new("checkpoint", rule).unsupported(why));
    }
    let (prediction, marker) = prediction(h);
    let mut det = Detected::new("checkpoint", format!("{rule}; {marker}")).arch("sdxl");
    det.prediction = Some(prediction.to_owned());
    // The embedded VAE (`first_stage_model.*`) gives the checkpoint's `vae` output its capabilities,
    // by the same rule as a separate VAE file.
    if h.has_prefix("first_stage_model.decoder.") {
        let keys = EncoderKeys::of(h, "first_stage_model.");
        det.capabilities.extend(keys.capabilities());
        det.rule = format!("{}; embedded VAE: {}", det.rule, keys.note());
    } else {
        det.rule = format!("{}; no embedded VAE", det.rule);
    }
    Some(det)
}

/// Input channels of an LDM UNet: 4, or more when the model takes a mask or a picture beside the latent.
fn unet_inputs(h: &Header) -> Option<u64> {
    find(h, MODEL_PREFIXES, "input_blocks.0.0.weight").and_then(|(_, t)| t.shape.get(1).copied())
}

/// An inpainting (9 channels) or InstructPix2Pix (8) checkpoint: a plain sampler cannot feed it.
fn special_unet(h: &Header, family: &str) -> Detected {
    let n = unet_inputs(h).unwrap_or(0);
    Detected::new(
        "checkpoint",
        format!("{family} checkpoint: input_blocks.0.0.weight takes {n} channels"),
    )
    .unsupported(format!(
        "{family} inpainting or editing checkpoint (its UNet takes {n} channels; the text-to-image checkpoints run)"
    ))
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

/// SD 1.x checkpoint (LDM layout): the CLIP-L text tower under `cond_stage_model.transformer.` and a UNet
/// whose cross attention takes 768 inputs. SD 2.x files (OpenCLIP tower, 1024 inputs) fall through to
/// [`other_checkpoint`].
fn sd15_checkpoint(h: &Header) -> Option<Detected> {
    let cross = find(
        h,
        MODEL_PREFIXES,
        "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight",
    )?
    .1;
    if cross.shape.get(1) != Some(&768) || !h.has_prefix("cond_stage_model.transformer.") {
        return None;
    }
    if unet_inputs(h).is_some_and(|n| n != 4) {
        return Some(special_unet(h, "SD 1.x").arch("sd15"));
    }
    let (prediction, marker) = prediction(h);
    let mut det = Detected::new(
        "checkpoint",
        format!(
            "SD 1.x checkpoint: cond_stage_model.transformer + input_blocks, cross attention takes 768 inputs; {marker}"
        ),
    )
    .arch("sd15");
    det.prediction = Some(prediction.to_owned());
    if h.has_prefix("first_stage_model.decoder.") {
        let keys = EncoderKeys::of(h, "first_stage_model.");
        det.capabilities.extend(keys.capabilities());
        det.rule = format!("{}; embedded VAE: {}", det.rule, keys.note());
    } else {
        det.rule = format!("{}; no embedded VAE", det.rule);
    }
    Some(det)
}

/// Checkpoints of other families (SD 2.x with a `cond_stage_model`) are recognised so the reason names
/// them; the file stays unsupported.
fn other_checkpoint(h: &Header) -> Option<Detected> {
    (h.has_prefix("model.diffusion_model.input_blocks.") && h.has_prefix("cond_stage_model.")).then(
        || {
            Detected::new(
                "checkpoint",
                "SD 2.x checkpoint: cond_stage_model + input_blocks",
            )
            .unsupported(
                "SD 2.x checkpoint (OpenCLIP text tower, 1024-wide context; SD 1.x and SDXL run)",
            )
        },
    )
}

/// FLUX.1 transformer (safetensors or GGUF): dev has the guidance embedder, schnell does not; the
/// width of `img_in` separates fill (384) and the 128-wide control variants.
/// FLUX.1 transformers: 19 double and 38 single blocks of width 3072 and no shared stream
/// modulation. Other models with `double_blocks` (FLUX.2 klein: 5 / 20 blocks,
/// `double_stream_modulation_img`) are not FLUX.1 and are left to the rules that know them.
fn flux_transformer(h: &Header) -> Option<Detected> {
    let (p, qkv) = find(h, MODEL_PREFIXES, "double_blocks.0.img_attn.qkv.weight")?;
    if qkv.shape != [9216, 3072]
        || h.has_prefix(&format!("{p}double_stream_modulation_img."))
        || h.tensor(&format!("{p}double_blocks.18.img_attn.qkv.weight"))
            .is_none()
        || h.tensor(&format!("{p}double_blocks.19.img_attn.qkv.weight"))
            .is_some()
        || h.tensor(&format!("{p}single_blocks.37.linear1.weight"))
            .is_none()
        || h.tensor(&format!("{p}single_blocks.38.linear1.weight"))
            .is_some()
    {
        return None;
    }
    let in_width =
        find(h, MODEL_PREFIXES, "img_in.weight").and_then(|(_, t)| t.shape.get(1).copied());
    let guidance = find(h, MODEL_PREFIXES, "guidance_in.in_layer.weight").is_some();
    let d = match in_width {
        Some(384) => Detected::new(
            "diffusion_model",
            "FLUX.1 transformer: img_in.weight is 384 wide (fill)",
        )
        .arch("flux1.fill")
        .unsupported("FLUX.1 Fill (no prototype loader)"),
        Some(128) => Detected::new(
            "diffusion_model",
            "FLUX.1 transformer: img_in.weight is 128 wide (depth/canny)",
        )
        .arch("flux1.depth")
        .unsupported("FLUX.1 control variant with a 128-wide input (no prototype loader)"),
        _ if guidance => Detected::new(
            "diffusion_model",
            "FLUX.1 transformer: double_blocks + guidance_in (dev)",
        )
        .arch("flux1.dev"),
        _ => Detected::new(
            "diffusion_model",
            "FLUX.1 transformer: double_blocks, no guidance_in (schnell)",
        )
        .arch("flux1.schnell"),
    };
    Some(d)
}

/// FLUX.1 Krea dev and Kontext dev have exactly the shapes of FLUX.1 dev (Kontext keeps the 64-wide `img_in`: it
/// appends reference tokens instead of channels), so only the file name tells them apart.
fn flux_lineage(d: &mut Detected, hint: &FolderHint) {
    let (Some(name), true) = (
        hint.name.as_deref(),
        d.arch.as_ref().is_some_and(|a| a.as_str() == "flux1.dev"),
    ) else {
        return;
    };
    // Kontext wins when both words are in the name.
    let (arch, word) = if name.contains("kontext") {
        ("flux1.kontext", "kontext")
    } else if name.contains("krea") {
        ("flux1.krea", "krea")
    } else {
        return;
    };
    d.arch = Some(graft_types::ArchId::new(arch));
    d.rule = format!("{} (file name says {word})", d.rule);
}

/// The SD 1.x autoencoder has the SDXL one's shapes (another latent scale), and the SD 3 one FLUX.1's
/// (other latents): only the file name tells them apart.
fn vae_lineage(d: &mut Detected, hint: &FolderHint) {
    let (Some(name), "vae", Some(arch)) = (
        hint.name.as_deref(),
        d.kind.as_str(),
        d.arch.as_ref().map(|a| a.as_str().to_owned()),
    ) else {
        return;
    };
    let says = |words: &[&str]| words.iter().any(|w| name.contains(w));
    if arch == "sdxl"
        && !name.contains("xl")
        && says(&[
            "ft-mse", "ft-ema", "ft_mse", "ft_ema", "840000", "560000", "sd15", "sd1.5", "sd_1.5",
            "sd-v1", "v1-5",
        ])
    {
        d.arch = Some(graft_types::ArchId::new("sd15"));
        d.rule = format!("{} (file name says SD 1.x)", d.rule);
    } else if arch == "flux1" && says(&["sd3", "sd_3", "sd-3"]) {
        d.arch = None;
        d.unsupported = Some("SD 3 autoencoder (by the file name; the family does not run)".into());
    }
}

/// KL autoencoders: 4 latent channels is the SD family (taken as `sdxl`), 16 the FLUX autoencoder.
fn vae(h: &Header) -> Option<Detected> {
    if h.has_prefix("model.diffusion_model.") {
        return None; // a checkpoint of some family, not a bare autoencoder
    }
    let (p, conv) = find(h, VAE_PREFIXES, "decoder.conv_in.weight")?;
    let channels = conv.shape.get(1).copied().unwrap_or(0);
    let keys = EncoderKeys::of(h, p);
    let (arch, rule) = match (conv.shape.len(), channels) {
        (4, 4) if conv.shape[0] == 512 => (
            "sdxl",
            "SD-family VAE: decoder.conv_in.weight [512, 4, 3, 3]",
        ),
        (4, 16) if conv.shape[0] == 512 => (
            "flux1",
            "FLUX autoencoder: decoder.conv_in.weight [512, 16, 3, 3]",
        ),
        _ => {
            return Some(
                Detected::new(
                    "vae",
                    format!("autoencoder: decoder.conv_in.weight {:?}", conv.shape),
                )
                .unsupported(format!(
                    "autoencoder with {}-d convolutions and {channels} latent channels",
                    conv.shape.len().saturating_sub(2)
                )),
            );
        }
    };
    let mut d = Detected::new("vae", rule).arch(arch);
    d.capabilities.extend(keys.capabilities());
    d.rule = format!("{}; {}", d.rule, keys.note());
    Some(d)
}

/// The key sets that decide whether a KL autoencoder can encode. The quant conv mixes the encoder's
/// moments, so a file with `post_quant_conv.*` (the SD-family layout) needs `quant_conv.*` too; a
/// layout without quant convs at all (the FLUX autoencoder) encodes with `encoder.*` alone.
struct EncoderKeys {
    encoder: bool,
    quant: bool,
    post_quant: bool,
}

impl EncoderKeys {
    fn of(h: &Header, prefix: &str) -> Self {
        Self {
            encoder: h.has_prefix(&format!("{prefix}encoder.")),
            quant: h.has_prefix(&format!("{prefix}quant_conv.")),
            post_quant: h.has_prefix(&format!("{prefix}post_quant_conv.")),
        }
    }
    fn encodes(&self) -> bool {
        self.encoder && (self.quant || !self.post_quant)
    }
    fn capabilities(&self) -> Vec<String> {
        let mut caps = vec!["decoder".to_owned()];
        if self.encodes() {
            caps.push("encoder".to_owned());
        }
        caps
    }
    fn note(&self) -> &'static str {
        match (self.encoder, self.quant, self.post_quant) {
            (false, _, _) => "no encoder.* keys: decoder only",
            (true, false, true) => {
                "encoder.* and post_quant_conv.* without quant_conv.*: decoder only"
            }
            (true, true, _) => "encoder.* and quant_conv.*: can encode",
            (true, false, false) => "encoder.* and no quant convs: can encode",
        }
    }
}

#[cfg(test)]
mod pickle_tests {
    use super::*;
    use crate::models::hint::folder_hint;
    use crate::models::{ModelEntry, RootLayout};
    use std::path::Path;

    #[test]
    fn t2i_adapter_pickles_are_sd15_controlnets() {
        // at the root, and one level down (a family folder of its own)
        for path in [
            "t2i_adapter/adapter_canny.bin",
            "sd15/t2i_adapter/adapter_sketch.bin",
        ] {
            let hint = folder_hint(RootLayout::Comfy, Path::new(path));
            let d = detect(FileFormat::Pickle, None, &hint);
            assert_eq!(d.kind.as_str(), "controlnet", "{path}");
            assert_eq!(d.subtype.as_deref(), Some("t2i_adapter"), "{path}");
            assert_eq!(d.arch.as_ref().map(|a| a.as_str()), Some("sd15"), "{path}");
            assert!(d.unsupported.is_none(), "{path}");
        }
        let flat = folder_hint(
            RootLayout::Flat,
            Path::new("sd15/t2i_adapter/adapter_sketch.bin"),
        );
        assert!(
            detect(FileFormat::Pickle, None, &flat)
                .unsupported
                .is_some()
        );
        let other = folder_hint(
            RootLayout::Comfy,
            Path::new("controlnet/control_sd15_canny.pth"),
        );
        assert!(
            detect(FileFormat::Pickle, None, &other)
                .unsupported
                .is_some()
        );
    }

    /// The Demucs v4 releases in a stems folder (a release's own folder below it, as `htdemucs_ft/` holds its four
    /// files) are Demucs checkpoints; a pickle of another name there, or a release outside stems, is not.
    #[test]
    fn demucs_releases_in_a_stems_folder_are_demucs() {
        for path in [
            "stems/955717e8-8726e21a.th",
            "stems/htdemucs/955717e8-8726e21a.th",
            "stems/htdemucs_ft/f7e0c4bc-ba3fe64a.th",
            "stems/htdemucs_6s/5c90dfd2-34c22ccb.th",
        ] {
            let d = detect(
                FileFormat::Pickle,
                None,
                &folder_hint(RootLayout::Comfy, Path::new(path)),
            );
            assert_eq!(d.kind.as_str(), "stems", "{path}");
            assert_eq!(
                d.arch.as_ref().map(|a| a.as_str()),
                Some("demucs"),
                "{path}"
            );
            assert!(d.unsupported.is_none(), "{path}");
        }
        for path in [
            "stems/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "stems/htdemucs/model.th",
            "upscale/955717e8-8726e21a.th",
        ] {
            let d = detect(
                FileFormat::Pickle,
                None,
                &folder_hint(RootLayout::Comfy, Path::new(path)),
            );
            assert!(
                d.arch.as_ref().is_none_or(|a| a.as_str() != "demucs"),
                "{path}"
            );
        }
        assert_eq!(FileFormat::from_extension("th"), Some(FileFormat::Pickle));
    }

    /// The MMAudio flow transformer releases in an mmaudio folder take their arch from the name; the companion pickles
    /// next to them (audio VAE, vocoder, Synchformer, CLIP) and a release outside mmaudio stay unsupported.
    #[test]
    fn mmaudio_releases_in_an_mmaudio_folder_are_mmaudio() {
        for (path, arch) in [
            ("mmaudio/mmaudio_small_16k.pth", "mmaudio_16k"),
            ("mmaudio/mmaudio_small_44k.pth", "mmaudio_44k"),
            ("mmaudio/mmaudio_medium_44k.pth", "mmaudio_44k"),
            ("mmaudio/mmaudio_large_44k_v2.pth", "mmaudio_44k"),
        ] {
            let d = detect(
                FileFormat::Pickle,
                None,
                &folder_hint(RootLayout::Comfy, Path::new(path)),
            );
            assert_eq!(d.kind.as_str(), "mmaudio", "{path}");
            assert_eq!(d.arch.as_ref().map(|a| a.as_str()), Some(arch), "{path}");
            assert!(d.unsupported.is_none(), "{path}");
        }
        for path in [
            "mmaudio/v1-16.pth",
            "mmaudio/v1-44.pth",
            "mmaudio/best_netG.pt",
            "mmaudio/synchformer_state_dict.pth",
            "mmaudio/open_clip_pytorch_model.bin",
            "mmaudio/bigvgan_v2_44khz_128band_512x/bigvgan_generator.pt",
            "mmaudio/mmaudio_small_32k.pth",
            "upscale/mmaudio_small_16k.pth",
        ] {
            let d = detect(
                FileFormat::Pickle,
                None,
                &folder_hint(RootLayout::Comfy, Path::new(path)),
            );
            assert!(
                d.arch.is_none() && (d.kind.as_str() != "mmaudio" || d.unsupported.is_some()),
                "{path}: {d:?}"
            );
        }
    }

    /// MOSS-SoundEffect's DAC decoder in a vae folder is a vae of its own arch; another pickle there, or the file in another folder, is not.
    #[test]
    fn the_moss_soundeffect_dac_pickle_in_a_vae_folder_is_its_vae() {
        for path in [
            "vae/vae_128d_48k.pth",
            "vae/moss_soundeffect_v2_vae_128d_48k.pth",
            "extra/vae/moss_soundeffect_v2_vae_128d_48k.pth",
        ] {
            let d = detect(
                FileFormat::Pickle,
                None,
                &folder_hint(RootLayout::Comfy, Path::new(path)),
            );
            assert_eq!(d.kind.as_str(), "vae", "{path}");
            assert_eq!(
                d.arch.as_ref().map(|a| a.as_str()),
                Some("moss_sfx"),
                "{path}"
            );
            assert!(d.unsupported.is_none(), "{path}");
        }
        for path in ["vae/other.pth", "vae/vae_128d_48k.pt"] {
            let d = detect(
                FileFormat::Pickle,
                None,
                &folder_hint(RootLayout::Comfy, Path::new(path)),
            );
            assert!(d.arch.is_none() && d.unsupported.is_some(), "{path}: {d:?}");
        }
        let elsewhere = detect(
            FileFormat::Pickle,
            None,
            &folder_hint(RootLayout::Comfy, Path::new("upscale/vae_128d_48k.pth")),
        );
        assert!(elsewhere.arch.is_none() && elsewhere.kind.as_str() != "vae");
    }

    /// The Hunyuan3D 2.1 shape release as its repo names it, renamed, and loose in the folder; its separate
    /// autoencoder and other pickles there stay unsupported, and so does the release in another folder.
    #[test]
    fn the_hunyuan3d_checkpoint_in_mesh_models_is_a_shape_model() {
        for path in [
            "mesh_models/hunyuan3d-dit-v2-1/model.fp16.ckpt",
            "mesh_models/model.fp16.ckpt",
            "mesh_models/Hunyuan_3D_v2.1.ckpt",
            "3d/mesh_models/hunyuan3d-2.1.ckpt",
        ] {
            let d = entry(path).detected;
            assert_eq!(d.kind.as_str(), "mesh_model", "{path}");
            assert_eq!(
                d.arch.as_ref().map(|a| a.as_str()),
                Some("hunyuan3d"),
                "{path}"
            );
            assert!(d.unsupported.is_none(), "{path}");
        }
        for path in [
            "mesh_models/hunyuan3d-vae-v2-1/model.fp16.ckpt",
            "mesh_models/other.ckpt",
            "mesh_models/hunyuan3d-2.1.pt",
            "checkpoints/hunyuan3d-dit-v2-1/model.fp16.ckpt",
        ] {
            assert!(entry(path).detected.unsupported.is_some(), "{path}");
        }
    }

    /// The Apple Sharp release as Apple names it and renamed copies whose name says Sharp; another pickle there, a Sharp file
    /// of another format, and the release in another folder stay unsupported.
    #[test]
    fn the_sharp_release_in_mesh_models_is_a_sharp_model() {
        for path in [
            "mesh_models/sharp_2572gikvuh.pt",
            "3d/mesh_models/Apple-Sharp.pt",
            "mesh_models/sharp/sharp_2572gikvuh.pt",
        ] {
            let d = entry(path).detected;
            assert_eq!(d.kind.as_str(), "mesh_model", "{path}");
            assert_eq!(d.arch.as_ref().map(|a| a.as_str()), Some("sharp"), "{path}");
            assert!(d.unsupported.is_none(), "{path}");
        }
        for path in [
            "mesh_models/sharpness.pt",
            "mesh_models/sharp_2572gikvuh.ckpt",
            "checkpoints/sharp_2572gikvuh.pt",
            "mesh_models/model.pt",
        ] {
            let d = entry(path).detected;
            assert!(
                d.unsupported.is_some() || d.arch.as_ref().map(|a| a.as_str()) != Some("sharp"),
                "{path}"
            );
        }
    }

    /// Apple's FLiTo release files in mesh_models are FLiTo, refused with the folder Graft reads; the same names elsewhere, or
    /// other pickles there, are not FLiTo.
    #[test]
    fn apples_flito_checkpoints_in_mesh_models_name_the_folder_graft_reads() {
        for path in [
            "mesh_models/flito_1step.ckpt",
            "mesh_models/apple/flito_4step_dmdinit.ckpt",
            "mesh_models/lito_new_ft_voxel.ckpt",
            "3d/mesh_models/lito_ovoxel_head.ckpt",
        ] {
            let d = entry(path).detected;
            assert_eq!(d.kind.as_str(), "mesh_model", "{path}");
            assert_eq!(d.arch.as_ref().map(|a| a.as_str()), Some("flito"), "{path}");
            let why = d.unsupported.as_deref().unwrap_or_default();
            assert!(why.contains("flito_1step_diffusers"), "{path}: {why}");
        }
        for path in [
            "checkpoints/flito_1step.ckpt",
            "mesh_models/flito_1step.pt",
            "mesh_models/model.ckpt",
            "mesh_models/myflito.ckpt",
        ] {
            let d = entry(path).detected;
            assert_ne!(d.arch.as_ref().map(|a| a.as_str()), Some("flito"), "{path}");
        }
    }

    fn entry(path: &str) -> ModelEntry {
        let hint = folder_hint(RootLayout::Comfy, Path::new(path));
        ModelEntry {
            path: path.into(),
            name: path.into(),
            size: 1,
            mtime_ns: 0,
            sha256: None,
            format: FileFormat::Pickle,
            detected: detect(FileFormat::Pickle, None, &hint),
            folder: None,
        }
    }

    #[test]
    fn eva02_clip_pickles_fill_the_pulid_slot() {
        let eva = entry("clip_vision/EVA02_CLIP_L_336_psz14_s6B.pt");
        assert_eq!(eva.detected.kind.as_str(), "clip_vision");
        assert_eq!(eva.detected.subtype.as_deref(), Some("eva02_clip"));
        assert!(eva.detected.unsupported.is_none());
        // any other pickle there, and the same file elsewhere, stays unsupported
        for path in [
            "clip_vision/pytorch_model.bin",
            "clip_vision/EVA02_CLIP_B_psz16_s8B.pt",
            "checkpoints/EVA02_CLIP_L_336_psz14_s6B.pt",
        ] {
            assert!(entry(path).detected.unsupported.is_some(), "{path}");
        }
        for example in ["sdxl-pulid", "flux-pulid"] {
            let file = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("../../examples/{example}.graft"));
            let text = std::fs::read_to_string(&file).expect("the example");
            let mut graph: graft_graph::GraphDoc = serde_json::from_str(&text).expect("a graph");
            crate::fill_open_slots(
                &mut graph,
                &[entry("clip_vision/pytorch_model.bin"), eva.clone()],
            );
            let filled = serde_json::to_string(&graph).expect("json");
            assert!(filled.contains(&eva.name), "{example}");
            assert!(!filled.contains("*eva*"), "{example}");
        }
    }
}
