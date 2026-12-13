//! ControlNet, IP-Adapter, CLIP vision and depth-annotator rules (`docs/contracts/control-media.md`
//! §3). Header only; every answer names the rule. They run before the checkpoint and transformer rules,
//! because an LDM ControlNet carries a `label_emb` and an XLabs FLUX ControlNet carries
//! `double_blocks`, and before the text-encoder rules, because a full CLIP file has a text tower too.

use super::{Detected, Header, detect::find};

const CONTROL_PREFIXES: &[&str] = &["", "control_model.", "controlnet."];

pub(super) fn detect_control(h: &Header) -> Option<Detected> {
    controlnet(h)
        .or_else(|| ipadapter(h))
        .or_else(|| clip_vision(h))
        .or_else(|| depth_annotator(h))
}

fn width(h: &Header, name: &str, dim: usize) -> Option<u64> {
    find(h, CONTROL_PREFIXES, name).and_then(|(_, t)| t.shape.get(dim).copied())
}

fn has(h: &Header, name: &str) -> bool {
    find(h, CONTROL_PREFIXES, name).is_some()
}

fn controlnet(h: &Header) -> Option<Detected> {
    let sdxl = |subtype: &str, rule: String| {
        let mut d = Detected::new("controlnet", rule).arch("sdxl");
        d.subtype = Some(subtype.into());
        d
    };
    if has(h, "controlnet_cond_embedding.conv_in.weight") {
        let union = has(h, "task_embedding") || has(h, "control_type_proj.linear_1.weight");
        return Some(match width(h, "add_embedding.linear_1.weight", 1) {
            Some(2816) if union => sdxl("sdxl_union", "diffusers ControlNet: controlnet_cond_embedding + add_embedding (2816 in) + task_embedding (union)".into()),
            Some(2816) => sdxl("sdxl", "diffusers ControlNet: controlnet_cond_embedding + add_embedding (2816 in)".into()),
            other => Detected::new("controlnet", "diffusers ControlNet without the SDXL add_embedding")
                .unsupported(format!("ControlNet for another family (add_embedding input {})", other.map_or("absent".into(), |w| w.to_string()))),
        });
    }
    if has(h, "input_hint_block.0.weight")
        && has(h, "double_blocks.0.img_attn.qkv.weight")
        && has(h, "controlnet_blocks.0.weight")
    {
        let mut d = Detected::new(
            "controlnet",
            "XLabs FLUX ControlNet: input_hint_block + double_blocks + controlnet_blocks",
        )
        .arch("flux1");
        d.subtype = Some("flux_xlabs".into());
        return Some(d);
    }
    if has(h, "input_hint_block.0.weight") && has(h, "zero_convs.0.0.weight") {
        return Some(match width(h, "label_emb.0.0.weight", 1) {
            Some(2816) => sdxl(
                "sdxl",
                "LDM ControlNet: input_hint_block + zero_convs + label_emb (2816 in)".into(),
            ),
            _ => Detected::new(
                "controlnet",
                "LDM ControlNet: input_hint_block + zero_convs, no SDXL label_emb",
            )
            .unsupported("ControlNet for SD 1.x/2.x (the prototype runs SDXL and FLUX.1)"),
        });
    }
    if has(h, "controlnet_x_embedder.weight") && has(h, "transformer_blocks.0.attn.to_q.weight") {
        let modes = has(h, "controlnet_mode_embedder.weight");
        let mut d = Detected::new(
            "controlnet",
            format!(
                "diffusers FLUX ControlNet: controlnet_x_embedder + transformer_blocks{}",
                if modes {
                    " + controlnet_mode_embedder (union)"
                } else {
                    ""
                }
            ),
        )
        .arch("flux1");
        d.subtype = Some("flux_diffusers".into());
        if modes {
            d.capabilities.push("modes".into());
        }
        return Some(d);
    }
    None
}

fn ipadapter(h: &Header) -> Option<Detected> {
    let tagged = |subtype: &str, arch: &str, rule: &str| {
        let mut d = Detected::new("ipadapter", rule).arch(arch);
        d.subtype = Some(subtype.into());
        d
    };
    if let Some(k) = h.tensor("ip_adapter.1.to_k_ip.weight") {
        let plus = h.tensor("image_proj.latents").is_some()
            && h.tensor("image_proj.proj_in.weight").is_some();
        let base = h.tensor("image_proj.proj.weight").is_some();
        return Some(match (k.shape.get(1).copied(), plus, base) {
            (Some(2048), true, _) => tagged(
                "sdxl_plus",
                "sdxl",
                "IP-Adapter plus: image_proj.latents + proj_in + to_k_ip (2048 in)",
            ),
            (Some(2048), false, true) => tagged(
                "sdxl_base",
                "sdxl",
                "IP-Adapter: image_proj.proj + to_k_ip (2048 in)",
            ),
            (w, _, _) => Detected::new("ipadapter", "IP-Adapter: ip_adapter.*.to_k_ip")
                .unsupported(format!(
                    "IP-Adapter for another family (to_k_ip input {})",
                    w.map_or("unknown".into(), |w| w.to_string())
                )),
        });
    }
    (h.tensor("double_blocks.0.processor.ip_adapter_double_stream_k_proj.weight")
        .is_some()
        && h.has_prefix("ip_adapter_proj_model."))
    .then(|| {
        tagged(
            "flux_xlabs",
            "flux1",
            "XLabs FLUX IP-Adapter: ip_adapter_double_stream_k_proj + ip_adapter_proj_model",
        )
    })
}

fn clip_vision(h: &Header) -> Option<Detected> {
    let q = h.tensor("vision_model.encoder.layers.0.self_attn.q_proj.weight")?;
    h.tensor("visual_projection.weight")?;
    let hidden = q.shape.first().copied().unwrap_or(0);
    let mut d = Detected::new(
        "clip_vision",
        format!(
            "CLIP vision model: vision_model.encoder.layers + visual_projection, hidden {hidden}"
        ),
    );
    match hidden {
        1280 => d.subtype = Some("vit_h".into()),
        1024 => d.subtype = Some("vit_l".into()),
        1664 => d.subtype = Some("vit_g".into()),
        768 => d.subtype = Some("vit_b".into()),
        _ => return Some(d.unsupported(format!("CLIP vision model with hidden size {hidden}"))),
    }
    Some(d)
}

fn depth_annotator(h: &Header) -> Option<Detected> {
    let hf = h
        .tensor("backbone.embeddings.patch_embeddings.projection.weight")
        .is_some()
        && (h.has_prefix("neck.") || h.has_prefix("head."));
    let original =
        h.tensor("pretrained.blocks.0.attn.qkv.weight").is_some() && h.has_prefix("depth_head.");
    let rule = match (hf, original) {
        (true, _) => {
            "Depth Anything V2 (Hugging Face layout): backbone patch embeddings + neck/head"
        }
        (false, true) => "Depth Anything V2 (original layout): pretrained.blocks + depth_head",
        _ => return None,
    };
    let mut d = Detected::new("annotator", rule);
    d.subtype = Some("depth_anything_v2".into());
    Some(d)
}
