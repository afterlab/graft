//! LoRA-family rules: the adapter flavour from the tensor suffixes, the architecture from the key
//! naming and the width of the cross-attention key projection (768 inputs: SD 1.x, 2048: SDXL).
//! Krea 2, Qwen-Image, Qwen-Image 2.1 and Ideogram 4.6 files are told apart by their own module names (the
//! families' `lora_keys.py`), with or without the `diffusion_model.` / `transformer.` / ai-toolkit prefixes
//! and in kohya's underscored form. A LoRA of the Qwen3-VL-8B text model (`text_encoders.transformer.`, the
//! Ideogram 4.6 magic prompt) is a `qwen3vl_8b` LoRA. SenseNova U1.6's step LoRAs name its generation weights
//! (`*_mot_gen`) or, in ComfyUI's files, the decoder layers of its 4096-wide language model (`layers.N.self_attn.q_proj`).

use super::{Detected, Header};

#[derive(Default)]
struct Scan {
    down: bool,
    conv_down: bool,
    loha: bool,
    lokr: bool,
    lora_ab: bool,
    xlabs: bool,
    kohya_unet: bool,
    te2: bool,
    flux_kohya: bool,
    flux_diffusers: bool,
    krea2: bool,
    qwen_image21: bool,
    qwen_image: bool,
    ideogram46: bool,
    sensenova_u16: bool,
    qwen3vl_8b: bool,
    cross_attn_in: Option<u64>,
}

/// A LoRA key without its packaging prefix, with `_` read as `.` (kohya's underscored names), split
/// into segments.
fn segments(key: &str) -> Vec<String> {
    let mut s = key;
    for p in [
        "base_model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "lora_unet_",
    ] {
        if let Some(rest) = s.strip_prefix(p) {
            s = rest;
        }
    }
    s.replace('_', ".").split('.').map(str::to_owned).collect()
}

fn is_index(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// Krea 2: `blocks.N.attn.wk|wo|gate` (its attention names; no other family uses them).
fn krea2_key(seg: &[String]) -> bool {
    seg.len() > 3
        && seg[0] == "blocks"
        && is_index(&seg[1])
        && seg[2] == "attn"
        && matches!(seg[3].as_str(), "wk" | "wo" | "gate")
}

/// Qwen-Image 2.1: the 3-way `img_mlp.gate_layer` / `proj` MLP of the step-distilled adapters, the shared `modulation.N` table, the fused `img_mlp.gate_up`, or an `img_in`
/// that is 4096 wide (Qwen-Image 20B's is 3072).
fn qwen_image21_key(seg: &[String], t: &super::TensorMeta, up: bool) -> bool {
    let at = |i: usize, s: &str| seg.get(i).is_some_and(|x| x == s);
    let gated_mlp = seg.windows(4).any(|w| {
        w[0] == "img" && w[1] == "mlp" && ((w[2] == "gate" && w[3] == "layer") || w[2] == "proj")
    });
    gated_mlp
        || (at(0, "modulation") && seg.get(1).is_some_and(|x| is_index(x)))
        || seg
            .windows(4)
            .any(|w| w[0] == "img" && w[1] == "mlp" && w[2] == "gate" && w[3] == "up")
        || (at(0, "img") && at(1, "in") && up && t.shape.first() == Some(&4096))
}

/// Ideogram 4.6: `layers.N.attention.o` (its output projection's own name), `layers.N.adaln_modulation` (lower
/// case; Z-Image writes `adaLN_modulation`), or `layers.N.attention` q / k / v / out / qkv and `feed_forward` linears 4608 wide
/// (Z-Image's are 3840).
fn ideogram46_key(seg: &[String], t: &super::TensorMeta) -> bool {
    let at = |i: usize, s: &str| seg.get(i).is_some_and(|x| x == s);
    if !(at(0, "layers") && seg.get(1).is_some_and(|x| is_index(x))) {
        return false;
    }
    let wide = t.shape.iter().any(|&d| d == 4608 || d == 3 * 4608);
    (at(2, "attention") && at(3, "o"))
        || (at(2, "adaln") && at(3, "modulation"))
        || (wide && (at(2, "attention") || (at(2, "feed") && at(3, "forward"))))
}

/// SenseNova U1.6: a generation weight of its mixture of transformers (`self_attn.q_proj_mot_gen`, `mlp_mot_gen.gate_proj`), or in
/// ComfyUI's names a decoder layer's attention or MLP projection at the root (`layers.N.self_attn.q_proj`, `layers.N.mlp.up_proj`)
/// 4096 or 12288 wide (a language model LoRA names `model.layers.N`, a text encoder's sits under `text_encoders.`).
fn sensenova_u16_key(key: &str, seg: &[String], t: &super::TensorMeta) -> bool {
    if key.contains("_mot_gen.") {
        return true;
    }
    let at = |i: usize, s: &str| seg.get(i).is_some_and(|x| x == s);
    if !(at(0, "layers") && seg.get(1).is_some_and(|x| is_index(x))) {
        return false;
    }
    let wide = t.shape.iter().any(|&d| d == 4096 || d == 12288);
    let attn = at(2, "self")
        && at(3, "attn")
        && seg
            .get(4)
            .is_some_and(|x| matches!(x.as_str(), "q" | "k" | "v" | "o"))
        && at(5, "proj");
    let mlp = at(2, "mlp")
        && seg
            .get(3)
            .is_some_and(|x| matches!(x.as_str(), "gate" | "up" | "down"))
        && at(4, "proj");
    wide && (attn || mlp)
}

/// Qwen3-VL 8B's text model or vision tower under ComfyUI's text-encoder prefix (`text_encoders.transformer.model.layers.N.self_attn`
/// / `mlp`, `text_encoders.transformer.visual.blocks.N`), 4096 wide.
fn qwen3vl_8b_key(key: &str, t: &super::TensorMeta) -> bool {
    key.strip_prefix("text_encoders.transformer.")
        .is_some_and(|rest| {
            (rest.starts_with("model.layers.")
                && (rest.contains(".self_attn.") || rest.contains(".mlp."))
                && t.shape.contains(&4096))
                || rest.starts_with("visual.")
        })
}

/// Qwen-Image (20B): 60 `transformer_blocks` of width 3072 with an `img_mlp` / `txt_mlp` each. FLUX.1 in
/// diffusers names shares `transformer_blocks.N.attn` at the same width, but has 19 of them and a `ff` MLP.
fn qwen_image_key(seg: &[String], t: &super::TensorMeta) -> bool {
    let at = |i: usize, s: &str| seg.get(i).is_some_and(|x| x == s);
    if !(at(0, "transformer") && at(1, "blocks") && t.shape.contains(&3072)) {
        return false;
    }
    let block = seg.get(2).and_then(|n| n.parse::<u32>().ok());
    let mlp = (at(3, "img") || at(3, "txt")) && at(4, "mlp") && at(5, "net");
    mlp || (at(3, "attn") && block.is_some_and(|n| n >= 19))
}

fn scan(h: &Header) -> Scan {
    let mut s = Scan::default();
    for (k, t) in &h.tensors {
        if k.ends_with(".lora_down.weight") {
            s.down = true;
            s.conv_down |= t.shape.len() == 4 && t.shape[2] > 1;
            if s.cross_attn_in.is_none() && (k.contains("attn2_to_k") || k.contains("attn2.to_k")) {
                s.cross_attn_in = t.shape.get(1).copied();
            }
        } else if k.ends_with(".lora_A.weight") {
            s.lora_ab = true;
            if s.cross_attn_in.is_none() && k.contains("attn2.to_k") {
                s.cross_attn_in = t.shape.get(1).copied();
            }
        }
        s.loha |= k.ends_with(".hada_w1_a");
        s.lokr |= k.ends_with(".lokr_w1") || k.ends_with(".lokr_w1_a");
        s.xlabs |= k.contains(".processor.") && k.contains("_lora");
        s.kohya_unet |= k.starts_with("lora_unet_");
        s.te2 |= k.starts_with("lora_te2_");
        s.flux_kohya |=
            k.starts_with("lora_unet_double_blocks_") || k.starts_with("lora_unet_single_blocks_");
        // LTX and H3 also name `transformer_blocks`; FLUX.1's are 3072 wide and have one `attn` each.
        s.flux_diffusers |= (k.starts_with("transformer.transformer_blocks.")
            || k.starts_with("transformer.single_transformer_blocks."))
            && k.contains(".attn.")
            && t.shape.contains(&3072);
        let seg = segments(k);
        let up = k.ends_with(".lora_up.weight") || k.contains(".lora_B.");
        s.krea2 |= krea2_key(&seg);
        s.qwen_image21 |= qwen_image21_key(&seg, t, up);
        s.qwen_image |= qwen_image_key(&seg, t);
        s.ideogram46 |= ideogram46_key(&seg, t);
        s.sensenova_u16 |= sensenova_u16_key(k, &seg, t);
        s.qwen3vl_8b |= qwen3vl_8b_key(k, t);
    }
    s
}

pub(super) fn detect_adapter(h: &Header) -> Option<Detected> {
    let s = scan(h);
    let adapter = if s.loha {
        "loha"
    } else if s.lokr {
        "lokr"
    } else if s.xlabs {
        "xlabs"
    } else if s.down && s.conv_down {
        "locon"
    } else if s.down {
        "kohya"
    } else if s.lora_ab {
        "diffusers"
    } else {
        return None;
    };
    let (arch, why) = if s.krea2 {
        (
            Some("krea2"),
            "Krea 2 attention keys (blocks.N.attn.wk / wo / gate)",
        )
    } else if s.qwen_image21 {
        (
            Some("qwen_image21"),
            "Qwen-Image 2.1 keys (modulation.N, img_mlp.gate_up / gate_layer or a 4096-wide img_in)",
        )
    } else if s.ideogram46 {
        (
            Some("ideogram46"),
            "Ideogram 4.6 keys (layers.N.attention.o / adaln_modulation, or 4608-wide layers.N attention / feed_forward)",
        )
    } else if s.sensenova_u16 {
        (
            Some("sensenova_u16"),
            "SenseNova U1.6 keys (*_mot_gen, or layers.N.self_attn / mlp projections 4096 wide at the root)",
        )
    } else if s.qwen3vl_8b {
        (
            Some("qwen3vl_8b"),
            "Qwen3-VL 8B text-model keys (text_encoders.transformer.model.layers / visual)",
        )
    } else if s.qwen_image {
        (
            Some("qwen_image"),
            "Qwen-Image keys (transformer_blocks of width 3072 with img_mlp / txt_mlp, or more than FLUX.1's 19)",
        )
    } else if s.flux_kohya || s.xlabs || (s.flux_diffusers && s.lora_ab) {
        (Some("flux1"), "FLUX double/single block keys")
    } else if s.te2 {
        (Some("sdxl"), "lora_te2_ keys (second text encoder)")
    } else {
        match s.cross_attn_in {
            Some(2048) => (Some("sdxl"), "cross-attention keys take 2048 inputs"),
            Some(768) => (
                Some("sd15"),
                "cross-attention keys take 768 inputs (SD 1.x)",
            ),
            _ => (None, "no architecture-specific keys"),
        }
    };
    let mut d = Detected::new("lora", format!("LoRA ({adapter}): {why}"));
    d.adapter = Some(adapter.into());
    d.arch = arch.map(graft_types::ArchId::new);
    if d.arch.is_none() {
        d.unsupported = Some(format!(
            "LoRA for an architecture the prototype does not run ({why})"
        ));
    }
    Some(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TensorMeta;

    fn header(keys: &[(&str, &[u64])]) -> Header {
        let mut h = Header::default();
        for (k, shape) in keys {
            h.tensors.insert(
                (*k).to_owned(),
                TensorMeta {
                    dtype: "BF16".into(),
                    shape: shape.to_vec(),
                },
            );
        }
        h
    }

    fn arch(keys: &[(&str, &[u64])]) -> Option<String> {
        detect_adapter(&header(keys)).and_then(|d| d.arch.map(|a| a.to_string()))
    }

    #[test]
    fn krea2_lora() {
        let keys: &[(&str, &[u64])] = &[
            (
                "diffusion_model.blocks.0.attn.wk.lora_down.weight",
                &[64, 6144],
            ),
            (
                "diffusion_model.blocks.0.attn.wk.lora_up.weight",
                &[1536, 64],
            ),
            ("diffusion_model.first.diff_b", &[6144]),
        ];
        assert_eq!(arch(keys).as_deref(), Some("krea2"));
        let kohya: &[(&str, &[u64])] =
            &[("lora_unet_blocks_3_attn_gate.lora_down.weight", &[64, 6144])];
        assert_eq!(arch(kohya).as_deref(), Some("krea2"));
    }

    #[test]
    fn qwen_image21_lora() {
        let keys: &[(&str, &[u64])] = &[
            ("diffusion_model.modulation.0.lora_down.weight", &[11, 4096]),
            (
                "diffusion_model.transformer_blocks.0.attn.to_q.lora_down.weight",
                &[145, 4096],
            ),
            (
                "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_up.weight",
                &[24576, 190],
            ),
        ];
        assert_eq!(arch(keys).as_deref(), Some("qwen_image21"));
        let peft: &[(&str, &[u64])] = &[
            ("transformer.img_in.lora_A.weight", &[16, 64]),
            ("transformer.img_in.lora_B.weight", &[4096, 16]),
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                &[16, 4096],
            ),
        ];
        assert_eq!(arch(peft).as_deref(), Some("qwen_image21"));
    }

    #[test]
    fn qwen_image21_mixed_and_step_loras() {
        // Mixed suffixes: lora_A/lora_B next to lora_down/lora_up, plus diff / diff_b entries.
        let mixed: &[(&str, &[u64])] = &[
            ("diffusion_model.txt_in.text_norm.diff", &[4096]),
            ("diffusion_model.proj_out.diff_b", &[64]),
            ("diffusion_model.proj_out.lora_A.weight", &[52, 4096]),
            ("diffusion_model.proj_out.lora_B.weight", &[64, 52]),
            (
                "diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_down.weight",
                &[190, 4096],
            ),
        ];
        assert_eq!(arch(mixed).as_deref(), Some("qwen_image21"));
        let only_diff: &[(&str, &[u64])] = &[
            ("diffusion_model.txt_in.text_norm.diff", &[4096]),
            ("diffusion_model.modulation.1.lora_A.weight", &[11, 4096]),
        ];
        assert_eq!(arch(only_diff).as_deref(), Some("qwen_image21"));
        // A 3-way gated MLP in diffusers naming, PEFT prefix, no other tell-tale key.
        let step: &[(&str, &[u64])] = &[
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                &[64, 4096],
            ),
            (
                "transformer.transformer_blocks.0.img_mlp.gate_layer.lora_A.weight",
                &[64, 4096],
            ),
            (
                "transformer.transformer_blocks.0.img_mlp.proj.lora_B.weight",
                &[12288, 64],
            ),
        ];
        assert_eq!(arch(step).as_deref(), Some("qwen_image21"));
        // Qwen-Image 20B's MLP (net.0.proj / net.2) is not this family.
        let q20: &[(&str, &[u64])] = &[
            (
                "transformer.transformer_blocks.0.img_mlp.net.0.proj.lora_A.weight",
                &[16, 3072],
            ),
            (
                "transformer.transformer_blocks.0.img_mlp.net.2.lora_B.weight",
                &[3072, 16],
            ),
        ];
        assert_ne!(arch(q20).as_deref(), Some("qwen_image21"));
    }

    #[test]
    fn qwen_image_loras_are_not_flux() {
        let bare: &[(&str, &[u64])] = &[(
            "transformer_blocks.0.img_mlp.net.0.proj.lora_down.weight",
            &[64, 3072],
        )];
        assert_eq!(arch(bare).as_deref(), Some("qwen_image"));
        let kohya: &[(&str, &[u64])] = &[(
            "lora_unet_transformer_blocks_4_txt_mlp_net_2.lora_up.weight",
            &[3072, 16],
        )];
        assert_eq!(arch(kohya), None); // an up weight alone is no LoRA
        let attention_only: &[(&str, &[u64])] = &[
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                &[16, 3072],
            ),
            (
                "transformer.transformer_blocks.59.attn.to_q.lora_A.weight",
                &[16, 3072],
            ),
        ];
        assert_eq!(arch(attention_only).as_deref(), Some("qwen_image"));
    }

    #[test]
    fn sensenova_u16_loras() {
        // ComfyUI's names (the 8-step and 4-step files): the decoder layers at the root.
        let comfy: &[(&str, &[u64])] = &[
            (
                "diffusion_model.layers.0.self_attn.q_proj.lora_down.weight",
                &[128, 4096],
            ),
            (
                "diffusion_model.layers.0.mlp.down_proj.lora_down.weight",
                &[128, 12288],
            ),
            ("diffusion_model.layers.0.mlp.down_proj.alpha", &[]),
        ];
        assert_eq!(arch(comfy).as_deref(), Some("sensenova_u16"));
        // The release's own names: the generation weights.
        let release: &[(&str, &[u64])] = &[(
            "language_model.model.layers.5.self_attn.q_proj_mot_gen.lora_down.weight",
            &[128, 4096],
        )];
        assert_eq!(arch(release).as_deref(), Some("sensenova_u16"));
        // A language model's LoRA (model.layers) and the Qwen3-VL text encoder's are not SenseNova.
        let llm: &[(&str, &[u64])] = &[(
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
            &[16, 4096],
        )];
        assert_ne!(arch(llm).as_deref(), Some("sensenova_u16"));
        let magic: &[(&str, &[u64])] = &[(
            "text_encoders.transformer.model.layers.0.self_attn.q_proj.lora_A.weight",
            &[16, 4096],
        )];
        assert_eq!(arch(magic).as_deref(), Some("qwen3vl_8b"));
    }

    #[test]
    fn ideogram46_loras() {
        // diffusers / PEFT (the 2-step DMD2 LoRA: attention only).
        let peft: &[(&str, &[u64])] = &[
            (
                "transformer.layers.0.attention.to_q.lora_A.weight",
                &[32, 4608],
            ),
            (
                "transformer.layers.0.attention.to_out.0.lora_B.weight",
                &[4608, 32],
            ),
        ];
        assert_eq!(arch(peft).as_deref(), Some("ideogram46"));
        // ComfyUI names (fused qkv, o, adaln_modulation).
        let comfy: &[(&str, &[u64])] = &[
            (
                "diffusion_model.layers.3.attention.qkv.lora_A.weight",
                &[192, 4608],
            ),
            (
                "diffusion_model.layers.3.attention.o.lora_B.weight",
                &[4608, 64],
            ),
            (
                "diffusion_model.layers.3.adaln_modulation.lora_down.weight",
                &[16, 512],
            ),
        ];
        assert_eq!(arch(comfy).as_deref(), Some("ideogram46"));
        // Z-Image's 3840-wide layers with adaLN_modulation are not Ideogram.
        let zimage: &[(&str, &[u64])] = &[
            (
                "diffusion_model.layers.0.attention.to_q.lora_A.weight",
                &[32, 3840],
            ),
            (
                "diffusion_model.layers.0.adaLN_modulation.0.lora_A.weight",
                &[32, 256],
            ),
        ];
        assert_ne!(arch(zimage).as_deref(), Some("ideogram46"));
        // The magic prompt: a LoRA on Qwen3-VL 8B's text model and vision tower.
        let magic: &[(&str, &[u64])] = &[
            (
                "text_encoders.transformer.model.layers.0.self_attn.q_proj.lora_A.weight",
                &[128, 4096],
            ),
            (
                "text_encoders.transformer.visual.blocks.0.attn.qkv.lora_A.weight",
                &[128, 1152],
            ),
        ];
        assert_eq!(arch(magic).as_deref(), Some("qwen3vl_8b"));
    }

    #[test]
    fn other_loras_keep_their_rules() {
        let flux: &[(&str, &[u64])] = &[
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                &[16, 3072],
            ),
            (
                "transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight",
                &[16, 3072],
            ),
        ];
        assert_eq!(arch(flux).as_deref(), Some("flux1"));
        let sd15: &[(&str, &[u64])] = &[(
            "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight",
            &[8, 768],
        )];
        assert_eq!(arch(sd15).as_deref(), Some("sd15"));
    }
}
