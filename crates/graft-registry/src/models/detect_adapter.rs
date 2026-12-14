//! LoRA-family rules: the adapter flavour from the tensor suffixes, the architecture from the key
//! naming and the width of the cross-attention key projection (768 inputs: SD 1.x, 2048: SDXL).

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
    cross_attn_in: Option<u64>,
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
        s.flux_diffusers |= k.starts_with("transformer.transformer_blocks.")
            || k.starts_with("transformer.single_transformer_blocks.");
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
    let (arch, why) = if s.flux_kohya || s.xlabs || (s.flux_diffusers && s.lora_ab) {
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
