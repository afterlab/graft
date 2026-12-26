//! Every example and template against a registry that holds all known files of every kind at once. The
//! right file of each slot sits in a folder that sorts last and the ones that must lose in folders that
//! sort first, so a pick by name order alone fails here.

use super::*;
use crate::models::{
    Detected, Header, PluginModelRule, RootLayout, TensorMeta, detect::detect_with,
    hint::folder_hint,
};
use graft_graph::loaders::{loader_of, other_loader};
use graft_types::{ModelKind, PluginName, PortSpec, Type};
use std::collections::BTreeMap;
use std::path::Path;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The header rules of the built-in plugins, from their committed manifests.
fn plugin_rules() -> Vec<PluginModelRule> {
    let mut rules = Vec::new();
    for plugin in [
        "graft-control",
        "graft-core-nodes",
        "graft-detect",
        "graft-flux2",
        "graft-hunyuan-video",
        "graft-ltx",
        "graft-media",
        "graft-restore",
    ] {
        let file = repo().join(format!("python/plugins/{plugin}/graft-plugin.json"));
        let text = std::fs::read_to_string(file).expect("a manifest");
        let manifest: serde_json::Value = serde_json::from_str(&text).expect("json");
        for rule in manifest["model_rules"].as_array().into_iter().flatten() {
            rules.push(PluginModelRule {
                plugin: PluginName::new(plugin),
                spec: serde_json::from_value(rule.clone()).expect("a rule"),
            });
        }
    }
    rules
}

/// Tensor names and shapes a fixture builds itself.
type Owned = Vec<(String, Vec<u64>)>;

type Keys<'a> = &'a [(&'a str, &'a [u64])];

fn header(keys: Keys) -> Header {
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

fn format_of(name: &str) -> FileFormat {
    let ext = name.rsplit('.').next().unwrap_or_default();
    FileFormat::from_extension(ext).unwrap_or(FileFormat::Other)
}

fn entry(name: &str, detected: Detected) -> ModelEntry {
    ModelEntry {
        path: name.into(),
        name: name.into(),
        size: 1,
        mtime_ns: 0,
        sha256: None,
        format: format_of(name),
        detected,
        folder: None,
    }
}

/// An entry as the scan detects it, from its name and (unless it is never parsed) its header.
fn scanned(rules: &[PluginModelRule], name: &str, keys: Keys) -> ModelEntry {
    // `a/vae/x` is the file `vae/x` of the root `a`.
    let relative = name.split_once('/').map_or(name, |(_, r)| r);
    let hint = folder_hint(RootLayout::Comfy, Path::new(relative));
    let h = (!keys.is_empty()).then(|| header(keys));
    entry(name, detect_with(format_of(name), h.as_ref(), &hint, rules))
}

/// An entry with a given answer: `kind arch subtype name`, `-` for none.
fn given(line: &str) -> ModelEntry {
    let mut w = line.split_whitespace();
    let mut next = || w.next().expect("four words");
    let mut d = Detected::new(next(), "given");
    let some = |s: &str| (s != "-").then(|| s.to_owned());
    d.arch = some(next()).map(graft_types::ArchId::new);
    d.subtype = some(next());
    if d.kind.as_str() == "checkpoint" {
        d.prediction = Some("eps".into());
    }
    entry(next(), d)
}

/// The 3-D autoencoders: latent width, decoder output channels, kernel depth.
fn wan_vae(z: u64, rgb: u64, t: u64) -> Vec<(&'static str, Vec<u64>)> {
    vec![
        ("decoder.conv1.weight", vec![384, z, t, 3, 3]),
        ("decoder.head.2.weight", vec![rgb, 96, t, 3, 3]),
        ("conv2.weight", vec![z, z, 1, 1, 1]),
        ("encoder.conv1.weight", vec![96, rgb, t, 3, 3]),
        ("conv1.weight", vec![2 * z, 2 * z, 1, 1, 1]),
    ]
}

/// The 2-D autoencoders: latent width, decoder width, whether there are top-level quant convs, the encoder.
fn kl_vae(z: u64, width: u64, quant: bool, encoder: bool) -> Vec<(&'static str, Vec<u64>)> {
    let mut keys = vec![("decoder.conv_in.weight", vec![width, z, 3, 3])];
    if encoder {
        keys.push(("encoder.conv_in.weight", vec![128, 3, 3, 3]));
    }
    if quant {
        keys.push(("post_quant_conv.weight", vec![z, z, 1, 1]));
        if encoder {
            keys.push(("quant_conv.weight", vec![2 * z, 2 * z, 1, 1]));
        }
    }
    if z == 32 {
        keys.push(("bn.running_mean", vec![128]));
    }
    keys
}

/// Every known autoencoder, text encoder and look-alike, read from headers.
fn vaes_and_encoders(rules: &[PluginModelRule]) -> Vec<ModelEntry> {
    let mut all = Vec::new();
    let mut vae = |name: &str, keys: Vec<(&'static str, Vec<u64>)>| {
        let keys: Vec<(&str, &[u64])> = keys.iter().map(|(k, s)| (*k, s.as_slice())).collect();
        all.push(scanned(rules, name, &keys));
    };
    vae("z/vae/qwen_image_vae.safetensors", wan_vae(16, 3, 3));
    vae(
        "a/vae/qwen_image_layered_vae.safetensors",
        wan_vae(16, 4, 3),
    );
    vae("a/vae/wan_2.1_vae.safetensors", wan_vae(16, 3, 3));
    // Marigold v2 (Comfy Tatami): the Qwen-Image layout with other weights, never the picture VAE of a workflow
    for map in ["albedo", "depth_log_stage2", "normals"] {
        vae(
            &format!("a/vae/marigold_v2_{map}_vae.safetensors"),
            wan_vae(16, 3, 3),
        );
    }
    vae(
        "a/vae/qwen_image_vae_decoder.safetensors",
        wan_vae(16, 3, 3)[..3].to_vec(),
    );
    vae("a/vae/wan2.2_vae.safetensors", wan_vae(48, 12, 3));
    vae(
        "z/vae/qwen_image_2.1_vae_bf16.safetensors",
        wan_vae(64, 4, 1),
    );
    vae("z/vae/ae.safetensors", kl_vae(16, 512, false, true));
    vae(
        "a/vae/ae_decoder_only.safetensors",
        kl_vae(16, 512, false, false),
    );
    vae("a/vae/sd3_vae.safetensors", kl_vae(16, 512, false, true));
    vae("z/vae/flux2-vae.safetensors", kl_vae(32, 512, true, true));
    vae(
        "a/vae/flux2-vae_small.safetensors",
        kl_vae(32, 384, true, true),
    );
    vae(
        "a/vae/flux2_decoder.safetensors",
        kl_vae(32, 512, false, false),
    );
    vae("z/vae/sdxl_vae.safetensors", kl_vae(4, 512, true, true));
    vae(
        "a/vae/sdxl_vae_decoder.safetensors",
        kl_vae(4, 512, true, false),
    );
    vae(
        "a/vae/vae-ft-mse-840000-ema-pruned.safetensors",
        kl_vae(4, 512, true, true),
    );
    // Tiny autoencoders have no `decoder.conv_in` and are never offered.
    for name in ["taesd", "taesdxl", "taef1", "taef2", "taew2_1"] {
        for folder in ["vae", "vae_approx"] {
            vae(
                &format!("a/{folder}/{name}.safetensors"),
                vec![("decoder.layers.1.weight", vec![64, 4, 3, 3])],
            );
        }
    }

    let q = "encoder.block.0.layer.0.SelfAttention.q.weight";
    for (name, vocab) in [
        ("z/text_encoders/t5xxl_fp16.safetensors", 32128),
        ("z/text_encoders/t5xxl_fp8_e4m3fn.safetensors", 32128),
        (
            "a/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            256_384,
        ),
    ] {
        all.push(scanned(
            rules,
            name,
            &[(q, &[4096, 4096]), ("shared.weight", &[vocab, 4096])],
        ));
    }
    for line in [
        "text_encoder - clip_l z/text_encoders/clip_l.safetensors",
        "text_encoder - t5xxl z/text_encoders/t5-v1_1-xxl-encoder-Q8_0.gguf",
        "text_encoder - qwen25vl_7b z/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
        "text_encoder - qwen25vl_3b a/text_encoders/qwen_2.5_vl_3b.safetensors",
        "text_encoder - qwen3vl_4b z/text_encoders/qwen3vl_4b_int8_convrot.safetensors",
        "text_encoder - qwen3vl_8b z/text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "text_encoder - qwen3vl_32b a/text_encoders/qwen3vl_32b.safetensors",
        "text_encoder - qwen3_06b z/text_encoders/qwen_3_06b_base.safetensors",
        "text_encoder - qwen3_4b z/text_encoders/qwen_3_4b.safetensors",
        "text_encoder - qwen3_8b z/text_encoders/qwen_3_8b_fp8mixed.safetensors",
        "text_encoder - qwen35_9b z/text_encoders/qwen3.5_9b.safetensors",
        "text_encoder - qwen35_9b a/text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.safetensors",
        "text_encoder - qwen35_9b a/text_encoders/flux-3-image-klein-pup-Q4_K_M.gguf",
        // Dust (a Qwen3.5-9B fine-tune): only the slots that name it take it, never MOSS-Image's
        "text_encoder - qwen35_9b a/text_encoders/dust-research-v1-9b_int8_convrot.safetensors",
        "text_encoder - qwen35_9b_mmproj z/text_encoders/mmproj-BF16.gguf",
        "text_encoder - mistral3_24b z/text_encoders/mistral_3_small_flux2.safetensors",
        "text_encoder - gemma3_12b a/text_encoders/gemma_3_12b.safetensors",
        "text_encoder - byt5_small a/text_encoders/byt5_small.safetensors",
    ] {
        all.push(given(line));
    }
    all
}

/// The other kinds: the file each slot wants, and the ones that sort before it.
fn others(rules: &[PluginModelRule]) -> Vec<ModelEntry> {
    let mut all: Vec<ModelEntry> = [
        "diffusion_model anima - z/anima-base-v1.0.safetensors",
        "diffusion_model anima - a/anima-turbo-v1.0.safetensors",
        "diffusion_model krea2 - z/krea2_raw.safetensors",
        "diffusion_model krea2 - z/krea2_turbo.safetensors",
        "diffusion_model moss - z/moss_image_sft.safetensors",
        "diffusion_model moss - z/moss_kromoss_v1.safetensors",
        "diffusion_model qwen_image - z/qwen-image-2512.safetensors",
        "diffusion_model qwen_image - z/qwen-image-edit-2511.safetensors",
        "diffusion_model qwen_image - a/qwen_image_edit_2509_int8_convrot.safetensors",
        "diffusion_model qwen_image.layered - a/qwen-image-layered.safetensors",
        "diffusion_model qwen_image21 - z/qwen_image_2.1.safetensors",
        "diffusion_model qwen_image21 - a/qwen_image_2.1_turbo.safetensors",
        "diffusion_model ideogram46 - z/ideogram_4.6_int8_convrot.safetensors",
        "diffusion_model ideogram46 - a/ideogram_4.6_bf16.safetensors",
        "diffusion_model sensenova_u16 - z/sensenova_u1.6_8b_mot_int8_convrot.safetensors",
        "diffusion_model sensenova_u16 - a/sensenova_u1.6_8b_mot_bf16.safetensors",
        "diffusion_model zimage - z/z_image.safetensors",
        "diffusion_model zimage - a/z_image_turbo.safetensors",
        "diffusion_model flux1.dev - z/flux1-dev.safetensors",
        "diffusion_model flux1.dev - z/flux1-dev-fp8-e4m3fn.safetensors",
        "diffusion_model flux1.dev - z/flux1-dev-Q4_K_S.gguf",
        "diffusion_model flux1.dev - z/flux1-dev-Q8_0.gguf",
        "diffusion_model flux1.schnell - a/flux1-schnell-fp8-e4m3fn.safetensors",
        "diffusion_model flux1.kontext - a/flux1-kontext-dev.safetensors",
        "diffusion_model flux1.krea - z/flux1-krea-dev.safetensors",
        "diffusion_model flux2.dev - a/flux2-dev.safetensors",
        "diffusion_model flux2.klein4b - z/flux-2-klein-4b.safetensors",
        "diffusion_model flux2.klein4b - a/flux-2-klein-base-4b.safetensors",
        "diffusion_model flux2.klein9b - z/flux-2-klein-9b.safetensors",
        "diffusion_model flux3.klein - z/flux-3-image-klein.safetensors",
        "diffusion_model flux3.base - a/flux-3-image-klein-base.safetensors",
        "checkpoint sdxl - z/sd_xl_base_1.0.safetensors",
        "checkpoint sdxl - a/sdxl_lightning_4step.safetensors",
        "checkpoint sd15 - z/v1-5-pruned-emaonly.safetensors",
        "controlnet sdxl sdxl z/instantid-identitynet/diffusion_pytorch_model.safetensors",
        "controlnet sdxl sdxl z/sdxl-canny/diffusion_pytorch_model.safetensors",
        "controlnet sdxl sdxl_union z/sdxl-union/diffusion_pytorch_model_promax.safetensors",
        "controlnet flux1 flux_diffusers z/flux-union-pro2/diffusion_pytorch_model.safetensors",
        "controlnet sd15 sd15 z/control_v11p_sd15_canny.safetensors",
        "controlnet sd15 t2i_adapter z/t2iadapter_canny_sd15v2.safetensors",
        "ipadapter sd15 sd15_base z/ip-adapter_sd15.safetensors",
        "ipadapter sd15 sd15_plus a/ip-adapter-plus_sd15.safetensors",
        "ipadapter sdxl sdxl_plus z/ip-adapter-plus_sdxl_vit-h.safetensors",
        "ipadapter sdxl sdxl_base a/ip-adapter_sdxl_vit-h.safetensors",
        "ipadapter flux1 flux_xlabs z/flux-ip-adapter.safetensors",
        "identity_adapter sdxl pulid z/pulid_v1.1.safetensors",
        "identity_adapter flux1 pulid z/pulid_flux_v0.9.1.safetensors",
        "clip_vision - vit_h z/clip_vision_h.safetensors",
        "clip_vision - vit_l z/clip-vit-large-patch14.safetensors",
        "clip_vision - vit_g a/sdxl_models/image_encoder/model.safetensors",
        "clip_vision - siglip z/sigclip_vision_patch14_384.safetensors",
        "style_model flux1 redux z/flux1-redux-dev.safetensors",
        "model_patch anima - z/anima-lllite-depth-1.safetensors",
        "model_patch anima - a/anima-lllite-pose-1.safetensors",
        "model_patch qwen_image - z/Qwen-Image-2512-Fun-Controlnet-Union.safetensors",
        "model_patch qwen_image21 - z/qwen_image_2.1_fun_controlnet_union.safetensors",
        "model_patch zimage - z/Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors",
        "lora sdxl - z/sdxl-style-one.safetensors",
        "lora sdxl - z/sdxl-style-two.safetensors",
        "lora flux1 - z/flux1_turbo_alpha.safetensors",
        "lora flux1 - a/flux1-style.safetensors",
        "lora krea2 - z/krea2_general_edit_v2.safetensors",
        "lora krea2 - z/krea2_turbo_lora.safetensors",
        "lora krea2 - a/krea2-style.safetensors",
        "lora moss - z/moss_image_edit_lora.safetensors",
        "lora moss - z/8-steps-dmd-lora.safetensors",
        "lora qwen_image - z/comfy_tatami_ao.safetensors",
        "lora qwen_image - z/comfy_tatami_basecolor.safetensors",
        "lora qwen_image - z/comfy_tatami_height.safetensors",
        "lora qwen_image - z/comfy_tatami_normal.safetensors",
        "lora qwen_image - z/comfy_tatami_roughness.safetensors",
        "lora qwen_image21 - z/qwen_image_2.1_turbo_lora.safetensors",
        "lora qwen_image21 - a/qwen_image_2.1-style.safetensors",
        "lora ideogram46 - z/ideogram-4.6-dev-dmd2-2steps.safetensors",
        "lora ideogram46 - z/ideogram46_3steps_edmd_ladd_rank_64_lora_comfyui.safetensors",
        "lora ideogram46 - z/ideogram-4.6-dev-outpaint.safetensors",
        "lora ideogram46 - z/ID4.6_Up_lora.safetensors",
        "lora qwen3vl_8b - z/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors",
        "lora sensenova_u16 - z/sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors",
        "lora sensenova_u16 - z/SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0-ComfyUI.safetensors",
        "lora zimage - z/z_image_style.safetensors",
        "annotator - depth_anything_v2 z/depth-anything-v2-small/model.safetensors",
        "annotator - - z/annotators/scrfd_10g_bnkps.onnx",
        "annotator - - z/annotators/glintr100.onnx",
        "annotator - - a/annotators/genderage.onnx",
        "annotator - - z/annotators/netG.pth",
        "annotator - - z/annotators/mlsd_large_512_fp32.pth",
        "annotator - - z/annotators/table5_pidinet.pth",
        "annotator - - z/annotators/upernet-convnext-small/pytorch_model.bin",
        "annotator - hed z/annotators/ControlNetHED.pth",
        "detector - bbox z/ultralytics/bbox/face_yolov8m.pt",
        "sam - - z/sams/sam_vit_b_01ec64.pth",
        "sam sam3 - a/sams/sam3.1/model.safetensors",
        "upscale - - z/upscale_models/RealESRGAN_x4.pth",
        "matting birefnet - z/BiRefNet/model.safetensors",
        "lut - - z/luts/Film.cube",
    ]
    .map(given)
    .into();
    let mut scan = |name: &str, keys: Keys| all.push(scanned(rules, name, keys));
    scan("z/identity/ip-adapter.bin", &[]);
    scan("z/clip_vision/EVA02_CLIP_L_336_psz14_s6B.pt", &[]);
    scan("a/clip_vision/EVA02_CLIP_B_psz16_s8B.pt", &[]);
    scan("a/clip_vision/EVA02_CLIP_L_psz14_224to336.pt", &[]);
    // Comfy Tatami's stored prompts, by the core pack's rule
    for (map, tokens) in [("albedo", 359), ("depth", 338), ("normals", 354)] {
        scan(
            &format!("z/embeddings/marigold_v2_{map}_conditioning.safetensors"),
            &[("conditioning", &[1, tokens, 3584])],
        );
    }
    let lightning = "transformer_blocks.0.img_mlp.net.2.lora_down.weight";
    scan(
        "z/loras/Qwen-Image-Lightning-8steps-V2.0.safetensors",
        &[(lightning, &[64, 3072])],
    );
    scan(
        "a/loras/Qwen-Image-Lightning-4steps-V2.0.safetensors",
        &[(lightning, &[64, 3072])],
    );
    scan(
        "z/annotators/da3-small/model.safetensors",
        &[
            (
                "model.backbone.pretrained.blocks.0.attn.qkv.weight",
                &[1152, 384],
            ),
            ("model.head.projects.0.weight", &[48, 768, 1, 1]),
        ],
    );
    scan(
        "z/annotators/Florence-2-large/model.safetensors",
        &[
            ("image_projection", &[2048, 1024]),
            (
                "vision_tower.blocks.0.0.channel_block.channel_attn.fn.qkv.weight",
                &[768, 256],
            ),
            (
                "language_model.model.decoder.layers.0.self_attn.k_proj.weight",
                &[1024, 1024],
            ),
        ],
    );
    scan(
        "z/annotators/wd-eva02-large-tagger-v3/model.safetensors",
        &[
            ("patch_embed.proj.weight", &[1024, 3, 14, 14]),
            ("blocks.0.mlp.fc1_g.weight", &[2730, 1024]),
            ("head.weight", &[10861, 1024]),
        ],
    );
    // Inpainting checkpoints take 9 channels.
    scan(
        "a/checkpoints/sd-v1-5-inpainting.safetensors",
        &[
            (
                "model.diffusion_model.input_blocks.0.0.weight",
                &[320, 9, 3, 3],
            ),
            (
                "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight",
                &[320, 768],
            ),
            (
                "cond_stage_model.transformer.text_model.final_layer_norm.weight",
                &[768],
            ),
        ],
    );
    all
}

/// A Wan transformer's header: width, input channels, whether it projects CLIP features, and its own extra tensors.
fn wan(prefix: &str, width: u64, channels: u64, clip: bool, extra: Keys) -> Owned {
    let mut keys = vec![
        ("patch_embedding.weight", vec![width, channels, 1, 2, 2]),
        ("head.modulation", vec![1, 2, width]),
        ("time_projection.1.weight", vec![6 * width, width]),
        ("text_embedding.0.weight", vec![width, 4096]),
        ("blocks.0.self_attn.q.weight", vec![width, width]),
        ("blocks.0.self_attn.k.weight", vec![width, width]),
        ("blocks.0.cross_attn.q.weight", vec![width, width]),
    ];
    if clip {
        keys.push(("img_emb.proj.1.weight", vec![1280, 1280]));
    }
    keys.extend(extra.iter().map(|(k, s)| (*k, s.to_vec())));
    keys.into_iter()
        .map(|(k, s)| (format!("{prefix}{k}"), s))
        .collect()
}

/// The Wan files, with the variant each must be detected as.
fn wan_files() -> Vec<(&'static str, &'static str, Owned)> {
    let vace = |w: u64| ("vace_patch_embedding.weight", vec![w, 96, 1, 2, 2]);
    let humo: Keys = &[("audio_proj.audio_proj_glob_1.layer.weight", &[512, 51200])];
    let talk: Keys = &[
        ("audio_proj.proj1.weight", &[512, 46080]),
        ("audio_proj.proj1_vf.weight", &[512, 73728]),
        ("blocks.0.audio_cross_attn.q_linear.weight", &[5120, 5120]),
        ("blocks.0.audio_cross_attn.kv_linear.weight", &[10240, 768]),
    ];
    let animate: Keys = &[
        ("pose_patch_embedding.weight", &[5120, 16, 1, 2, 2]),
        ("motion_encoder.dec.direction.weight", &[512, 20]),
        ("face_adapter.fuser_blocks.0.linear2.weight", &[5120, 5120]),
    ];
    let animate2: Keys = &[
        ("blocks.0.block.self_attn.q.weight", &[5120, 5120]),
        ("blocks.0.block.cross_attn.k_img.weight", &[5120, 5120]),
    ];
    let s2v: Keys = &[
        ("casual_audio_encoder.weights", &[1, 25, 1, 1]),
        ("audio_injector.injector.0.q.weight", &[5120, 5120]),
        ("frame_packer.proj.weight", &[5120, 16, 1, 2, 2]),
    ];
    let scail: Keys = &[
        ("patch_embedding_pose.weight", &[5120, 20, 1, 2, 2]),
        ("patch_embedding_mask.weight", &[5120, 28, 1, 2, 2]),
    ];
    let camera: Keys = &[("control_adapter.conv.weight", &[5120, 1536, 2, 2])];
    let control: Keys = &[("ref_conv.weight", &[5120, 16, 2, 2])];
    let control5: Keys = &[("ref_conv.weight", &[3072, 48, 2, 2])];
    let camera5: Keys = &[("control_adapter.conv.weight", &[3072, 6144, 2, 2])];
    let packed = "model.diffusion_model.";
    let (v13, v14) = (vace(1536), vace(5120));
    let (v13, v14): (Keys, Keys) = (&[(v13.0, &v13.1)], &[(v14.0, &v14.1)]);
    let a14b_t2v = wan("", 5120, 16, false, &[]);
    let a14b_i2v = wan("", 5120, 36, false, &[]);
    vec![
        (
            "wan21.t2v1_3b",
            "wan2.1_t2v_1.3B_bf16.safetensors",
            wan(packed, 1536, 16, false, &[]),
        ),
        (
            "wan21.t2v14b",
            "wan2.1_t2v_14B_fp8_scaled.safetensors",
            wan("", 5120, 16, false, &[]),
        ),
        (
            "wan21.i2v14b",
            "wan2.1_i2v_480p_14B_fp8_scaled.safetensors",
            wan("", 5120, 36, true, &[]),
        ),
        (
            "wan21.i2v14b",
            "wan2.1_i2v_720p_14B_fp16.safetensors",
            wan(packed, 5120, 36, true, &[]),
        ),
        (
            "wan21.flf2v14b",
            "wan2.1_flf2v_720p_14B_fp8_scaled.safetensors",
            wan("", 5120, 36, true, &[("img_emb.emb_pos", &[1, 514, 1280])]),
        ),
        (
            "wan21.magref14b",
            "Wan2_1-I2V-MAGREF-14B_fp8.safetensors",
            wan("", 5120, 36, true, &[]),
        ),
        (
            "wan21.fun14b",
            "Wan2.1-Fun-14B-InP_fp8.safetensors",
            wan("", 5120, 36, true, &[]),
        ),
        (
            "wan21.a14b_t2v",
            "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
            a14b_t2v.clone(),
        ),
        (
            "wan21.a14b_t2v",
            "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
            a14b_t2v.clone(),
        ),
        (
            "wan21.a14b_t2v",
            "Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
            a14b_t2v.clone(),
        ),
        (
            "wan21.a14b_t2v",
            "Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf",
            a14b_t2v,
        ),
        (
            "wan21.a14b_i2v",
            "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
            a14b_i2v.clone(),
        ),
        (
            "wan21.a14b_i2v",
            "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            a14b_i2v.clone(),
        ),
        (
            "wan21.a14b_i2v",
            "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
            a14b_i2v.clone(),
        ),
        (
            "wan21.a14b_i2v",
            "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf",
            a14b_i2v,
        ),
        (
            "wan21.vace1_3b",
            "wan2.1_vace_1.3B_fp16.safetensors",
            wan(packed, 1536, 16, false, v13),
        ),
        (
            "wan21.vace14b",
            "wan2.1_vace_14B_fp16.safetensors",
            wan("", 5120, 16, false, v14),
        ),
        (
            "wan21.vace_a14b",
            "wan2.2_fun_vace_high_noise_14B_fp8_scaled.safetensors",
            wan("", 5120, 16, false, v14),
        ),
        (
            "wan21.vace_a14b",
            "wan2.2_fun_vace_low_noise_14B_fp8_scaled.safetensors",
            wan("", 5120, 16, false, v14),
        ),
        (
            "wan21.fun_control_a14b",
            "wan2.2_fun_control_high_noise_14B_fp8_scaled.safetensors",
            wan("", 5120, 52, false, control),
        ),
        (
            "wan21.fun_control_a14b",
            "wan2.2_fun_control_low_noise_14B_fp8_scaled.safetensors",
            wan("", 5120, 52, false, control),
        ),
        (
            "wan21.fun_camera_a14b",
            "wan2.2_fun_camera_high_noise_14B_fp8_scaled.safetensors",
            wan("", 5120, 36, false, camera),
        ),
        (
            "wan21.fun_camera_a14b",
            "wan2.2_fun_camera_low_noise_14B_fp8_scaled.safetensors",
            wan("", 5120, 36, false, camera),
        ),
        (
            "wan22.fun_control5b",
            "wan2.2_fun_control_5B_bf16.safetensors",
            wan("", 3072, 148, false, control5),
        ),
        (
            "wan22.fun_camera5b",
            "wan2.2_fun_camera_5B_bf16.safetensors",
            wan("", 3072, 100, false, camera5),
        ),
        (
            "wan22.ti2v5b",
            "wan2.2_ti2v_5B_fp16.safetensors",
            wan("", 3072, 48, false, &[]),
        ),
        (
            "wan21.humo17b",
            "humo_17B_fp8_e4m3fn.safetensors",
            wan(packed, 5120, 36, false, humo),
        ),
        (
            "wan21.humo1_7b",
            "humo_1.7B_fp16.safetensors",
            wan(packed, 1536, 16, false, humo),
        ),
        (
            "wan21.scail2",
            "wan2.1_14B_SCAIL_2_fp16.safetensors",
            wan("", 5120, 20, true, scail),
        ),
        (
            "wan21.animate",
            "wan2.2_animate_14B_bf16.safetensors",
            wan("", 5120, 36, true, animate),
        ),
        (
            "wan21.animate2",
            "wan_animate_2_bf16.safetensors",
            wan("", 5120, 36, true, animate2),
        ),
        (
            "wan21.s2v",
            "wan2.2_s2v_14B_fp8_scaled.safetensors",
            wan("", 5120, 16, false, s2v),
        ),
        (
            "wan21.infinitetalk",
            "wan2.1_infinitetalk_merged_14B.safetensors",
            wan("", 5120, 36, true, talk),
        ),
    ]
}

/// A scanned file with owned keys.
fn scanned_owned(rules: &[PluginModelRule], name: &str, keys: &[(String, Vec<u64>)]) -> ModelEntry {
    let keys: Vec<(&str, &[u64])> = keys
        .iter()
        .map(|(k, s)| (k.as_str(), s.as_slice()))
        .collect();
    scanned(rules, name, &keys)
}

/// The video families. The Wan files all sit in one folder: only what a file is tells it apart.
fn video_files(rules: &[PluginModelRule]) -> Vec<ModelEntry> {
    let mut all: Vec<ModelEntry> = wan_files()
        .iter()
        .map(|(_, name, keys)| scanned_owned(rules, &format!("z/diffusion_models/{name}"), keys))
        .collect();
    let mut scan = |name: &str, keys: Keys| all.push(scanned(rules, name, keys));
    let wide: Keys = &[(
        "diffusion_model.blocks.0.self_attn.q.lora_down.weight",
        &[64, 5120],
    )];
    let kohya: Keys = &[(
        "lora_unet_blocks_0_self_attn_q.lora_down.weight",
        &[32, 5120],
    )];
    let peft: Keys = &[(
        "diffusion_model.blocks.0.self_attn.q.lora_A.weight",
        &[16, 5120],
    )];
    for (name, keys) in [
        (
            "z/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            wide,
        ),
        (
            "z/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            wide,
        ),
        (
            "a/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
            wide,
        ),
        (
            "a/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
            wide,
        ),
        ("a/loras/wan2.1_i2v_lightx2v_4step_rank64.safetensors", wide),
        ("a/loras/a14b_style_high.safetensors", kohya),
        ("a/loras/a14b_style_low.safetensors", kohya),
        ("a/loras/a_wan_style.safetensors", peft),
        (
            "z/loras/wan2.2_animate_14B_relight_lora_bf16.safetensors",
            wide,
        ),
        ("a/loras/wan2.1_SCAIL_2_relight_lora.safetensors", wide),
    ] {
        scan(name, keys);
    }
    scan(
        "a/loras/a_small_4step_wan_style.safetensors",
        &[(
            "diffusion_model.blocks.0.self_attn.q.lora_down.weight",
            &[32, 1536],
        )],
    );
    scan(
        "a/loras/a_ti2v_4step_style.safetensors",
        &[(
            "diffusion_model.blocks.0.self_attn.q.lora_down.weight",
            &[32, 3072],
        )],
    );
    scan(
        "a/loras/an_anima_4step_style.safetensors",
        &[(
            "diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight",
            &[16, 2048],
        )],
    );
    scan(
        "z/loras/ltx-2.5-ic-lora-union-control.safetensors",
        &[(
            "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight",
            &[64, 4096],
        )],
    );
    let h3: Keys = &[(
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
        &[64, 5376],
    )];
    scan("z/loras/minimax_h3_fl2v_turbo_8step.safetensors", h3);
    scan("z/loras/minimax_h3_ref2v_turbo_4step.safetensors", h3);
    scan("z/loras/minimax_h3_regenerate_2k.safetensors", h3);
    scan(
        "z/loras/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors",
        h3,
    );
    let speech = |width: u64| {
        [
            (
                "wav2vec2.feature_extractor.conv_layers.0.conv.weight",
                vec![512, 1, 10],
            ),
            (
                "wav2vec2.encoder.layers.0.attention.q_proj.weight",
                vec![width, width],
            ),
            (
                "wav2vec2.feature_projection.projection.weight",
                vec![width, 512],
            ),
        ]
        .map(|(k, s)| (k.to_owned(), s))
    };
    for (name, width) in [("large_english", 1024), ("base", 768)] {
        let name = format!("z/audio_encoders/wav2vec2_{name}.safetensors");
        all.push(scanned_owned(rules, &name, &speech(width)));
    }
    for (name, width) in [
        ("z/audio_encoders/whisper_large_v3", 1280),
        ("a/audio_encoders/whisper_base", 512),
    ] {
        let keys = [
            ("model.encoder.conv1.weight", vec![width, 128, 3]),
            ("model.encoder.conv2.weight", vec![width, width, 3]),
            ("model.encoder.embed_positions.weight", vec![1500, width]),
            ("model.encoder.layer_norm.weight", vec![width]),
        ]
        .map(|(k, s)| (k.to_owned(), s));
        all.push(scanned_owned(rules, &format!("{name}.safetensors"), &keys));
    }
    all.extend(
        [
            "text_encoder - qwen3vl_32b_h3 z/text_encoders/qwen3vl_32b_minimax_h3.safetensors",
            "text_encoder - gemma4u_12b z/text_encoders/gemma4-12b-ltx-2.5.safetensors",
            "diffusion_model h3 - z/minimax_h3_t2va.safetensors",
            "diffusion_model h3 - z/minimax_h3_ref2va.safetensors",
            "diffusion_model h3 - z/minimax_h3_fl2va_pruned-Q4_K.gguf",
            "diffusion_model h3_image - z/minimax_h3_image.safetensors",
            "vae h3_image - z/vae/minimax_h3_image_vae.safetensors",
            "vae h3 - z/vae/minimax_h3_video_vae.safetensors",
            "vae h3 - z/vae/minimax_h3_audio_vae.safetensors",
            "model_patch h3 - z/minimax_h3_fun_controlnet_union_2.0.safetensors",
            "model_patch - - z/FLUX.2-dev-Fun-Controlnet-Union.safetensors",
            "model_patch wan21.infinitetalk - z/infinitetalk_single.safetensors",
            "model_patch wan21.infinitetalk - z/infinitetalk_multi.safetensors",
            "diffusion_model ltx2 - z/ltx-2.5-distilled.safetensors",
            "diffusion_model ltx2 - a/ltx-2.5-dev.safetensors",
            "vae ltx2 - z/vae/ltx-2.5-video-vae-conv.safetensors",
            "vae ltx2 - z/vae/ltx-2.5-audio-vae.safetensors",
            "latent_upscaler ltx2 - z/ltx-2.5-spatial-upscaler-x2.safetensors",
            "latent_upscaler ltx2 - z/ltx-2.5-temporal-upscaler-x2.safetensors",
            "diffusion_model hunyuan_video15 - z/hunyuanvideo1.5_480p_t2v.safetensors",
            "diffusion_model hunyuan_video15 - z/hunyuanvideo1.5_480p_i2v_step_distilled.safetensors",
            "diffusion_model hunyuan_video15 - z/hunyuanvideo1.5_720p_sr_distilled.safetensors",
            "vae hunyuan_video15 - z/vae/hunyuanvideo15_vae.safetensors",
            "latent_upscaler hunyuan_video15 - z/hunyuanvideo15_latent_upsampler_720p.safetensors",
            "latent_upscaler hunyuan_video15 - z/hunyuanvideo15_latent_upsampler_1080p.safetensors",
            "annotator - - z/annotators/yolox_l.onnx",
            "annotator - - z/annotators/dw-ll_ucoco_384.onnx",
            "annotator - - z/annotators/yolov10m.onnx",
            "annotator - - z/annotators/vitpose-l-wholebody.onnx",
            "detector - segm z/ultralytics/segm/yolo11m-seg.pt",
            "sam - sam2 a/sams/sam2_hiera_large.safetensors",
            "diffusion_model sana_video25 - z/sana_video_2.5_fewstep_yebisu_int8.safetensors",
            "diffusion_model sana_video25 - a/SANA_Video_2.5.safetensors",
        ]
        .map(given),
    );
    // SANA-Video 2.5's text encoder as released: a Hugging Face folder.
    let mut sana_te = given("text_encoder - qwen3vl_4b z/text_encoders/sana-video-2.5-qwen3-vl-4b");
    sana_te.format = FileFormat::Folder;
    all.push(sana_te);
    // by the media pack's own rules, in a folder below the family's
    for (name, keys) in [
        (
            "rife_v4.25",
            ["blocks.0.conv0.0.0.weight", "encode.cnn0.weight"],
        ),
        (
            "film_net",
            [
                "extract.extract_sublevels.convs.0.0.conv.weight",
                "fuse.output_conv.weight",
            ],
        ),
    ] {
        let name = format!("z/restore/frame_interpolation/{name}.safetensors");
        let file = scanned(rules, &name, &keys.map(|k| (k, &[1, 1, 3, 3][..])));
        assert_eq!(file.detected.kind.as_str(), "frame_interp", "{name}");
        all.push(file);
    }
    // Loxi-Edit (0.1.3) is a folder in the release's layout, installed under the pack's name.
    let mut loxi = given("diffusion_model loxi_edit - z/diffusion_models/graft.core/loxi-edit");
    loxi.format = FileFormat::Folder;
    all.push(loxi);
    all
}

/// `(graph, node type, input, reference)` of every model slot that holds a pattern, before or after filling.
fn slots(graph: &GraphDoc) -> Vec<(String, ModelRef)> {
    let mut out = Vec::new();
    let mut collect = |nodes: &mut dyn Iterator<Item = (&graft_types::NodeId, &Node)>| {
        for (id, node) in nodes {
            for (port, input) in &node.inputs {
                if let Input::Const { value } = input
                    && let Ok(m) = serde_json::from_value::<ModelRef>(value.clone())
                {
                    out.push((format!("{id:?}.{port} ({})", node.ty), m));
                }
            }
        }
    };
    collect(&mut graph.nodes.iter());
    for sub in graph.subgraphs.values() {
        collect(&mut sub.nodes.iter());
    }
    out
}

fn graphs() -> Vec<(String, GraphDoc)> {
    let mut out = Vec::new();
    for dir in [
        "examples",
        "assets/templates",
        "python/plugins/graft-3d/examples",
        "python/plugins/graft-control/examples",
        "python/plugins/graft-hunyuan-video/examples",
        "python/plugins/graft-ltx/examples",
        "python/plugins/graft-media/examples",
        "python/plugins/graft-restore/examples",
    ] {
        for file in std::fs::read_dir(repo().join(dir)).expect("a folder") {
            let path = file.expect("an entry").path();
            if path.extension().is_some_and(|e| e == "graft") {
                let text = std::fs::read_to_string(&path).expect("a file");
                let name = path.file_stem().expect("a name").to_string_lossy();
                out.push((
                    format!("{dir}/{name}"),
                    serde_json::from_str(&text).expect("a graph"),
                ));
            }
        }
    }
    assert!(out.len() > 100, "{} graphs", out.len());
    out
}

/// The audio families (alpha.6): files and model folders as their packs detect them.
fn audio_files() -> Vec<ModelEntry> {
    let files = [
        "diffusion_model ace_step - z/diffusion_models/acestep-v15-turbo.safetensors",
        "vae ace_step - z/vae/acestep-vae.safetensors",
        "vae ace_flash - z/vae/ace-flash-decoder.safetensors",
        "diffusion_model minimax_music3 - z/diffusion_models/minimax-music3-dit.safetensors",
        "text_encoder minimax_music3 - z/text_encoders/minimax-music3-text-encoder.safetensors",
        "vae minimax_music3 - z/vae/minimax-music3-vae.safetensors",
        "diffusion_model stable_audio - z/diffusion_models/stable-audio-3-small-music.safetensors",
        "vae stable_audio - z/vae/stable-audio-3-small-music-vae.safetensors",
        "text_encoder - t5gemma_b z/text_encoders/t5gemma-b-b-ul2.safetensors",
        "diffusion_model moss_sfx - z/diffusion_models/moss_soundeffect_v2_dit.safetensors",
        "text_encoder - qwen3_1.7b z/text_encoders/moss_soundeffect_v2_qwen3_1.7b.safetensors",
        "vae moss_sfx - z/vae/moss_soundeffect_v2_vae_128d_48k.pth",
        "diffusion_model overtone - z/diffusion_models/overtone-base.safetensors",
        "diffusion_model overtone - z/diffusion_models/overtone-small.safetensors",
        "vae yue2 - z/vae/yue2-xcodec.safetensors",
        "mmaudio mmaudio_16k - z/mmaudio/mmaudio-small-16k.safetensors",
        "mmaudio mmaudio_44k - z/mmaudio/mmaudio-large-44k-v2.safetensors",
        "stems demucs - z/stems/htdemucs_ft.safetensors",
        "stems mel_band_roformer - z/stems/mel-band-roformer-vocals.safetensors",
    ];
    let folders = [
        "diffusion_model ace_flash - z/music/ace-flash",
        "llm ace_flash_lm - z/music/ace-flash-lm",
        "text_encoder ace_step - z/text_encoders/qwen3-embedding-0.6b",
        "music_model yue2 - z/music/yue2",
        "g2p_model spacy_en - z/g2p_model/spacy-en-core-web-sm",
        "stt whisper_stt - z/stt/whisper-large-v3-turbo",
        "stt cohere_stt - z/stt/cohere-transcribe-2.0",
        "tts chatterbox - z/tts/chatterbox-english",
        "tts kokoro - z/tts/kokoro-82m",
        "tts omnivoice - z/tts/omnivoice",
        "tts qwen3_tts - z/tts/qwen3-tts-0.6b-base",
        "tts voxcpm2 - z/tts/voxcpm2",
        "watermark perth - z/watermark/perth-implicit",
    ];
    let mut all: Vec<ModelEntry> = files.into_iter().map(given).collect();
    for line in folders {
        let mut e = given(line);
        e.format = FileFormat::Folder;
        all.push(e);
    }
    all
}

/// RelayVSR (alpha.7), from the headers of the released int8 files: a Wan 2.2 5B layout with a low-quality
/// projection, whose width tells the x4 model from the x2 one, and the streaming decoder. ObsSplat (0.1.3), from the
/// header of its release file: the RAFT, RVRT and decoder tensors the rule names.
fn restoration_files(rules: &[PluginModelRule]) -> Vec<ModelEntry> {
    let model = |name: &str, low: u64| {
        let keys: Keys = &[
            ("blocks.0.cross_attn.k.weight", &[3072, 3072]),
            ("blocks.0.cross_attn.k.weight_scale", &[3072, 1]),
            ("blocks.0.cross_attn.norm_k.weight", &[3072]),
            ("blocks.0.ffn.0.weight", &[14336, 3072]),
            ("blocks.0.modulation", &[1, 6, 3072]),
            ("blocks.0.self_attn.q.weight", &[3072, 3072]),
            ("blocks.29.self_attn.q.weight", &[3072, 3072]),
            ("head.head.weight", &[192, 3072]),
            ("head.modulation", &[1, 2, 3072]),
            ("lq_proj_in.conv1.weight", &[768, low, 1, 1]),
            ("lq_proj_in.linear.weight", &[3072, 3072]),
            ("patch_embedding.weight", &[3072, 48, 1, 2, 2]),
            ("positive_conditioning", &[512, 4096]),
            ("text_embedding.0.weight", &[3072, 4096]),
            ("time_embedding.0.weight", &[3072, 256]),
            ("time_projection.1.weight", &[18432, 3072]),
        ];
        scanned(rules, name, keys)
    };
    let decoder: Keys = &[
        (
            "backbone.blocks.0.attention.condition_key.weight",
            &[128, 512],
        ),
        ("condition_encoder.projection.weight", &[512, 48, 1, 1]),
        ("lr_encoder.layers.0.weight", &[64, 3, 3, 3]),
        ("residual_projection.weight", &[768, 1024]),
    ];
    let obssplat: Keys = &[
        ("decoder.inp.weight", &[192, 256, 1, 1]),
        (
            "encoder.rvrt.deform_align.backward_1.implicit.q.weight",
            &[128, 160],
        ),
        (
            "flow.raft.feature_encoder.convnormrelu.0.weight",
            &[64, 3, 7, 7],
        ),
        ("fusion.embed.0.weight", &[64, 337, 1, 1]),
    ];
    // The Kandinsky ImageSR bundles, the Kandinsky VSR bundle and VAE and the TaoMate-RefVSR folder are folders, installed
    // under the pack's name.
    let bundles = [
        "diffusion_model kandinsky_imagesr flash z/diffusion_models/graft.restore/kandinsky-imagesr-2.0-flash",
        "diffusion_model kandinsky_imagesr base z/diffusion_models/graft.restore/kandinsky-imagesr-2.0",
        "diffusion_model kandinsky_vsr - z/diffusion_models/graft.restore/kandinsky-vsr-2.0",
        "vae kandinsky_vsr_vae - z/vae/graft.restore/kandinsky-vsr-2.0-vae",
        "diffusion_model taomate_refvsr - z/diffusion_models/graft.restore/taomate-refvsr",
    ]
    .map(|line| {
        let mut e = given(line);
        e.format = FileFormat::Folder;
        e
    });
    let mut files = vec![
        model(
            "z/diffusion_models/relayvsr_x4_int8_convrot.safetensors",
            768,
        ),
        model(
            "a/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors",
            192,
        ),
        scanned(
            rules,
            "z/vae/relayvsr_flash_vae_x4_fp32.safetensors",
            decoder,
        ),
        scanned(
            rules,
            "a/vae/relayvsr_flash_vae_x2_fp32.safetensors",
            decoder,
        ),
        scanned(rules, "z/diffusion_models/obssplat.safetensors", obssplat),
    ];
    files.extend(bundles);
    files
}

/// The 3D files of alpha.7 (TRELLIS.2, Pixal3D, Hunyuan3D 2.1, later Apple Sharp and Apple FLiTo) and the face restoration pickles, as the registry names them
/// once downloaded or placed by hand: the kinds and architectures the open slots of the templates ask for.
fn mesh_and_face_files() -> Vec<ModelEntry> {
    let files = [
        "mesh_model trellis2 - z/mesh_models/ss_flow_img_dit_1_3B_64_bf16.safetensors",
        "mesh_model trellis2 - z/mesh_models/ss_dec_conv3d_16l8_fp16.safetensors",
        "mesh_model trellis2 - z/mesh_models/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
        "mesh_model trellis2 - z/mesh_models/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
        "mesh_model trellis2 - z/mesh_models/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
        "mesh_model trellis2 - z/mesh_models/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
        "mesh_model trellis2 - z/mesh_models/shape_dec_next_dc_f16c32_fp16.safetensors",
        "mesh_model trellis2 - z/mesh_models/tex_dec_next_dc_f16c32_fp16.safetensors",
        "mesh_model pixal3d - z/mesh_models/pixal3d_bf16.safetensors",
        "mesh_model pixal3d - z/mesh_models/pixal3d_multiview_bf16.safetensors",
        "mesh_model direct3d_v3 - z/mesh_models/direct3d_v3_1.1_512_bf16.safetensors",
        "mesh_model direct3d_v3 - z/mesh_models/direct3d_v3_1.1_1024_bf16.safetensors",
        "mesh_model direct3d_v3 - z/mesh_models/direct3d_v3_1.1_1536_bf16.safetensors",
        "image_encoder dinov3 - z/image_encoders/dino_v3_vit_h_bf16.safetensors",
        "image_encoder dinov3 - z/image_encoders/dino_v3_L_naf_fp32.safetensors",
        "mesh_model hunyuan3d - z/mesh_models/hunyuan_3d_v2.1.safetensors",
        "mesh_model sharp - z/mesh_models/sharp_2572gikvuh.pt",
        "diffusion_model seedvr2 3b z/diffusion_models/seedvr2_3b_fp8_e4m3fn.safetensors",
        "vae seedvr2 - z/vae/ema_vae_fp16.safetensors",
        "face_restore - - z/facerestore_models/GFPGANv1.4.pth",
        "face_restore - - z/facerestore_models/RestoreFormer++.ckpt",
        "annotator - - z/annotators/face_detection_yunet_2023mar.onnx",
        "upscale - - z/upscale_models/RealESRGAN_x4plus.pth",
        "upscale - - z/upscale_models/RealESRGAN_x2plus.pth",
        "matting birefnet - z/matting/BiRefNet.safetensors",
    ];
    let folders = [
        "image_encoder dinov3 - z/image_encoders/dinov3-vitl16",
        "image_encoder dinov2 - z/image_encoders/dinov2-giant",
        "mesh_model hunyuan3d_paint - z/mesh_models/hunyuan3d-paintpbr-v2-1",
        // where the download Unlimited-SVG (bf16) puts the release's folder
        "captioner unlimited_svg - z/captioner/graft.core/unlimited-svg",
        "mesh_model flito - z/mesh_models/flito_1step_diffusers",
    ];
    let mut all: Vec<ModelEntry> = files.into_iter().map(given).collect();
    for line in folders {
        let mut e = given(line);
        e.format = FileFormat::Folder;
        all.push(e);
    }
    all
}

/// Every file there is at once.
fn everything(rules: &[PluginModelRule]) -> Vec<ModelEntry> {
    let mut models = vaes_and_encoders(rules);
    models.extend(others(rules));
    models.extend(video_files(rules));
    models.extend(audio_files());
    models.extend(restoration_files(rules));
    models.extend(mesh_and_face_files());
    models
}

#[test]
fn every_example_and_template_takes_the_files_of_its_family() {
    let rules = plugin_rules();
    let models = everything(&rules);
    let by_name: BTreeMap<&str, &ModelEntry> =
        models.iter().map(|m| (m.name.as_str(), m)).collect();
    let mut wrong = Vec::new();
    for (name, mut graph) in graphs() {
        let before = slots(&graph);
        fill_open_slots(&mut graph, &models);
        for ((at, want), (_, got)) in before.iter().zip(slots(&graph)) {
            if !is_pattern(&want.name) {
                continue;
            }
            let Some(file) = by_name.get(got.name.as_str()) else {
                wrong.push(format!(
                    "{name} {at}: {} {:?} stays open",
                    want.name, want.arch
                ));
                continue;
            };
            // Everything under `a/` is a file the slot must not take, unless it is the only release of
            // its architecture or the slot's pattern names the variant.
            // The Wan autoencoder is a decoy of the Qwen-Image slots only.
            let wan_vae = want.arch.as_ref().is_some_and(|a| a.as_str() == "wan21")
                && file.name.ends_with("wan_2.1_vae.safetensors");
            let decoy = file.name.starts_with("a/") && !wan_vae;
            let rivals = models.iter().any(|m| {
                m.name.starts_with("z/")
                    && m.detected.kind == file.detected.kind
                    && m.detected.arch == file.detected.arch
                    && m.detected.subtype == file.detected.subtype
                    && name_fits(&want.name, &m.name)
            });
            let exact = want.arch.as_ref().is_none_or(|a| {
                file.detected.arch.as_ref() == Some(a)
                    || file.detected.subtype.as_deref() == Some(a.as_str())
                    || variant_id(file).as_deref() == Some(a.as_str())
                    // the Wan 2.1 autoencoder, detected by the layout it shares
                    || (want.kind.as_str() == "vae" && a.as_str() == "wan21")
            });
            if (decoy && rivals) || !exact {
                wrong.push(format!(
                    "{name} {at}: {} {:?} took {}",
                    want.name, want.arch, file.name
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn fill_one(
    node: &str,
    port: &str,
    value: serde_json::Value,
    family: Option<&str>,
    models: &[ModelEntry],
) -> ModelRef {
    let mut inputs = serde_json::json!({ port: { "value": value } });
    if let Some(f) = family {
        inputs["family"] = serde_json::json!({ "value": f });
    }
    let mut graph: GraphDoc = serde_json::from_value(serde_json::json!({
        "format": "graft.graph", "version": 1, "id": "0194c7a2-5b31-7c40-8e11-2a4f6b0c1d01",
        "nodes": { "n": { "type": node, "inputs": inputs } }
    }))
    .expect("a graph");
    fill_open_slots(&mut graph, models);
    slots(&graph).remove(0).1
}

#[test]
fn a_vae_slot_takes_the_standard_vae_of_its_family() {
    let all = vaes_and_encoders(&plugin_rules());
    let vae = |arch: &str, models: &[ModelEntry]| {
        let slot = serde_json::json!({ "name": "*", "kind": "vae", "arch": arch });
        fill_one("graft.core@1.0/LoadVAE", "vae", slot, None, models)
    };
    for (arch, file) in [
        ("qwen_image", "z/vae/qwen_image_vae.safetensors"),
        (
            "qwen_image.layered",
            "a/vae/qwen_image_layered_vae.safetensors",
        ),
        ("qwen_image21", "z/vae/qwen_image_2.1_vae_bf16.safetensors"),
        ("flux1", "z/vae/ae.safetensors"),
        ("flux1.dev", "z/vae/ae.safetensors"),
        ("flux2", "z/vae/flux2-vae.safetensors"),
        ("sdxl", "z/vae/sdxl_vae.safetensors"),
        ("sd15", "a/vae/vae-ft-mse-840000-ema-pruned.safetensors"),
    ] {
        assert_eq!(vae(arch, &all).name, file, "{arch}");
    }
    // A loader whose reference names no architecture follows its family input.
    for (family, file) in [
        ("anima", "z/vae/qwen_image_vae.safetensors"),
        ("krea2", "z/vae/qwen_image_vae.safetensors"),
        ("zimage", "z/vae/ae.safetensors"),
        ("moss", "z/vae/flux2-vae.safetensors"),
    ] {
        let slot = serde_json::json!({ "name": "*", "kind": "vae" });
        let got = fill_one("graft.core@1.0/LoadVAE", "vae", slot, Some(family), &all);
        assert_eq!(got.name, file, "{family}");
    }

    // Without the standard file: one that shares its layout, never the layered one, and then nothing.
    let without = |words: &[&str]| -> Vec<ModelEntry> {
        let keep = |m: &&ModelEntry| !words.iter().any(|w| m.name.contains(w));
        all.iter().filter(keep).cloned().collect()
    };
    assert_eq!(
        vae("qwen_image", &without(&["qwen_image_vae"])).name,
        "a/vae/wan_2.1_vae.safetensors"
    );
    let open = vae("qwen_image", &without(&["qwen_image_vae", "wan_2.1"]));
    assert_eq!(open.name, "*");
    assert_eq!(
        open.not_installed(),
        "needs the Qwen-Image VAE (qwen_image_vae.safetensors): no installed vae file fits"
    );
    let open = vae("qwen_image.layered", &without(&["layered"]));
    assert_eq!(open.name, "*");
}

#[test]
fn a_text_encoder_slot_follows_its_family_input() {
    let all = vaes_and_encoders(&plugin_rules());
    // SANA-Video 2.5 reads the Qwen3-VL-4B-Instruct that Krea 2 reads.
    for family in ["krea2", "sana_video25"] {
        let slot = serde_json::json!({ "name": "*", "kind": "text_encoder" });
        let got = fill_one(
            "graft.core@1.0/LoadTextEncoder",
            "file",
            slot,
            Some(family),
            &all,
        );
        assert_eq!(
            got.name, "z/text_encoders/qwen3vl_4b_int8_convrot.safetensors",
            "{family}"
        );
    }
}

#[test]
fn a_slot_that_names_no_family_is_not_guessed() {
    let mut models = vaes_and_encoders(&plugin_rules());
    models.extend(others(&plugin_rules()));
    let slot = |kind: &str| serde_json::json!({ "name": "*", "kind": kind });
    let open = fill_one(
        "graft.core@1.0/LoadLLM",
        "file",
        slot("text_encoder"),
        None,
        &models,
    );
    assert_eq!(open.name, "*");
    assert!(
        open.not_installed()
            .starts_with("choose a text_encoder file")
    );
    // InstantID and PuLID share a kind, and SAM 3 is no first Segment Anything.
    for (node, port, kind, file) in [
        (
            "graft.control@1.0/ApplyInstantID",
            "instantid",
            "identity_adapter",
            "z/identity/ip-adapter.bin",
        ),
        (
            "graft.detect@1.0/SamSegment",
            "sam",
            "sam",
            "z/sams/sam_vit_b_01ec64.pth",
        ),
    ] {
        assert_eq!(fill_one(node, port, slot(kind), None, &models).name, file);
    }
}

#[test]
fn two_lora_slots_differ_and_two_vae_slots_agree() {
    let mut models = vaes_and_encoders(&plugin_rules());
    models.extend(others(&plugin_rules()));
    let node = |ty: &str, port: &str, kind: &str, arch: &str| serde_json::json!({ "type": ty, "inputs": { port: { "value": { "name": "*", "kind": kind, "arch": arch } } } });
    let lora = node("graft.core@1.0/LoadLoRA", "lora", "lora", "sdxl");
    let vae = node("graft.core@1.0/LoadVAE", "vae", "vae", "qwen_image");
    let mut graph: GraphDoc = serde_json::from_value(serde_json::json!({
        "format": "graft.graph", "version": 1, "id": "0194c7a2-5b31-7c40-8e11-2a4f6b0c1d01",
        "nodes": { "a": lora, "b": lora, "c": vae, "d": vae }
    }))
    .expect("a graph");
    assert_eq!(fill_open_slots(&mut graph, &models), 4);
    let names: Vec<String> = slots(&graph).into_iter().map(|(_, m)| m.name).collect();
    assert_ne!(names[0], names[1]);
    assert_eq!(names[2], names[3]);
}

#[test]
fn a_pattern_set_for_one_run_takes_an_installed_file() {
    let models = [
        given("vae ltx2 diffusion_decoder a/vae/ltx-2.5-video-vae.safetensors"),
        given("vae ltx2 - z/vae/ltx-2.5-video-vae-conv.safetensors"),
    ]
    .map(|mut m| {
        m.detected.capabilities = vec!["encoder".into()];
        m
    });
    let vae = |name: &str| serde_json::json!({ "name": name, "kind": "vae", "arch": "ltx2" });
    let graph: GraphDoc = serde_json::from_value(serde_json::json!({
        "format": "graft.graph", "version": 1, "id": "0194c7a2-5b31-7c40-8e11-2a4f6b0c1d01",
        "nodes": { "n": { "type": "graft.core@1.0/LoadVAE", "inputs": { "vae": { "value": vae("*audio*") } } } }
    }))
    .expect("a graph");
    let at = |port: &str| format!("n:{port}").parse::<InPortRef>().expect("a port");
    let mut set = vec![
        (at("vae"), vae("*conv*")),
        (at("dtype"), serde_json::json!("fp32")),
    ];
    fill_open_values(&graph, &mut set, &models);
    assert_eq!(set[0].1["name"], "z/vae/ltx-2.5-video-vae-conv.safetensors");
    assert_eq!(set[1].1, "fp32");
    // the convolutional decoder before the diffusion one, whatever their names
    let mut any = vec![(at("vae"), vae("*video*vae*"))];
    fill_open_values(&graph, &mut any, &models);
    assert_eq!(any[0].1["name"], "z/vae/ltx-2.5-video-vae-conv.safetensors");
    // nothing fits: the pattern stays, and the run names it
    let mut none = vec![(at("vae"), vae("*missing*"))];
    fill_open_values(&graph, &mut none, &models);
    assert_eq!(none[0].1["name"], "*missing*");
}

#[test]
fn instantid_is_found_in_its_folder() {
    let rules = plugin_rules();
    for name in [
        "r/identity/ip-adapter.bin",
        "r/identity/instantid-ip-adapter.bin",
        "r/instantid/ip-adapter.bin",
    ] {
        let d = scanned(&rules, name, &[]).detected;
        assert_eq!(d.kind.as_str(), "identity_adapter", "{name}");
        assert_eq!(d.subtype.as_deref(), Some("instantid"), "{name}");
        assert_eq!(d.arch.as_ref().map(|a| a.as_str()), Some("sdxl"), "{name}");
        assert!(d.unsupported.is_none(), "{name}");
    }
    for name in [
        "r/identity/other.bin",
        "r/identity/ip-adapter-faceid_sdxl.bin",
        "r/ipadapter/ip-adapter.bin",
    ] {
        assert!(
            scanned(&rules, name, &[]).detected.unsupported.is_some(),
            "{name}"
        );
    }
    // As safetensors the header says it: the resampler reads a 512-wide face embedding.
    let keys: Keys = &[
        ("image_proj.latents", &[1, 16, 1280]),
        ("image_proj.proj_in.weight", &[1280, 512]),
        ("ip_adapter.1.to_k_ip.weight", &[640, 2048]),
    ];
    let d = scanned(&rules, "r/ipadapter/face.safetensors", keys).detected;
    assert_eq!(d.kind.as_str(), "identity_adapter");
    assert_eq!(d.subtype.as_deref(), Some("instantid"));
}

#[test]
fn a_transformer_is_not_a_lora() {
    let rules = plugin_rules();
    let name = "r/diffusion_models/wan2.1.safetensors";
    let keys: Keys = &[("blocks.0.self_attn.q.weight", &[5120, 5120])];
    let d = scanned(&rules, name, keys).detected;
    assert_eq!(d.kind.as_str(), "diffusion_model");
    assert!(d.unsupported.is_some());
    let keys: Keys = &[(
        "diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight",
        &[16, 2048],
    )];
    let d = scanned(&rules, "r/loras/anima.safetensors", keys).detected;
    assert_eq!(d.arch.as_ref().map(|a| a.as_str()), Some("anima"));
}

/// A crop "from center" takes x and y as the middle of the box: left at 0 it cuts the picture's corner.
#[test]
fn the_examples_crop_inside_the_picture() {
    for (name, graph) in graphs() {
        for (id, node) in &graph.nodes {
            let value = |port: &str| match node.inputs.get(&PortName::new(port)) {
                Some(Input::Const { value }) => Some(value.clone()),
                _ => None,
            };
            if !node.ty.to_string().ends_with("/ImageCrop")
                || value("from_center") != Some(true.into())
            {
                continue;
            }
            for (at, side) in [("x", "width"), ("y", "height")] {
                let (Some(at), Some(side)) = (value(at), value(side)) else {
                    continue;
                };
                assert!(
                    at.as_i64() >= side.as_i64().map(|s| s / 2),
                    "{name}: {id} cuts past the edge"
                );
            }
        }
    }
}

/// Every Wan file is the transformer it is, whatever prefix its keys have; none is taken for an Anima LoRA, though its
/// blocks have a `self_attn` too.
#[test]
fn every_wan_file_is_known_for_what_it_is() {
    let rules = plugin_rules();
    for (variant, name, keys) in wan_files() {
        let e = scanned_owned(&rules, &format!("r/diffusion_models/{name}"), &keys);
        assert_eq!(e.detected.kind.as_str(), "diffusion_model", "{name}");
        assert!(e.detected.unsupported.is_none(), "{name}");
        let id = variant_id(&e).or(e.detected.arch.as_ref().map(|a| a.to_string()));
        assert_eq!(id.as_deref(), Some(variant), "{name}");
        // Only the family types the wires, so two experts of other names still fit one sampler.
        let arch = e.detected.arch.as_ref().expect("an architecture");
        assert!(
            matches!(arch.as_str().split('.').next(), Some("wan21" | "wan22")),
            "{name}"
        );
    }
    for e in video_files(&rules) {
        if e.detected.kind.as_str() == "lora" {
            let arch = e.detected.arch.as_ref().map(|a| a.as_str());
            assert_eq!(
                arch == Some("anima"),
                e.name.contains("an_anima"),
                "{}",
                e.name
            );
        }
    }
}

/// What each named example takes with every file installed at once: the right size, task and expert, and the LoRA
/// of the same expert.
#[test]
fn wan_examples_take_their_own_release() {
    let models = everything(&plugin_rules());
    let graphs: BTreeMap<String, GraphDoc> = graphs().into_iter().collect();
    let files = |name: &str, kind: &str| -> Vec<String> {
        let mut graph = graphs[name].clone();
        fill_open_slots(&mut graph, &models);
        slots(&graph)
            .into_iter()
            .filter(|(_, m)| m.kind.as_str() == kind)
            .map(|(_, m)| m.name.rsplit('/').next().unwrap_or_default().to_owned())
            .collect()
    };
    for (name, wanted) in [
        (
            "examples/wan21-t2v-1.3b",
            &["wan2.1_t2v_1.3B_bf16.safetensors"][..],
        ),
        (
            "assets/templates/wan21-text-to-video",
            &["wan2.1_t2v_1.3B_bf16.safetensors"],
        ),
        (
            "examples/wan21-i2v-14b-streamed",
            &["wan2.1_i2v_480p_14B_fp8_scaled.safetensors"],
        ),
        (
            "examples/wan21-flf2v-14b",
            &["wan2.1_flf2v_720p_14B_fp8_scaled.safetensors"],
        ),
        (
            "examples/wan21-magref-references",
            &["Wan2_1-I2V-MAGREF-14B_fp8.safetensors"],
        ),
        (
            "examples/wan21-vace-1.3b",
            &["wan2.1_vace_1.3B_fp16.safetensors"],
        ),
        (
            "assets/templates/wan-vace",
            &["wan2.1_vace_1.3B_fp16.safetensors"],
        ),
        (
            "examples/wan22-fun-vace-a14b",
            &[
                "wan2.2_fun_vace_high_noise_14B_fp8_scaled.safetensors",
                "wan2.2_fun_vace_low_noise_14B_fp8_scaled.safetensors",
            ],
        ),
        (
            "assets/templates/wan22-text-to-video-a14b",
            &[
                "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
                "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
            ],
        ),
        (
            "examples/wan22-i2v-a14b-4-step",
            &[
                "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
                "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            ],
        ),
        (
            "examples/wan22-fun-control-5b",
            &["wan2.2_fun_control_5B_bf16.safetensors"],
        ),
        (
            "examples/wan22-ti2v-5b-image-to-video",
            &["wan2.2_ti2v_5B_fp16.safetensors"],
        ),
        (
            "examples/wan-humo-17b",
            &["humo_17B_fp8_e4m3fn.safetensors"],
        ),
        ("examples/wan-humo-1.7b", &["humo_1.7B_fp16.safetensors"]),
        (
            "examples/wan21-scail2-animate",
            &["wan2.1_14B_SCAIL_2_fp16.safetensors"],
        ),
        (
            "examples/wan22-animate-14b",
            &["wan2.2_animate_14B_bf16.safetensors"],
        ),
        (
            "examples/wan22-s2v-14b",
            &["wan2.2_s2v_14B_fp8_scaled.safetensors"],
        ),
        (
            "examples/wan21-infinitetalk-14b",
            &["wan2.1_i2v_480p_14B_fp8_scaled.safetensors"],
        ),
    ] {
        assert_eq!(files(name, "diffusion_model"), wanted, "{name}");
        let vae = if name.contains("5b") {
            "wan2.2_vae"
        } else {
            "wan_2.1_vae"
        };
        assert_eq!(files(name, "vae"), [format!("{vae}.safetensors")], "{name}");
    }
    for name in [
        "examples/wan22-i2v-a14b-4-step",
        "assets/templates/wan22-image-to-video-a14b-4-step",
    ] {
        assert_eq!(
            files(name, "lora"),
            [
                "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
                "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
            ],
            "{name}"
        );
    }
    assert_eq!(
        files("examples/wan22-s2v-14b", "audio_encoder"),
        ["wav2vec2_large_english.safetensors"]
    );
    assert_eq!(
        files(
            "assets/templates/wan21-infinitetalk-talking-video",
            "audio_encoder"
        ),
        ["wav2vec2_base.safetensors"]
    );
}

/// Graphs saved before the variants had names ask for "wan21" only: the loader still says which files it takes, and an
/// expert slot stays open rather than take its sibling or a LoRA of the other width.
#[test]
fn a_wan_loader_takes_only_its_own_files() {
    let models = everything(&plugin_rules());
    let pick = |models: &[ModelEntry], node: &str, expert: Option<&str>| {
        let mut inputs = serde_json::json!({ "file": { "value": { "name": "*", "kind": "diffusion_model", "arch": "wan21" } } });
        if let Some(e) = expert {
            inputs["expert"] = serde_json::json!({ "value": e });
        }
        let mut graph: GraphDoc = serde_json::from_value(serde_json::json!({
            "format": "graft.graph", "version": 1, "id": "0194c7a2-5b31-7c40-8e11-2a4f6b0c1d01",
            "nodes": {
                "a": { "type": "graft.core@1.0/LoadLoRA", "inputs": {
                    "model": { "from": "m:model" }, "lora": { "value": { "name": "*", "kind": "lora", "arch": "wan21" } } } },
                "m": { "type": format!("graft.core@1.0/{node}"), "inputs": inputs }
            }
        }))
        .expect("a graph");
        fill_open_slots(&mut graph, models);
        let names: Vec<String> = slots(&graph)
            .into_iter()
            .map(|(_, m)| m.name.rsplit('/').next().unwrap_or_default().to_owned())
            .collect();
        (names[1].clone(), names[0].clone())
    };
    let (model, lora) = pick(&models, "LoadWanModel", Some("wan2.2_low_noise"));
    assert!(
        expert_of(&model) == Some(Expert::Low) && model.contains("2.2"),
        "{model}"
    );
    assert_eq!(expert_of(&lora), Some(Expert::Low), "{lora}");
    let (model, lora) = pick(&models, "LoadWanModel", Some("auto"));
    assert!(!says_a14b(&model) && !says_a14b(&lora), "{model} {lora}");
    for (node, word) in [
        ("LoadWanHuMoModel", "humo"),
        ("LoadScail2Model", "scail"),
        ("LoadWanVaceModel", "vace"),
        ("LoadWanS2VModel", "s2v"),
    ] {
        let (model, _) = pick(&models, node, None);
        assert!(model.to_lowercase().contains(word), "{node} took {model}");
    }
    let without_low: Vec<ModelEntry> = models
        .iter()
        .filter(|m| expert_of(&m.name) != Some(Expert::Low))
        .cloned()
        .collect();
    assert_eq!(
        pick(&without_low, "LoadWanModel", Some("wan2.2_low_noise")).0,
        "*"
    );
}

/// The diffusers names of FLUX.1, LTX and MiniMax H3 all start with `transformer_blocks`: the width says whose they are.
#[test]
fn a_video_lora_is_not_a_flux_lora() {
    let rules = plugin_rules();
    for (key, width, arch) in [
        ("transformer.transformer_blocks.0.attn.to_q", 3072, "flux1"),
        ("transformer.transformer_blocks.0.attn.to_q", 5376, "h3"),
        ("transformer.transformer_blocks.0.attn1.to_q", 4096, "ltx2"),
        (
            "diffusion_model.transformer_blocks.0.attn1.to_q",
            4096,
            "ltx2",
        ),
        (
            "diffusion_model.double_blocks.0.img_attn.qkv",
            2048,
            "hunyuan_video15",
        ),
        ("diffusion_model.blocks.0.self_attn.q", 5120, "wan21"),
        ("diffusion_model.blocks.0.self_attn.q", 3072, "wan22"),
        ("diffusion_model.blocks.0.self_attn.q_proj", 2048, "anima"),
    ] {
        let key = format!("{key}.lora_A.weight");
        let keys: Keys = &[(&key, &[16, width])];
        let d = scanned(&rules, "r/loras/style.safetensors", keys).detected;
        assert_eq!(d.kind.as_str(), "lora", "{key}");
        assert_eq!(d.arch.as_ref().map(|a| a.as_str()), Some(arch), "{key}");
        assert!(d.unsupported.is_none(), "{key}");
    }
}

/// The built-in packs.
fn nodes() -> crate::NodeRegistry {
    crate::NodeRegistry::load(Vec::new(), &[repo().join("python/plugins")]).expect("the packs")
}

/// Every network Graft reads has a loader that says so, and it is the one a newcomer would name.
#[test]
fn every_network_has_the_loader_of_its_family() {
    let specs = nodes();
    let mut found = BTreeMap::new();
    for e in everything(&plugin_rules()) {
        if !["diffusion_model", "mesh_model"].contains(&e.detected.kind.as_str()) {
            continue;
        }
        let arch = e.exact_arch().expect("a network's architecture");
        let loader = loader_of(&specs, &e.detected.kind, &|a| e.fits(a));
        found.insert(arch, loader.map_or("-".into(), |(_, s, _)| s.id.clone()));
    }
    for (arch, loader) in [
        ("flux1.dev", "LoadFluxModel"),
        ("flux1.kontext", "LoadFluxModel"),
        ("flux2.dev", "LoadFlux2Model"),
        ("flux3.klein", "LoadFlux3Model"),
        ("anima", "LoadAnimaModel"),
        ("krea2", "LoadKrea2Model"),
        ("moss", "LoadMossModel"),
        ("qwen_image", "LoadQwenImageModel"),
        ("qwen_image.layered", "LoadQwenImageModel"),
        ("qwen_image21", "LoadQwenImage21Model"),
        ("ideogram46", "LoadIdeogram46Model"),
        ("sensenova_u16", "LoadSenseNovaU16"),
        ("zimage", "LoadZImageModel"),
        ("h3", "LoadMiniMaxH3Model"),
        ("h3_image", "LoadMiniMaxH3ImageModel"),
        ("ltx2", "LoadLTXModel"),
        ("hunyuan_video15", "LoadHunyuanVideo15Model"),
        ("wan21.t2v1_3b", "LoadWanModel"),
        ("wan21.i2v14b", "LoadWanModel"),
        ("wan21.a14b_i2v", "LoadWanModel"),
        ("wan22.ti2v5b", "LoadWanModel"),
        ("wan21.vace14b", "LoadWanVaceModel"),
        ("wan21.vace_a14b", "LoadWanVaceModel"),
        ("wan21.fun_control_a14b", "LoadWanFunModel"),
        ("wan22.fun_camera5b", "LoadWanFunModel"),
        ("wan21.humo17b", "LoadWanHuMoModel"),
        ("wan21.s2v", "LoadWanS2VModel"),
        ("wan21.animate", "LoadWanAnimateModel"),
        ("wan21.animate2", "LoadWanAnimate2Model"),
        ("wan21.scail2", "LoadScail2Model"),
        ("wan21.infinitetalk", "LoadWanInfiniteTalkModel"),
    ] {
        assert_eq!(found.get(arch).map(String::as_str), Some(loader), "{arch}");
    }
    let none: Vec<&String> = found
        .iter()
        .filter(|(_, l)| *l == "-")
        .map(|(a, _)| a)
        .collect();
    assert_eq!(none, Vec::<&String>::new(), "no loader");
}

/// Each network in each loader of a network: it loads, or one sentence names the node that loads it.
#[test]
fn a_file_of_another_family_is_told_its_loader() {
    let specs = nodes();
    let mut told = 0;
    let files = everything(&plugin_rules());
    for e in files
        .iter()
        .filter(|e| e.detected.kind.as_str() == "diffusion_model")
    {
        for (_, spec) in specs.latest_nodes() {
            let takes = |p: &&PortSpec| matches!(p.ty.concrete(), Some(Type::ModelFile(k)) if *k == e.detected.kind);
            let Some(port) = spec.inputs.iter().find(takes) else {
                continue;
            };
            let archs = port
                .widget
                .as_ref()
                .map(|w| w.model_archs(|_| None))
                .unwrap_or_default();
            let gives_model = spec
                .outputs
                .iter()
                .any(|o| o.ty.to_string().starts_with("Model<"));
            let fits = archs.iter().any(|a| e.fits(a) == Some(true));
            let other = other_loader(&specs, spec, port, "file", &|a| e.fits(a));
            assert_eq!(
                other.is_some(),
                gives_model && !archs.is_empty() && !fits,
                "{} in {}",
                e.name,
                spec.id
            );
            if let Some(o) = other {
                assert_ne!(o.title, spec.title);
                assert_eq!(
                    o.message,
                    format!("file is not for {}: {} loads it", spec.title, o.title)
                );
                told += 1;
            }
        }
    }
    assert!(told > 1000, "{told}");
}

/// Every node that loads one network says in its manifest which files it takes.
#[test]
fn every_network_loader_names_its_files() {
    let specs = nodes();
    let silent: Vec<String> = ["diffusion_model", "mesh_model"]
        .into_iter()
        .flat_map(|k| graft_graph::SpecSource::loaders(&specs, &ModelKind::new(k)))
        .filter(|(_, s)| {
            s.outputs
                .iter()
                .any(|o| o.ty.to_string().starts_with("Model<"))
        })
        .filter(|(_, s)| {
            let named = |p: &PortSpec| {
                p.widget
                    .as_ref()
                    .is_some_and(|w| !w.model_archs(|_| None).is_empty())
            };
            !s.inputs.iter().any(named)
        })
        .map(|(_, s)| s.id.clone())
        .collect();
    assert_eq!(silent, Vec::<String>::new());
}
