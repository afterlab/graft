//! Every example and template against a registry that holds all known files of every kind at once. The
//! right file of each slot sits in a folder that sorts last and the ones that must lose in folders that
//! sort first, so a pick by name order alone fails here.

use super::*;
use crate::models::{
    Detected, Header, PluginModelRule, RootLayout, TensorMeta, detect::detect_with,
    hint::folder_hint,
};
use graft_types::PluginName;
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
        "diffusion_model qwen_image - a/qwen-image-edit-2511.safetensors",
        "diffusion_model qwen_image.layered - a/qwen-image-layered.safetensors",
        "diffusion_model qwen_image21 - z/qwen_image_2.1.safetensors",
        "diffusion_model qwen_image21 - a/qwen_image_2.1_turbo.safetensors",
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
        "lora qwen_image21 - z/qwen_image_2.1_turbo_lora.safetensors",
        "lora qwen_image21 - a/qwen_image_2.1-style.safetensors",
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
        "python/plugins/graft-control/examples",
        "python/plugins/graft-media/examples",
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

#[test]
fn every_example_and_template_takes_the_files_of_its_family() {
    let rules = plugin_rules();
    let mut models = vaes_and_encoders(&rules);
    models.extend(others(&rules));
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
            let decoy = file.name.starts_with("a/");
            let rivals = models.iter().any(|m| {
                m.name.starts_with("z/")
                    && m.detected.kind == file.detected.kind
                    && m.detected.arch == file.detected.arch
                    && m.detected.subtype == file.detected.subtype
                    && glob(&want.name, &m.name)
            });
            let exact = want.arch.as_ref().is_none_or(|a| {
                file.detected.arch.as_ref() == Some(a)
                    || file.detected.subtype.as_deref() == Some(a.as_str())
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
        "no installed vae file fits: this slot needs the Qwen-Image VAE (qwen_image_vae.safetensors)"
    );
    let open = vae("qwen_image.layered", &without(&["layered"]));
    assert_eq!(open.name, "*");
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
