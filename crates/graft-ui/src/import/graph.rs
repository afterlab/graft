//! A Graft graph from imported settings: the resolved plan (node types, model references and choices
//! the installed nodes offer, found by the caller) laid out as a text-to-image graph of the family,
//! with the LoRA chain, clip skip, a separate VAE, a hires pass and an image-to-image start where the
//! settings have them.

use super::a1111::Params;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

pub enum Base {
    /// One checkpoint file (SD 1.5, SDXL and other checkpoint families).
    Checkpoint {
        loader: String,
        encoder: String,
        /// The encoder takes SDXL's size conditioning (width, height, target_width, target_height).
        encoder_sizes: bool,
        ckpt: Value,
        clip_skip: Option<u32>,
    },
    /// FLUX.1: diffusion model, the two text encoders and the autoencoder as separate files.
    Flux {
        unet: Value,
        clip_l: Value,
        t5: Value,
        vae: Value,
        guidance: f64,
    },
}

pub enum Upscale {
    /// LatentUpscale with this method.
    Latent(String),
    /// Decode, an upscale model, scale to the size, encode.
    Model(Value),
}

pub struct HiresPlan {
    pub upscale: Upscale,
    pub size: (u32, u32),
    pub steps: u32,
    pub denoise: f64,
}

pub struct Plan {
    pub title: String,
    pub description: String,
    pub base: Base,
    /// Full node type refs by node id (`Sampler` -> `graft.core@1.0/Sampler`).
    pub types: BTreeMap<&'static str, String>,
    pub sampler: String,
    pub scheduler: String,
    /// EmptyLatent's arch choice and size preset ("custom" with the size when no preset matches).
    pub latent_arch: String,
    pub preset: String,
    pub loras: Vec<(Value, f64, f64)>,
    pub vae: Option<Value>,
    pub hires: Option<HiresPlan>,
    /// Image to image: the denoise of the single pass (the source image is picked in Load Image).
    pub img2img: Option<f64>,
}

/// The node type ids a plan uses besides the family's loader and encoder.
pub const TYPES: &[&str] = &[
    "Sampler",
    "EmptyLatent",
    "VAEDecode",
    "VAEEncode",
    "SaveImage",
    "LoadImage",
    "LoadLoRA",
    "ClipSetLastLayer",
    "LoadVAE",
    "LatentUpscale",
    "LoadUpscaleModel",
    "UpscaleWithModel",
    "ImageScale",
    "LoadFluxModel",
    "LoadFluxTextEncoders",
    "TextEncodeFlux",
];

struct G<'a> {
    types: &'a BTreeMap<&'static str, String>,
    nodes: Map<String, Value>,
    layout: Map<String, Value>,
    missing: Vec<&'static str>,
}

fn link(node: &str, port: &str) -> Value {
    json!({ "from": format!("{node}:{port}") })
}

fn val(v: impl Into<Value>) -> Value {
    json!({ "value": v.into() })
}

impl G<'_> {
    fn add(
        &mut self,
        id: &str,
        ty: &'static str,
        title: Option<&str>,
        at: (i32, i32),
        inputs: Vec<(&str, Value)>,
    ) {
        let Some(full) = self.types.get(ty) else {
            self.missing.push(ty);
            return;
        };
        let mut node = json!({ "type": full, "inputs": inputs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect::<Map<_, _>>() });
        if let Some(t) = title {
            node["title"] = json!(t);
        }
        self.nodes.insert(id.to_owned(), node);
        self.layout
            .insert(id.to_owned(), json!({ "pos": [at.0, at.1], "width": 300 }));
    }

    fn add_typed(
        &mut self,
        id: &str,
        full: &str,
        title: Option<&str>,
        at: (i32, i32),
        inputs: Vec<(&str, Value)>,
    ) {
        let mut node = json!({ "type": full, "inputs": inputs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect::<Map<_, _>>() });
        if let Some(t) = title {
            node["title"] = json!(t);
        }
        self.nodes.insert(id.to_owned(), node);
        self.layout
            .insert(id.to_owned(), json!({ "pos": [at.0, at.1], "width": 325 }));
    }
}

/// The graph document (JSON) for 'p' as planned; Err names node types the plan needs and the
/// catalog lacks.
pub fn build(p: &Params, plan: &Plan) -> Result<Value, String> {
    let mut g = G {
        types: &plan.types,
        nodes: Map::new(),
        layout: Map::new(),
        missing: Vec::new(),
    };
    let (w, h) = p.size.unwrap_or((1024, 1024));
    let seed = json!({ "mode": "fixed", "value": p.seed.unwrap_or(0) });
    let steps = p.steps.unwrap_or(20);
    let cfg = p.cfg.unwrap_or(7.0);
    let x = |col: i32| col * 375;

    // Model, CLIP and VAE outputs as (node, port) after the loaders, LoRAs and clip skip.
    #[allow(clippy::type_complexity)]
    let (mut model, mut clip, mut vae): ((String, &str), (String, &str), (String, &str));
    let mut row = 0;
    match &plan.base {
        Base::Checkpoint {
            loader,
            ckpt,
            clip_skip,
            ..
        } => {
            g.add_typed(
                "n_ckpt",
                loader,
                None,
                (x(0), 0),
                vec![("ckpt", val(ckpt.clone()))],
            );
            model = ("n_ckpt".into(), "model");
            clip = ("n_ckpt".into(), "clip");
            vae = ("n_ckpt".into(), "vae");
            row += 1;
            for (i, (lora, sm, sc)) in plan.loras.iter().enumerate() {
                let id = format!("n_lora{}", i + 1);
                g.add(
                    &id,
                    "LoadLoRA",
                    None,
                    (x(0), row * 250),
                    vec![
                        ("model", link(&model.0, model.1)),
                        ("clip", link(&clip.0, clip.1)),
                        ("lora", val(lora.clone())),
                        ("strength_model", val(*sm)),
                        ("strength_clip", val(*sc)),
                    ],
                );
                model = (id.clone(), "model");
                clip = (id, "clip");
                row += 1;
            }
            if let Some(skip) = clip_skip.filter(|s| *s > 1) {
                g.add(
                    "n_skip",
                    "ClipSetLastLayer",
                    Some("Clip skip"),
                    (x(0), row * 250),
                    vec![
                        ("clip", link(&clip.0, clip.1)),
                        ("last_layer", val(-i64::from(skip))),
                    ],
                );
                clip = ("n_skip".into(), "clip");
                row += 1;
            }
        }
        Base::Flux {
            unet,
            clip_l,
            t5,
            vae: ae,
            ..
        } => {
            g.add(
                "n_unet",
                "LoadFluxModel",
                None,
                (x(0), 0),
                vec![("file", val(unet.clone()))],
            );
            g.add(
                "n_te",
                "LoadFluxTextEncoders",
                None,
                (x(0), 250),
                vec![("clip_l", val(clip_l.clone())), ("t5", val(t5.clone()))],
            );
            g.add(
                "n_ae",
                "LoadVAE",
                None,
                (x(0), 500),
                vec![("vae", val(ae.clone()))],
            );
            model = ("n_unet".into(), "model");
            clip = ("n_te".into(), "clip");
            vae = ("n_ae".into(), "vae");
            row = 3;
            for (i, (lora, sm, sc)) in plan.loras.iter().enumerate() {
                let id = format!("n_lora{}", i + 1);
                g.add(
                    &id,
                    "LoadLoRA",
                    None,
                    (x(0), row * 250),
                    vec![
                        ("model", link(&model.0, model.1)),
                        ("clip", link(&clip.0, clip.1)),
                        ("lora", val(lora.clone())),
                        ("strength_model", val(*sm)),
                        ("strength_clip", val(*sc)),
                    ],
                );
                model = (id.clone(), "model");
                clip = (id, "clip");
                row += 1;
            }
        }
    }
    if let Some(file) = &plan.vae {
        g.add(
            "n_vae",
            "LoadVAE",
            None,
            (x(0), row * 250),
            vec![("vae", val(file.clone()))],
        );
        vae = ("n_vae".into(), "vae");
    }

    // Prompts.
    let mut sampler_in: Vec<(&str, Value)> = vec![("model", link(&model.0, model.1))];
    match &plan.base {
        Base::Checkpoint {
            encoder,
            encoder_sizes,
            ..
        } => {
            let sizes = |mut v: Vec<(&'static str, Value)>| {
                if *encoder_sizes {
                    v.extend([
                        ("width", val(w)),
                        ("height", val(h)),
                        ("target_width", val(w)),
                        ("target_height", val(h)),
                    ]);
                }
                v
            };
            g.add_typed(
                "n_pos",
                encoder,
                Some("Positive"),
                (x(1), 0),
                sizes(vec![
                    ("clip", link(&clip.0, clip.1)),
                    ("text", val(p.positive.clone())),
                ]),
            );
            g.add_typed(
                "n_neg",
                encoder,
                Some("Negative"),
                (x(1), 300),
                sizes(vec![
                    ("clip", link(&clip.0, clip.1)),
                    ("text", val(p.negative.clone())),
                ]),
            );
            sampler_in.push(("positive", link("n_pos", "conditioning")));
            sampler_in.push(("negative", link("n_neg", "conditioning")));
        }
        Base::Flux { guidance, .. } => {
            g.add(
                "n_pos",
                "TextEncodeFlux",
                Some("Positive"),
                (x(1), 0),
                vec![
                    ("clip", link(&clip.0, clip.1)),
                    ("clip_text", val(p.positive.clone())),
                    ("t5_text", val("")),
                    ("guidance", val(*guidance)),
                ],
            );
            sampler_in.push(("positive", link("n_pos", "conditioning")));
        }
    }

    // Start latent: empty, or the encoded source image.
    let denoise = match plan.img2img {
        Some(d) => {
            g.add(
                "n_image",
                "LoadImage",
                Some("Source image"),
                (x(1), 600),
                vec![],
            );
            g.add(
                "n_encode",
                "VAEEncode",
                None,
                (x(2), 600),
                vec![
                    ("vae", link(&vae.0, vae.1)),
                    ("image", link("n_image", "image")),
                ],
            );
            sampler_in.push(("latent", link("n_encode", "latent")));
            d
        }
        None => {
            g.add(
                "n_latent",
                "EmptyLatent",
                None,
                (x(1), 600),
                vec![
                    ("arch", val(plan.latent_arch.clone())),
                    ("preset", val(plan.preset.clone())),
                    ("width", val(w)),
                    ("height", val(h)),
                    ("batch", val(1)),
                ],
            );
            sampler_in.push(("latent", link("n_latent", "latent")));
            1.0
        }
    };
    let common = |steps: u32, denoise: f64| -> Vec<(&'static str, Value)> {
        vec![
            ("seed", val(seed.clone())),
            ("steps", val(steps)),
            ("cfg", val(cfg)),
            ("sampler", val(plan.sampler.clone())),
            ("scheduler", val(plan.scheduler.clone())),
            ("denoise", val(denoise)),
        ]
    };
    let mut first = sampler_in.clone();
    first.extend(common(steps, denoise));
    g.add("n_samp", "Sampler", None, (x(2), 100), first);
    let mut last = ("n_samp".to_owned(), "latent");

    if let Some(hr) = &plan.hires {
        let latent = match &hr.upscale {
            Upscale::Latent(method) => {
                g.add(
                    "n_up",
                    "LatentUpscale",
                    Some("Hires upscale"),
                    (x(3), 100),
                    vec![
                        ("latent", link("n_samp", "latent")),
                        ("method", val(method.clone())),
                        ("mode", val("to_size")),
                        ("width", val(hr.size.0)),
                        ("height", val(hr.size.1)),
                    ],
                );
                link("n_up", "latent")
            }
            Upscale::Model(file) => {
                g.add(
                    "n_dec1",
                    "VAEDecode",
                    None,
                    (x(3), 100),
                    vec![
                        ("vae", link(&vae.0, vae.1)),
                        ("latent", link("n_samp", "latent")),
                    ],
                );
                g.add(
                    "n_upmodel",
                    "LoadUpscaleModel",
                    None,
                    (x(3), 350),
                    vec![("file", val(file.clone()))],
                );
                g.add(
                    "n_up",
                    "UpscaleWithModel",
                    Some("Hires upscale"),
                    (x(4), 100),
                    vec![
                        ("upscale_model", link("n_upmodel", "upscale_model")),
                        ("image", link("n_dec1", "image")),
                    ],
                );
                g.add(
                    "n_scale",
                    "ImageScale",
                    None,
                    (x(5), 100),
                    vec![
                        ("image", link("n_up", "image")),
                        ("mode", val("to_size")),
                        ("width", val(hr.size.0)),
                        ("height", val(hr.size.1)),
                    ],
                );
                g.add(
                    "n_enc2",
                    "VAEEncode",
                    None,
                    (x(6), 100),
                    vec![
                        ("vae", link(&vae.0, vae.1)),
                        ("image", link("n_scale", "image")),
                    ],
                );
                link("n_enc2", "latent")
            }
        };
        let col = if matches!(hr.upscale, Upscale::Model(_)) {
            7
        } else {
            4
        };
        let mut second: Vec<(&str, Value)> = sampler_in
            .iter()
            .filter(|(k, _)| *k != "latent")
            .cloned()
            .collect();
        second.push(("latent", latent));
        second.extend(common(hr.steps, hr.denoise));
        g.add(
            "n_samp2",
            "Sampler",
            Some("Hires pass"),
            (x(col), 100),
            second,
        );
        last = ("n_samp2".to_owned(), "latent");
    }
    let end = g
        .layout
        .values()
        .filter_map(|l| l["pos"][0].as_i64())
        .max()
        .unwrap_or(0) as i32
        + 375;
    g.add(
        "n_dec",
        "VAEDecode",
        None,
        (end, 100),
        vec![
            ("vae", link(&vae.0, vae.1)),
            ("latent", link(&last.0, last.1)),
        ],
    );
    g.add(
        "n_save",
        "SaveImage",
        None,
        (end + 325, 100),
        vec![
            ("images", link("n_dec", "image")),
            ("filename_prefix", val("imported")),
            ("format", val("png")),
        ],
    );

    if !g.missing.is_empty() {
        g.missing.sort_unstable();
        g.missing.dedup();
        return Err(format!(
            "these nodes are not installed: {}",
            g.missing.join(", ")
        ));
    }
    Ok(json!({
        "format": "graft.graph",
        "version": 1,
        "id": uuid::Uuid::now_v7().to_string(),
        "meta": { "title": plan.title, "description": plan.description },
        "requires": { "plugins": { "graft.core": "^0.1" } },
        "nodes": g.nodes,
        "layout": { "root": { "nodes": g.layout } },
    }))
}

#[cfg(test)]
mod tests {
    use super::super::a1111;
    use super::*;

    fn types() -> BTreeMap<&'static str, String> {
        TYPES
            .iter()
            .map(|t| (*t, format!("graft.core@1.0/{t}")))
            .collect()
    }

    #[test]
    fn checkpoint_and_flux_graphs_load() {
        let p = a1111::parse("a fox <lora:fluffy:0.8>\nNegative prompt: blurry\nSteps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 6.5, Seed: 7, Size: 832x1216, Clip skip: 2, Denoising strength: 0.4, Hires upscale: 1.5, Hires upscaler: Latent").unwrap();
        let ckpt = json!({"name": "model.safetensors", "kind": "checkpoint", "arch": "sdxl"});
        for upscale in [
            Upscale::Latent("bilinear".into()),
            Upscale::Model(json!({"name": "4x.pth", "kind": "upscale"})),
        ] {
            let plan = Plan {
                title: "t".into(),
                description: "d".into(),
                base: Base::Checkpoint {
                    loader: "graft.core@1.0/LoadCheckpoint".into(),
                    encoder: "graft.core@1.0/TextEncodeSDXL".into(),
                    encoder_sizes: true,
                    ckpt: ckpt.clone(),
                    clip_skip: p.clip_skip,
                },
                types: types(),
                sampler: "dpmpp_2m".into(),
                scheduler: "karras".into(),
                latent_arch: "sdxl".into(),
                preset: "832x1216".into(),
                loras: vec![(
                    json!({"name": "fluffy.safetensors", "kind": "lora"}),
                    0.8,
                    0.8,
                )],
                vae: Some(json!({"name": "vae.safetensors", "kind": "vae"})),
                hires: Some(HiresPlan {
                    upscale,
                    size: (1248, 1824),
                    steps: 28,
                    denoise: 0.4,
                }),
                img2img: None,
            };
            let v = build(&p, &plan).unwrap();
            let doc = graft_graph::GraphDoc::load(&v.to_string()).unwrap();
            assert!(doc.nodes.len() >= 11, "{}", doc.nodes.len());
            assert_eq!(
                v["nodes"]["n_samp2"]["inputs"]["model"]["from"],
                "n_lora1:model"
            );
            assert_eq!(v["nodes"]["n_pos"]["inputs"]["clip"]["from"], "n_skip:clip");
            assert_eq!(v["nodes"]["n_dec"]["inputs"]["vae"]["from"], "n_vae:vae");
            // A1111, Forge and Graft write and read the same CFG scale.
            for sampler in ["n_samp", "n_samp2"] {
                assert_eq!(v["nodes"][sampler]["inputs"]["cfg"]["value"], 6.5);
            }
        }
        let f = a1111::parse("a lighthouse\nSteps: 20, Sampler: Euler, Schedule type: Simple, CFG scale: 1, Distilled CFG Scale: 3.5, Seed: 42, Size: 1024x1024, Denoising strength: 0.6").unwrap();
        let any = |k: &str, a: &str| json!({"name": "*", "kind": k, "arch": a});
        let plan = Plan {
            title: "f".into(),
            description: String::new(),
            base: Base::Flux {
                unet: any("diffusion_model", "flux1.dev"),
                clip_l: any("text_encoder", "clip_l"),
                t5: any("text_encoder", "t5xxl"),
                vae: any("vae", "flux1"),
                guidance: 3.5,
            },
            types: types(),
            sampler: "euler".into(),
            scheduler: "simple".into(),
            latent_arch: "flux1".into(),
            preset: "1024x1024".into(),
            loras: vec![],
            vae: None,
            hires: None,
            img2img: Some(0.6),
        };
        let v = build(&f, &plan).unwrap();
        graft_graph::GraphDoc::load(&v.to_string()).unwrap();
        assert!(v["nodes"]["n_samp"]["inputs"].get("negative").is_none());
        assert_eq!(
            v["nodes"]["n_samp"]["inputs"]["latent"]["from"],
            "n_encode:latent"
        );
        let mut few = types();
        few.remove("LoadImage");
        assert!(
            build(&f, &Plan { types: few, ..plan })
                .unwrap_err()
                .contains("LoadImage")
        );
    }
}
