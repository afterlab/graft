//! The generation settings A1111, Forge and Civitai write into an image (the "parameters" text):
//!
//! ```text
//! <prompt, any number of lines>
//! Negative prompt: <negative prompt, any number of lines>
//! Steps: 20, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 7, Seed: 1, Size: 832x1216, Model: name, ...
//! ```
//!
//! The last line holds "key: value" pairs separated by commas; a value may be quoted ("a, b") or a JSON
//! list or object (Civitai resources). LoRAs are `<lora:name:weight>` tags in the prompt.

/// One `<lora:name:te:unet>` tag (`<lyco:...>` too).
#[derive(Clone, Debug, PartialEq)]
pub struct LoraTag {
    pub name: String,
    pub te: f64,
    pub unet: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hires {
    pub scale: f64,
    /// Explicit target size ("Hires resize"); wins over the scale.
    pub resize: Option<(u32, u32)>,
    /// 0 or absent: the first pass's step count.
    pub steps: Option<u32>,
    pub upscaler: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Params {
    /// The prompt with its LoRA tags taken out.
    pub positive: String,
    pub negative: String,
    pub steps: Option<u32>,
    pub sampler: Option<String>,
    pub schedule: Option<String>,
    pub cfg: Option<f64>,
    /// Forge's FLUX.1 guidance ("Distilled CFG Scale").
    pub distilled_cfg: Option<f64>,
    pub seed: Option<i64>,
    pub size: Option<(u32, u32)>,
    pub model: Option<String>,
    pub model_hash: Option<String>,
    pub vae: Option<String>,
    pub clip_skip: Option<u32>,
    pub denoise: Option<f64>,
    pub hires: Option<Hires>,
    pub loras: Vec<LoraTag>,
    /// Forge's extra modules (text encoders, VAE of a FLUX file): "Module 1: ae".
    pub modules: Vec<String>,
    /// "Version: v1.10.1", "Version: f2.0.1v1.10.1-…" (Forge), absent for most Civitai images.
    pub version: Option<String>,
    /// Pairs that no node setting takes (hashes, extensions' settings), in file order.
    pub other: Vec<(String, String)>,
}

/// Keys whose values are bookkeeping, not settings: never reported as "not applied".
const QUIET: &[&str] = &[
    "Model hash",
    "VAE hash",
    "Lora hashes",
    "TI hashes",
    "Hashes",
    "Version",
    "Civitai resources",
    "Civitai metadata",
    "Created Date",
    "Emphasis",
    "Downcast alphas_cumprod",
    "Pad conds",
    "Pad conds v0",
    "Discard penultimate sigma",
    "Hires prompt",
    "Hires negative prompt",
    "Hires sampler",
    "Hires schedule type",
    "Hires CFG Scale",
    "Hires Distilled CFG Scale",
    "Hires Module 1",
    "Diffusion in Low Bits",
    "Beta schedule alpha",
    "Beta schedule beta",
    "Schedule max sigma",
    "Schedule min sigma",
    "Schedule rho",
    "Hires checkpoint",
    "Token merging ratio",
    "Token merging ratio hr",
];

/// The settings of a "parameters" text, or None when it is not one (no "Steps:" settings line).
pub fn parse(text: &str) -> Option<Params> {
    let text = text.replace("\r\n", "\n");
    let lines: Vec<&str> = text.lines().collect();
    let settings_at = lines.iter().rposition(|l| is_settings_line(l))?;
    let pairs = split_pairs(lines[settings_at]);
    let mut p = Params::default();
    let (mut positive, mut negative, mut in_negative) = (Vec::new(), Vec::new(), false);
    for line in &lines[..settings_at] {
        if let Some(rest) = line.strip_prefix("Negative prompt:") {
            in_negative = true;
            negative.push(rest.trim_start());
        } else if in_negative {
            negative.push(line);
        } else {
            positive.push(*line);
        }
    }
    // Lines after the settings line (rare: some tools append a "Template:" block) are ignored.
    let (prompt, loras) = take_lora_tags(positive.join("\n").trim());
    p.positive = prompt;
    p.loras = loras;
    p.negative = negative.join("\n").trim().to_owned();
    let (mut hires_scale, mut hires_resize, mut hires_steps, mut hires_upscaler) =
        (None, None, None, None);
    for (key, value) in pairs {
        let v = value.as_str();
        match key.as_str() {
            "Steps" => p.steps = v.parse().ok(),
            "Sampler" => {
                p.sampler = Some(v.to_owned()).filter(|s| !s.is_empty() && s != "undefined")
            }
            "Schedule type" => p.schedule = Some(v.to_owned()),
            "CFG scale" => p.cfg = v.parse().ok(),
            "Distilled CFG Scale" => p.distilled_cfg = v.parse().ok(),
            "Seed" => p.seed = v.parse().ok(),
            "Size" => p.size = size(v),
            "Model" => p.model = Some(v.to_owned()),
            "Model hash" => p.model_hash = Some(v.to_lowercase()),
            "VAE" => p.vae = Some(v.to_owned()),
            "Clip skip" => p.clip_skip = v.parse().ok(),
            "Denoising strength" => p.denoise = v.parse().ok(),
            "Hires upscale" => hires_scale = v.parse().ok(),
            "Hires resize" => hires_resize = size(v),
            "Hires steps" => hires_steps = v.parse().ok(),
            "Hires upscaler" => hires_upscaler = Some(v.to_owned()),
            "Version" => p.version = Some(v.to_owned()),
            k if k.starts_with("Module ") => p.modules.push(v.to_owned()),
            k if QUIET.contains(&k) => {}
            _ => p.other.push((key, value)),
        }
    }
    if hires_scale.is_some() || hires_resize.is_some() || hires_upscaler.is_some() {
        p.hires = Some(Hires {
            scale: hires_scale.unwrap_or(2.0),
            resize: hires_resize,
            steps: hires_steps.filter(|s| *s > 0),
            upscaler: hires_upscaler,
        });
    }
    Some(p)
}

/// The settings line: starts with "Steps: <number>" and has at least three pairs.
fn is_settings_line(line: &str) -> bool {
    let line = line.trim();
    line.strip_prefix("Steps:")
        .is_some_and(|r| r.trim_start().starts_with(|c: char| c.is_ascii_digit()))
        && split_pairs(line).len() >= 3
}

fn size(v: &str) -> Option<(u32, u32)> {
    let (w, h) = v.split_once('x')?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}

/// "k: v, k: "quoted, value", k: [json, list], ..." as (key, value) pairs.
pub(crate) fn split_pairs(line: &str) -> Vec<(String, String)> {
    let chars: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        while i < chars.len() && (chars[i] == ',' || chars[i].is_whitespace()) {
            i += 1;
        }
        let start = i;
        while i < chars.len() && chars[i] != ':' && chars[i] != ',' {
            i += 1;
        }
        if i >= chars.len() || chars[i] == ',' {
            continue;
        }
        let key: String = chars[start..i].iter().collect::<String>().trim().to_owned();
        i += 1;
        while i < chars.len() && chars[i] == ' ' {
            i += 1;
        }
        let value = match chars.get(i) {
            Some('"') => {
                let mut v = String::new();
                i += 1;
                while i < chars.len() && chars[i] != '"' {
                    if chars[i] == '\\' && i + 1 < chars.len() {
                        i += 1;
                    }
                    v.push(chars[i]);
                    i += 1;
                }
                i += 1;
                v
            }
            Some('[' | '{') => {
                let begin = i;
                let (mut depth, mut in_str) = (0i32, false);
                while i < chars.len() {
                    let c = chars[i];
                    if in_str {
                        if c == '\\' {
                            i += 1;
                        } else if c == '"' {
                            in_str = false;
                        }
                    } else if c == '"' {
                        in_str = true;
                    } else if c == '[' || c == '{' {
                        depth += 1;
                    } else if c == ']' || c == '}' {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    i += 1;
                }
                chars[begin..i.min(chars.len())].iter().collect()
            }
            _ => {
                let begin = i;
                while i < chars.len() && chars[i] != ',' {
                    i += 1;
                }
                chars[begin..i].iter().collect::<String>().trim().to_owned()
            }
        };
        if !key.is_empty() && key.len() <= 64 {
            out.push((key, value));
        }
    }
    out
}

/// The prompt without its `<lora:…>` / `<lyco:…>` tags, and the tags.
fn take_lora_tags(prompt: &str) -> (String, Vec<LoraTag>) {
    let mut out = String::new();
    let mut tags = Vec::new();
    let mut rest = prompt;
    while let Some(at) = rest.find('<') {
        let (before, tail) = rest.split_at(at);
        out.push_str(before);
        let Some(end) = tail.find('>') else {
            out.push_str(tail);
            rest = "";
            break;
        };
        let inner = &tail[1..end];
        let mut parts = inner.split(':');
        match parts.next().map(str::trim) {
            Some("lora" | "lyco") => {
                let name = parts.next().unwrap_or("").trim().to_owned();
                let (mut te, mut unet) = (None, None);
                for (n, part) in parts.enumerate() {
                    let part = part.trim();
                    if let Some(v) = part.strip_prefix("te=") {
                        te = v.parse().ok();
                    } else if let Some(v) = part.strip_prefix("unet=") {
                        unet = v.parse().ok();
                    } else if n == 0 {
                        te = part.parse().ok();
                    } else if n == 1 {
                        unet = part.parse().ok();
                    }
                }
                let te = te.unwrap_or(1.0);
                if !name.is_empty() {
                    tags.push(LoraTag {
                        name,
                        te,
                        unet: unet.unwrap_or(te),
                    });
                }
            }
            _ => out.push_str(&tail[..=end]),
        }
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    if tags.is_empty() {
        return (out, tags);
    }
    // Tidy what a removed tag leaves (empty comma segments, doubled spaces), line by line.
    let tidy = out
        .lines()
        .map(|line| {
            line.split(',')
                .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(", ")
        })
        .collect::<Vec<_>>()
        .join("\n");
    (tidy.trim().to_owned(), tags)
}

/// Graft sampler ids for an A1111 sampler name, most faithful first, and the schedule an old
/// combined name implies ("DPM++ 2M Karras"). The caller takes the first id the Sampler node offers.
pub fn sampler_ids(name: &str) -> (Vec<&'static str>, Option<&'static str>) {
    let mut n = name.trim().to_owned();
    let mut implied = None;
    for (suffix, sched) in [(" Karras", "karras"), (" Exponential", "exponential")] {
        if let Some(base) = n.strip_suffix(suffix) {
            n = base.to_owned();
            implied = Some(sched);
        }
    }
    let ids: &[&str] = match n.as_str() {
        "Euler" => &["euler"],
        "Euler a" => &["euler_ancestral"],
        "Heun" => &["heun", "euler"],
        "LMS" => &["lms", "euler"],
        "DPM2" => &["dpm_2", "euler"],
        "DPM2 a" => &["dpm_2_ancestral", "euler_ancestral"],
        "DPM++ 2S a" => &["dpmpp_2s_ancestral", "euler_ancestral"],
        "DPM++ 2M" => &["dpmpp_2m"],
        "DPM++ SDE" => &["dpmpp_sde"],
        "DPM++ 2M SDE" => &["dpmpp_2m_sde"],
        "DPM++ 2M SDE Heun" => &["dpmpp_2m_sde_heun", "dpmpp_2m_sde"],
        "DPM++ 3M SDE" => &["dpmpp_3m_sde"],
        "DPM fast" => &["dpm_fast", "euler"],
        "DPM adaptive" => &["dpm_adaptive", "euler"],
        "Restart" => &["restart", "euler"],
        "DDIM" | "DDIM CFG++" => &["ddim"],
        "PLMS" => &["plms", "euler"],
        "UniPC" => &["uni_pc"],
        "LCM" => &["lcm", "euler"],
        "Euler CFG++" => &["euler_cfg_pp", "euler"],
        "Euler a CFG++" => &["euler_ancestral_cfg_pp", "euler_ancestral"],
        "DPM++ 2M CFG++" => &["dpmpp_2m_cfg_pp", "dpmpp_2m"],
        _ => &[],
    };
    (ids.to_vec(), implied)
}

/// Graft scheduler ids for an A1111 "Schedule type", most faithful first; "Automatic" takes the
/// sampler's usual schedule (Karras for the DPM samplers).
pub fn scheduler_ids(schedule: Option<&str>, sampler: &str) -> Vec<&'static str> {
    let ids: &[&str] = match schedule.map(str::trim) {
        Some("Karras") => &["karras"],
        Some("Exponential") => &["exponential"],
        Some("SGM Uniform") => &["sgm_uniform"],
        Some("Simple") => &["simple"],
        Some("Normal") => &["normal"],
        Some("Uniform") => &["normal"],
        Some("Beta") => &["beta"],
        Some("DDIM") => &["ddim_uniform", "normal"],
        Some("Align Your Steps")
        | Some("Align Your Steps GITS")
        | Some("Align Your Steps 11")
        | Some("Align Your Steps 32") => &["align_your_steps", "karras"],
        Some("Polyexponential") => &["polyexponential", "exponential"],
        Some("KL Optimal") => &["kl_optimal", "karras"],
        Some("Turbo") => &["turbo", "simple"],
        _ if sampler.starts_with("dpm") => &["karras"],
        _ => &["normal"],
    };
    ids.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    const A1111: &str = "masterpiece, a fox in snow, <lora:fluffy_v2:0.8>, detailed\nsecond line\nNegative prompt: blurry, lowres\nwatermark\nSteps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 6.5, Seed: 3141592653, Size: 832x1216, Model hash: 1449e5b0b9, Model: exampleXL_v1, VAE hash: 235745af8d, VAE: example_vae.safetensors, Denoising strength: 0.4, Clip skip: 2, Hires upscale: 1.5, Hires steps: 12, Hires upscaler: 4x-Example, Lora hashes: \"fluffy_v2: 8a1b2c3d4e5f\", ADetailer model: face_example.pt, Version: v1.10.1";
    const FORGE_FLUX: &str = "a lighthouse at night\nSteps: 20, Sampler: Euler, Schedule type: Simple, CFG scale: 1, Distilled CFG Scale: 3.5, Seed: 42, Size: 1024x1024, Model hash: 275ef623d3, Model: flux-example-v1, Module 1: ae, Module 2: clip_l, Module 3: t5_encoder, Version: f2.0.1v1.10.1-previous-313-g8a042934";
    const CIVITAI: &str = "portrait of a knight\nNegative prompt: bad hands\nSteps: 30, CFG scale: 5, Sampler: DPM++ 2M Karras, Seed: 7, Size: 512x768, Clip skip: 2, Created Date: 2025-01-01T00:00:00.0000000Z, Civitai resources: [{\"type\":\"checkpoint\",\"modelVersionId\":1, \"modelName\":\"Dream, Shaper\"}], Civitai metadata: {}";

    #[test]
    fn a1111_line() {
        let p = parse(A1111).unwrap();
        assert_eq!(
            p.positive,
            "masterpiece, a fox in snow, detailed\nsecond line"
        );
        assert_eq!(p.negative, "blurry, lowres\nwatermark");
        assert_eq!(
            (p.steps, p.cfg, p.seed, p.size),
            (Some(28), Some(6.5), Some(3_141_592_653), Some((832, 1216)))
        );
        assert_eq!(
            (p.sampler.as_deref(), p.schedule.as_deref()),
            (Some("DPM++ 2M"), Some("Karras"))
        );
        assert_eq!(
            (
                p.model.as_deref(),
                p.model_hash.as_deref(),
                p.vae.as_deref()
            ),
            (
                Some("exampleXL_v1"),
                Some("1449e5b0b9"),
                Some("example_vae.safetensors")
            )
        );
        assert_eq!((p.clip_skip, p.denoise), (Some(2), Some(0.4)));
        assert_eq!(
            p.hires,
            Some(Hires {
                scale: 1.5,
                resize: None,
                steps: Some(12),
                upscaler: Some("4x-Example".into())
            })
        );
        assert_eq!(
            p.loras,
            vec![LoraTag {
                name: "fluffy_v2".into(),
                te: 0.8,
                unet: 0.8
            }]
        );
        assert_eq!(
            p.other,
            vec![("ADetailer model".to_owned(), "face_example.pt".to_owned())]
        );
    }

    #[test]
    fn forge_and_civitai() {
        let p = parse(FORGE_FLUX).unwrap();
        assert_eq!(
            (p.distilled_cfg, p.cfg, p.schedule.as_deref()),
            (Some(3.5), Some(1.0), Some("Simple"))
        );
        assert_eq!(p.modules, vec!["ae", "clip_l", "t5_encoder"]);
        assert!(p.version.unwrap().starts_with("f2."));
        assert!(p.other.is_empty());
        let c = parse(CIVITAI).unwrap();
        assert_eq!(
            (c.sampler.as_deref(), c.size, c.clip_skip),
            (Some("DPM++ 2M Karras"), Some((512, 768)), Some(2))
        );
        assert!(c.other.is_empty(), "{:?}", c.other);
        assert_eq!(
            sampler_ids("DPM++ 2M Karras"),
            (vec!["dpmpp_2m"], Some("karras"))
        );
        assert_eq!(scheduler_ids(None, "euler_ancestral"), vec!["normal"]);
        assert!(parse("just a prompt\nwith two lines").is_none());
        assert!(parse("{\"format\": \"graft.graph\"}").is_none());
    }

    #[test]
    fn lora_tags() {
        let (text, tags) =
            take_lora_tags("<lora:a:0.5:0.7> cat, <lyco:b:te=0.2:unet=0.9>, <hypernet:h:1> dog");
        assert_eq!(
            tags,
            vec![
                LoraTag {
                    name: "a".into(),
                    te: 0.5,
                    unet: 0.7
                },
                LoraTag {
                    name: "b".into(),
                    te: 0.2,
                    unet: 0.9
                }
            ]
        );
        assert_eq!(text, "cat, <hypernet:h:1> dog");
    }
}
