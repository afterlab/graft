//! One model file as the browser shows it: badges from the detection, folder and file name, search text.

use graft_registry::{FileFormat, ModelEntry};
use graft_tokens as tk;

#[derive(Clone, Debug, PartialEq)]
pub struct Badge {
    pub text: String,
    pub ink: tk::ColorRole,
}

impl Badge {
    fn new(text: impl Into<String>, ink: tk::ColorRole) -> Self {
        Self {
            text: text.into(),
            ink,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub entry: ModelEntry,
    pub kind: String,
    pub folder: String,
    pub leaf: String,
    pub badges: Vec<Badge>,
    /// Lower-case text the search box matches against.
    pub search: String,
}

/// "sdxl" -> "SDXL", "flux1.dev" -> "FLUX dev", anything else upper-cased as it is.
pub fn arch_label(id: &str) -> String {
    // Text-encoder subtypes are whole ids (`qwen3_06b`), not family.variant.
    let encoder = match id {
        "qwen3_06b" => Some("Qwen3 0.6B"),
        "qwen3_4b" => Some("Qwen3 4B"),
        "qwen3_8b" => Some("Qwen3 8B"),
        "qwen3vl_4b" => Some("Qwen3-VL 4B"),
        "qwen3vl_8b" => Some("Qwen3-VL 8B"),
        "qwen35_9b" => Some("Qwen3.5 9B"),
        "qwen25vl_7b" => Some("Qwen2.5-VL 7B"),
        "mistral3_24b" => Some("Mistral Small 3 24B"),
        "clip_l" => Some("CLIP-L"),
        "clip_g" => Some("CLIP-G"),
        "t5xxl" => Some("T5-XXL"),
        "umt5_xxl" => Some("umT5-XXL"),
        "qwen3vl_32b_h3" => Some("Qwen3-VL 32B (MiniMax H3)"),
        "qwen35_9b_mmproj" => Some("Qwen3.5 9B vision (mmproj)"),
        "gemma4u_12b" => Some("Gemma 4 12B"),
        "gemma3_12b" => Some("Gemma 3 12B"),
        "byt5_small" => Some("byT5 small"),
        "t5gemma_b" => Some("T5Gemma"),
        "minimax_music3" => Some("MiniMax Music 3"),
        "ace_step" => Some("ACE-Step 1.5"),
        // Annotators, by what they find.
        "hed" => Some("HED"),
        "pidinet" => Some("PiDiNet"),
        "mlsd" => Some("M-LSD"),
        "lineart" => Some("Line art"),
        "lineart_coarse" => Some("Line art, coarse"),
        "lineart_anime" => Some("Line art, anime"),
        "upernet" => Some("UperNet"),
        "bisenet" => Some("BiSeNet"),
        "depth_anything_v2" => Some("Depth Anything V2"),
        "depth_anything_3" => Some("Depth Anything 3"),
        "dwpose_det" => Some("Person detector"),
        "dwpose_pose" => Some("DWPose"),
        "scrfd" => Some("SCRFD"),
        "arcface" => Some("ArcFace"),
        "yunet" => Some("YuNet"),
        "florence2" => Some("Florence-2"),
        "wd_tagger" => Some("WD tagger"),
        _ => None,
    };
    if let Some(name) = encoder {
        return name.to_owned();
    }
    let (family, variant) = match id.split_once('.') {
        Some((f, v)) => (f, Some(v)),
        None => (id, None),
    };
    let family = match family {
        "sdxl" => "SDXL".to_owned(),
        "sd15" => "SD 1.5".to_owned(),
        "flux1" => "FLUX".to_owned(),
        "flux2" => "FLUX.2".to_owned(),
        "flux3" => "FLUX 3".to_owned(),
        "zimage" => "Z-Image".to_owned(),
        "qwen_image21" => "Qwen-Image 2.1".to_owned(),
        "qwen_image" => "Qwen-Image".to_owned(),
        "krea2" => "Krea 2".to_owned(),
        "anima" => "Anima".to_owned(),
        "moss" => "MOSS-Image".to_owned(),
        "wan21" => "Wan 2.1".to_owned(),
        "wan22" => "Wan 2.2".to_owned(),
        "h3" => "MiniMax H3".to_owned(),
        "h3_image" => "MiniMax H3 Image".to_owned(),
        "ltx2" => "LTX-2".to_owned(),
        "hunyuan_video15" => "HunyuanVideo 1.5".to_owned(),
        "whisper" => "Whisper".to_owned(),
        other => other.to_uppercase(),
    };
    let variant = variant.map(|v| match v {
        "klein4b" => "klein 4B".to_owned(),
        "klein9b" => "klein 9B".to_owned(),
        other => variant_name(other).unwrap_or(other).to_owned(),
    });
    match variant {
        Some(v) => format!("{family} {v}"),
        None => family,
    }
}

/// The Wan releases and the speech encoders, as their makers write them.
fn variant_name(id: &str) -> Option<&'static str> {
    Some(match id {
        "t2v1_3b" => "T2V 1.3B",
        "t2v14b" => "T2V 14B",
        "i2v14b" => "I2V 14B",
        "flf2v14b" => "FLF2V 14B",
        "magref14b" => "MAGREF 14B",
        "fun14b" => "Fun 14B",
        "a14b_t2v" => "2.2 T2V A14B",
        "a14b_i2v" => "2.2 I2V A14B",
        "vace1_3b" => "VACE 1.3B",
        "vace14b" => "VACE 14B",
        "vace_a14b" => "2.2 VACE Fun A14B",
        "fun_control_a14b" => "2.2 Fun Control A14B",
        "fun_camera_a14b" => "2.2 Fun Camera A14B",
        "fun_control5b" => "Fun Control 5B",
        "fun_camera5b" => "Fun Camera 5B",
        "ti2v5b" => "TI2V 5B",
        "humo17b" => "HuMo 17B",
        "humo1_7b" => "HuMo 1.7B",
        "scail2" => "SCAIL-2",
        "animate" => "2.2 Animate",
        "animate2" => "2.2 Animate 2",
        "s2v" => "2.2 S2V",
        "infinitetalk" => "InfiniteTalk",
        "wan1_3b" => "1.3B",
        "wan14b" => "14B",
        "wan5b" => "5B",
        "wav2vec2_large" => "wav2vec2 large",
        "wav2vec2_base" => "wav2vec2 base",
        "whisper_large" => "Whisper large",
        _ => return None,
    })
}

fn prediction_label(p: &str) -> String {
    match p {
        "eps" => "eps".to_owned(),
        "v" => "v-pred".to_owned(),
        "v_ztsnr" => "v-pred ztsnr".to_owned(),
        "edm_v" => "EDM v".to_owned(),
        other => other.to_owned(),
    }
}

fn adapter_label(a: &str) -> String {
    match a {
        "locon" => "LoCon".to_owned(),
        "loha" => "LoHa".to_owned(),
        "lokr" => "LoKr".to_owned(),
        other => other.to_owned(),
    }
}

fn format_label(f: FileFormat) -> &'static str {
    match f {
        FileFormat::Safetensors => "safetensors",
        FileFormat::Gguf => "GGUF",
        FileFormat::Pickle => "pickle",
        FileFormat::Cube => "cube",
        FileFormat::Onnx => "ONNX",
        FileFormat::Other => "other",
        FileFormat::Folder => "folder",
    }
}

pub fn format_name(f: FileFormat) -> &'static str {
    format_label(f)
}

impl Row {
    pub fn new(entry: ModelEntry) -> Self {
        let d = &entry.detected;
        let mut badges = Vec::new();
        if d.unsupported.is_some() {
            badges.push(Badge::new("Unsupported", tk::ColorRole::Warn));
        }
        let arch = d.arch.as_ref().map(|a| arch_label(a.as_str()));
        if let Some(arch) = &arch {
            badges.push(Badge::new(arch.clone(), tk::ColorRole::Accent));
        }
        // A subtype that only repeats the architecture ("SDXL" on an SDXL ControlNet) says nothing more.
        if let Some(sub) = d
            .subtype
            .as_deref()
            .map(|s| variant_name(s).map_or_else(|| crate::display::words(s), str::to_owned))
            .filter(|s| arch.as_ref().is_none_or(|a| !a.eq_ignore_ascii_case(s)))
        {
            badges.push(Badge::new(sub, tk::ColorRole::Muted));
        }
        if let Some(p) = &d.prediction {
            badges.push(Badge::new(prediction_label(p), tk::ColorRole::Ok));
        }
        if let Some(dtype) = &d.dtype {
            let text = if entry.format == FileFormat::Gguf {
                format!("GGUF {dtype}")
            } else {
                dtype.clone()
            };
            badges.push(Badge::new(text, tk::ColorRole::Muted));
        } else if entry.format == FileFormat::Gguf {
            badges.push(Badge::new("GGUF", tk::ColorRole::Muted));
        }
        if let Some(a) = &d.adapter {
            badges.push(Badge::new(adapter_label(a), tk::ColorRole::Ok));
        }
        let has = |c: &str| d.capabilities.iter().any(|x| x == c);
        if d.kind.as_str() == "vae" && has("decoder") && !has("encoder") {
            badges.push(Badge::new("decoder only", tk::ColorRole::Muted));
        }
        if entry.format == FileFormat::Pickle {
            badges.push(Badge::new("pickle", tk::ColorRole::Muted));
        }
        if let Some(f) = &entry.folder {
            badges.push(Badge::new(
                format!("folder · {} files", f.files),
                tk::ColorRole::Muted,
            ));
        }
        let (folder, leaf) = title_and_folder(&entry.name);
        let kind = d.kind.to_string();
        let search = format!(
            "{} {} {} {}",
            entry.name,
            kind,
            d.arch
                .as_ref()
                .map(|a| arch_label(a.as_str()))
                .unwrap_or_default(),
            badges
                .iter()
                .map(|b| b.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        )
        .to_lowercase();
        // Z2: a LoRA is also found by its trigger words and base model (sidecars, cached per file).
        let search = format!(
            "{search} {}",
            super::picker::lora::search_words(&kind, &entry.path)
        );
        Self {
            kind,
            folder,
            leaf,
            badges,
            search,
            entry,
        }
    }

    pub fn unsupported(&self) -> bool {
        self.entry.detected.unsupported.is_some()
    }

    /// The one-line "why" of the detection: the matched rule and, for an unsupported file, the reason;
    /// a model folder adds the class its config names.
    pub fn why(&self) -> String {
        let d = &self.entry.detected;
        let why = match &d.unsupported {
            Some(reason) => format!("Unsupported: {reason}. Rule: {}", d.rule),
            None => format!("Detected by rule: {}", d.rule),
        };
        match self.entry.folder.as_ref().and_then(|f| f.config.as_ref()) {
            Some(class) => format!("{why}. Config: {class}"),
            None => why,
        }
    }

    pub fn sha(&self) -> Option<&str> {
        self.entry.sha256.as_ref().map(|s| s.as_str())
    }

    pub fn short_sha(&self) -> Option<String> {
        self.sha().map(|s| s.chars().take(8).collect())
    }
}

/// File names that say nothing about the model (diffusers and Hugging Face folders all use them).
const GENERIC_STEMS: [&str; 4] = [
    "model",
    "diffusion_pytorch_model",
    "pytorch_model",
    "ip_adapter",
];

/// The row's title and the folder line under it, from the root-relative name. A file with a generic
/// name is titled by its folder ("controlnet/my-controlnet/diffusion_pytorch_model.safetensors" reads
/// "my-controlnet", with "controlnet/my-controlnet · diffusion_pytorch_model.safetensors" under it).
fn title_and_folder(name: &str) -> (String, String) {
    let Some((folder, leaf)) = name.rsplit_once('/') else {
        return (String::new(), name.to_owned());
    };
    let stem = leaf.split('.').next().unwrap_or(leaf).to_ascii_lowercase();
    let parent = folder.rsplit('/').next().unwrap_or(folder);
    if GENERIC_STEMS.contains(&stem.as_str()) && !parent.is_empty() {
        (format!("{folder} · {leaf}"), parent.to_owned())
    } else {
        (folder.to_owned(), leaf.to_owned())
    }
}
