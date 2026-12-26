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

/// "sdxl" -> "SDXL", "flux1.dev" -> "FLUX.1 dev", anything else upper-cased as it is.
pub fn arch_label(id: &str) -> String {
    if let Some(name) = whole_name(id) {
        return name.to_owned();
    }
    let (family, variant) = match id.split_once('.') {
        Some((f, v)) => (f, Some(v)),
        None => (id, None),
    };
    let family = match family {
        "sdxl" => "SDXL".to_owned(),
        "sd15" => "SD 1.5".to_owned(),
        "flux1" => "FLUX.1".to_owned(),
        "flux2" => "FLUX.2".to_owned(),
        "flux3" => "FLUX 3".to_owned(),
        "zimage" => "Z-Image".to_owned(),
        "qwen_image21" => "Qwen-Image 2.1".to_owned(),
        "qwen_image" => "Qwen-Image".to_owned(),
        "krea2" => "Krea 2".to_owned(),
        "ideogram46" => "Ideogram 4.6".to_owned(),
        "anima" => "Anima".to_owned(),
        "moss" => "MOSS-Image".to_owned(),
        "wan21" => "Wan 2.1".to_owned(),
        "wan22" => "Wan 2.2".to_owned(),
        "h3" => "MiniMax H3".to_owned(),
        "h3_image" => "MiniMax H3 Image".to_owned(),
        "ltx2" => "LTX-2.5".to_owned(),
        "sana_video25" => "SANA-Video 2.5".to_owned(),
        "sensenova_u16" => "SenseNova U1.6".to_owned(),
        "hunyuan_video15" => "HunyuanVideo 1.5".to_owned(),
        "whisper" => "Whisper".to_owned(),
        other => other.to_uppercase(),
    };
    let variant = variant.map(|v| match v {
        "klein4b" => "klein 4B".to_owned(),
        "klein9b" => "klein 9B".to_owned(),
        "layered" => "Layered".to_owned(),
        "krea" => "Krea dev".to_owned(),
        "kontext" | "fill" | "depth" | "canny" => format!("{} dev", crate::display::words(v)),
        other => variant_name(other).unwrap_or(other).to_owned(),
    });
    match variant {
        // Wan 2.2's 14B models have the layout of Wan 2.1 (`wan21.a14b_i2v`); their names say 2.2.
        Some(v) if v.starts_with("2.2 ") => format!("Wan {v}"),
        Some(v) => format!("{family} {v}"),
        None => family,
    }
}

/// The ids that are a name of their own (`qwen3_06b`, `dinov3`), not a family and its variant.
fn whole_name(id: &str) -> Option<&'static str> {
    Some(match id {
        "qwen3_06b" => "Qwen3 0.6B",
        "qwen3_4b" => "Qwen3 4B",
        "qwen3_8b" => "Qwen3 8B",
        "qwen3vl_4b" => "Qwen3-VL 4B",
        "qwen3vl_8b" => "Qwen3-VL 8B",
        "qwen35_9b" => "Qwen3.5 9B",
        "qwen25vl_7b" => "Qwen2.5-VL 7B",
        "mistral3_24b" => "Mistral Small 3 24B",
        "clip_l" => "CLIP-L",
        "clip_g" => "CLIP-G",
        "t5xxl" => "T5-XXL",
        "umt5_xxl" => "umT5-XXL",
        "qwen3vl_32b_h3" => "Qwen3-VL 32B (MiniMax H3)",
        "qwen35_9b_mmproj" => "Qwen3.5 9B vision (mmproj)",
        "gemma4u_12b" => "Gemma 4 12B",
        "gemma3_12b" => "Gemma 3 12B",
        "byt5_small" => "byT5 small",
        "t5gemma_b" => "T5Gemma",
        "minimax_music3" => "MiniMax Music 3",
        "ace_step" | "ace_step_lm" => "ACE-Step 1.5",
        "ace_flash" | "ace_flash_lm" => "ACE Music V1 Flash",
        "stable_audio" => "Stable Audio 3",
        "moss_sfx" => "MOSS-SoundEffect",
        "qwen3_1.7b" => "Qwen3 1.7B",
        "yue2" => "YuE2",
        "qwen3_14b" => "Qwen3 14B",
        "qwen3_32b" => "Qwen3 32B",
        "qwen3_embedding" => "Qwen3 Embedding",
        "qwen3vl_2b" => "Qwen3-VL 2B",
        "qwen3vl_32b" => "Qwen3-VL 32B",
        "qwen35_2b" => "Qwen3.5 2B",
        "qwen35_4b" => "Qwen3.5 4B",
        "qwen35_27b" => "Qwen3.5 / 3.8 27B",
        "qwen25vl_3b" => "Qwen2.5-VL 3B",
        // Pictures read by a model.
        "siglip" => "SigLIP",
        "eva02_clip" => "EVA02-CLIP",
        "vit_h" => "ViT-H",
        "dinov2" => "DINOv2",
        "dinov3" => "DINOv3",
        "birefnet" => "BiRefNet",
        "sam3" => "SAM 3",
        // Speech, sound and stems.
        "wav2vec2_large" => "wav2vec2 large",
        "wav2vec2_base" => "wav2vec2 base",
        "whisper_large" => "Whisper large",
        "kokoro" => "Kokoro",
        "spacy_en" => "spaCy English",
        "chatterbox" => "Chatterbox",
        "chatterbox_turbo" => "Chatterbox Turbo",
        "chatterbox_multilingual" => "Chatterbox multilingual",
        "perth" => "Perth",
        "qwen3_tts" => "Qwen3-TTS",
        "whisper_stt" => "Whisper",
        "cohere_stt" => "Cohere Transcribe",
        "voxcpm2" => "VoxCPM2",
        "omnivoice" => "OmniVoice",
        "overtone" => "Overtone",
        "mmaudio_16k" => "MMAudio 16 kHz",
        "mmaudio_44k" => "MMAudio 44.1 kHz",
        "demucs" => "Demucs",
        "roformer" => "RoFormer",
        "bs_roformer" => "BS-RoFormer",
        "mel_band_roformer" => "Mel-Band RoFormer",
        // 3D.
        "trellis2" => "TRELLIS.2",
        "hunyuan3d" | "hunyuan3d_vae" => "Hunyuan3D 2.1",
        "hunyuan3d_paint" | "hunyuan3d_paint_vae" => "Hunyuan3D 2.1 paint",
        "pixal3d" => "Pixal3D",
        "pixal3d_encoder" => "Pixal3D encoder",
        "direct3d_v3" => "Direct3D-V3",
        "direct3d_v3_encoder" => "Direct3D-V3 image encoder",
        "sharp" => "Apple Sharp",
        "flito" => "Apple FLiTo",
        // Restoration.
        "seedvr2" | "seedvr2_vae" => "SeedVR2",
        "relayvsr" => "RelayVSR",
        "relayvsr_decoder" => "RelayVSR decoder",
        "kandinsky_imagesr" => "Kandinsky ImageSR",
        "kandinsky_vsr" => "Kandinsky VSR",
        "kandinsky_vsr_upscaler" => "Kandinsky VSR latent upscaler",
        "obssplat" => "ObsSplat",
        "loxi_edit" => "Loxi-Edit",
        "kandinsky_vsr_vae" => "Kandinsky VSR VAE",
        "taomate_refvsr" => "TaoMate-RefVSR",
        "rife" => "RIFE",
        "film" => "FILM",
        // Annotators, by what they find.
        "hed" => "HED",
        "pidinet" => "PiDiNet",
        "mlsd" => "M-LSD",
        "lineart" => "Line art",
        "lineart_coarse" => "Line art, coarse",
        "lineart_anime" => "Line art, anime",
        "upernet" => "UperNet",
        "bisenet" => "BiSeNet",
        "depth_anything_v2" => "Depth Anything V2",
        "depth_anything_3" => "Depth Anything 3",
        "dwpose_det" => "Person detector",
        "dwpose_pose" => "DWPose",
        "scrfd" => "SCRFD",
        "arcface" => "ArcFace",
        "yunet" => "YuNet",
        "florence2" => "Florence-2",
        "unlimited_svg" => "Unlimited-SVG",
        "wd_tagger" => "WD tagger",
        _ => return None,
    })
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
        "relayvsr" => "RelayVSR",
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
            .map(|s| {
                variant_name(s)
                    .or_else(|| whole_name(s))
                    .map_or_else(|| crate::display::words(s), str::to_owned)
            })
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

#[cfg(test)]
mod tests {
    use super::arch_label;

    #[test]
    fn families_and_releases_read_as_their_makers_write_them() {
        for (id, shown) in [
            ("sdxl", "SDXL"),
            ("flux1.dev", "FLUX.1 dev"),
            ("flux1.kontext", "FLUX.1 Kontext dev"),
            ("wan21.i2v14b", "Wan 2.1 I2V 14B"),
            ("wan21.a14b_i2v", "Wan 2.2 I2V A14B"),
            ("wan22.ti2v5b", "Wan 2.2 TI2V 5B"),
            ("ltx2", "LTX-2.5"),
            ("trellis2", "TRELLIS.2"),
            ("ace_flash", "ACE Music V1 Flash"),
        ] {
            assert_eq!(arch_label(id), shown);
        }
    }

    /// No architecture of Graft's own packs, templates or examples is shown as its id ("ACE_FLASH", "BIREFNET").
    #[test]
    fn every_shipped_architecture_has_a_name() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = Vec::new();
        for dir in ["assets/templates", "examples"] {
            files.extend(
                std::fs::read_dir(root.join(dir))
                    .unwrap()
                    .map(|e| e.unwrap().path()),
            );
        }
        for pack in std::fs::read_dir(root.join("python/plugins")).unwrap() {
            files.push(pack.unwrap().path().join("graft-plugin.json"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for file in files.iter().filter(|f| f.is_file()) {
            let Ok(doc) = serde_json::from_str(&std::fs::read_to_string(file).unwrap()) else {
                continue;
            };
            collect(&doc, &mut ids);
        }
        assert!(ids.len() > 80, "only {} found", ids.len());
        let raw: Vec<_> = ids
            .iter()
            .filter(|id| {
                arch_label(id) == id.to_uppercase()
                    && !["sdxl", "hed", "scrfd"].contains(&id.as_str())
            })
            .collect();
        assert!(raw.is_empty(), "shown as their ids: {raw:?}");
    }

    /// The `arch` of every model a file names, and the `id` of every architecture a pack brings.
    fn collect(value: &serde_json::Value, out: &mut std::collections::BTreeSet<String>) {
        use serde_json::Value;
        match value {
            Value::Object(map) => {
                for (key, inner) in map {
                    match (key.as_str(), inner) {
                        ("arch", Value::String(id)) => drop(out.insert(id.clone())),
                        ("arch", Value::Array(ids)) => {
                            out.extend(ids.iter().filter_map(Value::as_str).map(str::to_owned))
                        }
                        ("archs", Value::Array(archs)) => out.extend(
                            archs
                                .iter()
                                .filter_map(|a| a["id"].as_str())
                                .map(str::to_owned),
                        ),
                        _ => collect(inner, out),
                    }
                }
            }
            Value::Array(list) => list.iter().for_each(|v| collect(v, out)),
            _ => {}
        }
    }
}
