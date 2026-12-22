//! Constant values (documents store plain JSON, interpreted against the port type at validation).

use crate::{ArchId, ModelKind, string_id};
use serde::{Deserialize, Serialize};

string_id!(
    /// Lower-case hex SHA-256 of a file (64 chars). Interoperable with community hashes.
    Sha256
);

/// The typed interpretation of a constant input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ConstValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Seed(SeedSpec),
    /// A model file or, with `ModelRef.folder`, a model folder.
    ModelFile(ModelRef),
    File(FileRef),
    List(Vec<ConstValue>),
}

/// `{ "mode": "random", "value": 0 }`, `value` at most [`SeedSpec::MAX`]. A whole number alone is that seed,
/// fixed: what an input that used to be an `Int` has saved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(try_from = "SeedForm")]
pub struct SeedSpec {
    pub mode: SeedMode,
    pub value: u64,
}

impl SeedSpec {
    /// The largest seed. The app draws random seeds below 2^53, which every JSON reader keeps exact.
    pub const MAX: u64 = i64::MAX as u64;
}

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
enum SeedForm {
    Whole(u64),
    /// `42.0`, which an `Int` input takes too.
    Real(f64),
    Full {
        mode: SeedMode,
        value: u64,
    },
}

impl TryFrom<SeedForm> for SeedSpec {
    type Error = String;
    fn try_from(form: SeedForm) -> Result<Self, String> {
        let fixed = |value| Self {
            mode: SeedMode::Fixed,
            value,
        };
        match form {
            SeedForm::Whole(n) => Ok(fixed(n)),
            SeedForm::Real(f) if f.fract() == 0.0 && (0.0..9.0e15).contains(&f) => {
                Ok(fixed(f as u64))
            }
            SeedForm::Real(f) => Err(format!("{f} is not a whole number from 0 up")),
            SeedForm::Full { mode, value } => Ok(Self { mode, value }),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SeedMode {
    Fixed,
    Random,
    Increment,
}

/// A model file referenced by content hash plus a friendly name (and optional download sources).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelRef {
    /// Canonical identity. Absent until the file was hashed; resolution then falls back to `name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
    /// Friendly name, e.g. `sdxl-vpred.safetensors`. Never an absolute path.
    pub name: String,
    pub kind: ModelKind,
    /// Detected architecture, cached in the document so it types offline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<ArchId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// The reference names a model folder (`ModelDir<kind>`): `name` is the folder's root-relative
    /// path and `sha256` the content hash over its files.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub folder: bool,
    /// Download sources (recipes; product scope). One of a kind this build does not know is left out.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "known_sources"
    )]
    pub sources: Vec<ModelSource>,
}

fn known_sources<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<ModelSource>, D::Error> {
    let all = Vec::<serde_json::Value>::deserialize(d)?;
    Ok(all
        .into_iter()
        .filter_map(|source| serde_json::from_value(source).ok())
        .collect())
}

/// Whether a file of this kind only works with its own model family, so "any file" is no answer.
pub fn needs_family(kind: &ModelKind) -> bool {
    matches!(
        kind.as_str(),
        "checkpoint"
            | "diffusion_model"
            | "vae"
            | "text_encoder"
            | "lora"
            | "controlnet"
            | "ipadapter"
            | "identity_adapter"
            | "clip_vision"
            | "model_patch"
            | "style_model"
    )
}

/// The release a family's autoencoder or text encoder slot needs, by its published file name.
pub fn release_of(kind: &str, arch: &str) -> Option<&'static str> {
    Some(match (kind, arch) {
        ("vae", "qwen_image") => "the Qwen-Image VAE (qwen_image_vae.safetensors)",
        ("vae", "qwen_image.layered") => {
            "the Qwen-Image-Layered VAE (qwen_image_layered_vae.safetensors)"
        }
        ("vae", "qwen_image21") => "the Qwen-Image 2.1 VAE (qwen_image_2.1_vae_bf16.safetensors)",
        ("vae", "flux2") => "the FLUX.2 VAE (flux2-vae.safetensors)",
        ("vae", a) if a == "flux1" || a.starts_with("flux1.") => "the FLUX.1 VAE (ae.safetensors)",
        ("vae", "sdxl") => "an SDXL VAE (sdxl_vae.safetensors)",
        ("vae", "sd15") => "an SD 1.x VAE (vae-ft-mse-840000-ema-pruned.safetensors)",
        ("vae", "wan21") => "the Wan 2.1 VAE (wan_2.1_vae.safetensors)",
        ("vae", "wan22") => "the Wan 2.2 VAE (wan2.2_vae.safetensors)",
        ("diffusion_model", "wan21.t2v1_3b") => "Wan 2.1 T2V 1.3B",
        ("diffusion_model", "wan21.t2v14b") => "Wan 2.1 T2V 14B",
        ("diffusion_model", "wan21.i2v14b") => "Wan 2.1 I2V 14B",
        ("diffusion_model", "wan21.flf2v14b") => "Wan 2.1 FLF2V 14B",
        ("diffusion_model", "wan21.magref14b") => "MAGREF 14B (a file whose name says magref)",
        ("diffusion_model", "wan21.a14b_t2v") => {
            "a Wan 2.2 T2V A14B expert (a file whose name says high_noise or low_noise)"
        }
        ("diffusion_model", "wan21.a14b_i2v") => {
            "a Wan 2.2 I2V A14B expert (a file whose name says high_noise or low_noise)"
        }
        ("diffusion_model", "wan21.vace1_3b") => "Wan 2.1 VACE 1.3B",
        ("diffusion_model", "wan21.vace14b") => "Wan 2.1 VACE 14B",
        ("diffusion_model", "wan21.vace_a14b") => {
            "a Wan 2.2 VACE Fun A14B expert (a file whose name says high_noise or low_noise)"
        }
        ("diffusion_model", "wan22.ti2v5b") => "Wan 2.2 TI2V 5B",
        ("diffusion_model", "wan22.fun_control5b") => "Wan 2.2 Fun Control 5B",
        ("diffusion_model", "wan21.humo17b") => "Wan HuMo 17B",
        ("diffusion_model", "wan21.humo1_7b") => "Wan HuMo 1.7B",
        ("diffusion_model", "wan21.scail2") => "SCAIL-2 (Wan 2.1 14B)",
        ("diffusion_model", "wan21.animate") => "Wan 2.2 Animate 14B",
        ("diffusion_model", "wan21.s2v") => "Wan 2.2 S2V 14B",
        ("text_encoder", "umt5_xxl") => "the umT5-XXL text encoder",
        ("text_encoder", "gemma4u_12b") => "the Gemma 4 12B text encoder of LTX-2.5",
        ("text_encoder", "byt5_small") => "the byT5 glyph encoder",
        ("text_encoder", "qwen3vl_32b_h3") => "the Qwen3-VL 32B text encoder of MiniMax H3",
        ("clip_vision", "vit_h") => "CLIP ViT-H (clip_vision_h.safetensors)",
        ("clip_vision", "siglip") => "SigLIP (sigclip_vision_patch14_384.safetensors)",
        ("audio_encoder", "wav2vec2_large") => "the large wav2vec2 speech encoder",
        ("audio_encoder", "wav2vec2_base") => "the base wav2vec2 speech encoder",
        ("audio_encoder", "whisper_large") => "Whisper large-v3",
        ("text_encoder", "clip_l") => "the CLIP-L text encoder (clip_l.safetensors)",
        ("text_encoder", "t5xxl") => "the T5-XXL text encoder (t5xxl_fp8_e4m3fn.safetensors)",
        ("text_encoder", "qwen25vl_7b") => "the Qwen2.5-VL 7B text encoder",
        ("text_encoder", "qwen3vl_4b") => "the Qwen3-VL 4B text encoder",
        ("text_encoder", "qwen3vl_8b") => "the Qwen3-VL 8B text encoder",
        ("text_encoder", "qwen3_06b") => "the Qwen3 0.6B text encoder",
        ("text_encoder", "qwen3_1.7b") => "the Qwen3 1.7B text encoder of MOSS-SoundEffect",
        ("text_encoder", "qwen3_4b") => "the Qwen3 4B text encoder",
        ("text_encoder", "qwen3_8b") => "the Qwen3 8B text encoder",
        ("text_encoder", "qwen35_9b") => "the Qwen3.5 9B text encoder",
        ("text_encoder", "mistral3_24b") => "the Mistral-Small-3 24B text encoder",
        ("text_encoder", "t5gemma_b") => "the T5Gemma text encoder of Stable Audio 3",
        ("text_encoder", "minimax_music3") => "the text encoder of MiniMax Music 3",
        ("text_encoder", "ace_step") => "the Qwen3-Embedding 0.6B folder of ACE-Step 1.5",
        ("text_encoder", "qwen35_9b_mmproj") => "the vision file (mmproj) of Qwen3.5 9B",
        _ => return None,
    })
}

impl ModelRef {
    /// What to tell the user when nothing resolves: the name is a pattern (it holds a `*`: "any
    /// installed file of this kind that matches") for examples and templates, else a file name.
    pub fn not_installed(&self) -> String {
        self.not_installed_but(None)
    }

    /// The same, where `offer` names what the slot needs better than its architecture does: the title of a
    /// model Graft can download for it, or the releases its input takes.
    pub fn not_installed_but(&self, offer: Option<&str>) -> String {
        if !self.name.contains('*') {
            return format!("{} is not installed", self.name);
        }
        let kind = self.kind.as_str();
        let arch = self.arch.as_ref().map(|a| a.as_str());
        let named = match self.name.as_str() {
            "*" => String::new(),
            pattern => format!(" whose name matches {pattern}"),
        };
        let release = offer.or_else(|| release_of(kind, arch?));
        match (release, arch) {
            (Some(release), _) => {
                format!("needs {release}: no installed {kind} file fits{named}")
            }
            (None, Some(arch)) => format!("no installed {kind} file fits {arch}{named}"),
            (None, None) if self.name == "*" && needs_family(&self.kind) => {
                format!("choose a {kind} file: this slot does not say which model family it is for")
            }
            (None, None) => format!("no installed {kind} file matches {}", self.name),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelSource {
    HuggingFace {
        repo: String,
        file: String,
        #[serde(default)]
        revision: Option<String>,
    },
    Url {
        url: String,
    },
    /// A model a plugin declares (`PluginManifest.models`): `graft models download <plugin> <model>`.
    Plugin {
        plugin: String,
        model: String,
    },
}

impl ModelRef {
    /// The port type this reference fits: `ModelDir<kind>` for a folder, else `ModelFile<kind>`.
    pub fn port_type(&self) -> crate::Type {
        if self.folder {
            crate::Type::ModelDir(self.kind.clone())
        } else {
            crate::Type::ModelFile(self.kind.clone())
        }
    }
}

/// A user file (input image, LUT, wildcard bank, painted mask). Saved documents hold paths relative
/// to the document's folder with `/` separators (portable between Linux and Windows); an absolute
/// path exists only in memory until the document is saved, which copies the file next to it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileRef {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<Sha256>,
}

impl FileRef {
    /// `path` with `/` separators and without `.` components (a document written on Windows may
    /// carry `\`). Case is preserved.
    pub fn portable_path(path: &str) -> String {
        let parts: Vec<&str> = path
            .split(['/', '\\'])
            .enumerate()
            .filter(|(i, p)| !(*p == "." || (p.is_empty() && *i > 0)))
            .map(|(_, p)| p)
            .collect();
        parts.join("/")
    }

    /// Absolute on any platform: `/x`, `\\x`, `C:/x`, `C:\\x`, `\\\\server\\share`.
    pub fn is_absolute_anywhere(path: &str) -> bool {
        let b = path.as_bytes();
        path.starts_with(['/', '\\'])
            || (b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':')
    }

    /// A path a shared document may hold: relative, `/` separators, no `..` and no empty parts.
    pub fn is_portable(path: &str) -> bool {
        !path.is_empty()
            && !Self::is_absolute_anywhere(path)
            && !path.contains('\\')
            && path
                .split('/')
                .all(|p| !p.is_empty() && p != "." && p != "..")
    }

    /// The file on this machine: an absolute path as given, a relative one under `dir` (either
    /// separator).
    pub fn resolve_in(&self, dir: &std::path::Path) -> std::path::PathBuf {
        let p = std::path::Path::new(&self.path);
        if p.is_absolute() {
            return p.to_path_buf();
        }
        let mut out = dir.to_path_buf();
        out.extend(
            Self::portable_path(&self.path)
                .split('/')
                .filter(|s| !s.is_empty()),
        );
        out
    }
}
