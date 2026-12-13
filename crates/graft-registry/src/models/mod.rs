//! Model registry: configured roots, header-only detection, SHA-256 hashing with a cache keyed by
//! (path, size, mtime), persisted index, folder watching. Detection rules:
//! `docs/contracts/types.md` §6.

mod detect;
mod detect_adapter;
mod declared;
mod detect_control;
mod detect_folder;
mod detect_plugin;
mod detect_text;
mod fingerprint;
mod hash;
mod header;
mod hint;
mod index;
mod open_slots;
mod registry;
mod walk;
pub mod download;

pub use detect::{detect, detect_with, DETECT_VERSION};
pub use declared::{declared_digest, folder_digest, DeclaredEntry, DeclaredStatus};
pub use detect_plugin::{rules_fingerprint, PluginModelRule};
pub use hash::{hash_file, hash_folder, HashJob, HashProgress, HashReport};
pub use walk::{folder_files, FolderFile};
pub use header::{read_gguf_header, read_safetensors_header, GgufInfo, Header, TensorMeta};
pub use hint::{folder_hint, FolderHint};
pub use open_slots::{fill_open_slots, is_pattern};
pub use registry::{ModelRegistry, ModelWatcher};

use graft_types::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelRoot {
    pub path: PathBuf,
    #[serde(default)]
    pub layout: RootLayout,
    /// Model roots are never written to; this only documents intent.
    #[serde(default = "yes")]
    pub read_only: bool,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RootLayout {
    /// ComfyUI-style folders map to kind hints (checkpoints, vae, loras, …).
    #[default]
    Comfy,
    /// Kind from the header only.
    Flat,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelEntry {
    /// Host path. Shown in the UI; never written into manifests or graphs.
    pub path: PathBuf,
    /// `<root-relative path>` (forward slashes) used as the default friendly name.
    pub name: String,
    pub size: u64,
    pub mtime_ns: u128,
    /// For a folder: the content hash over its files (`folder_digest`).
    #[serde(default)]
    pub sha256: Option<Sha256>,
    pub format: FileFormat,
    pub detected: Detected,
    /// Set for a model folder (`format == Folder`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<FolderSummary>,
}

/// What a model folder holds (shown in the model browser).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FolderSummary {
    pub files: u32,
    /// Weights files (safetensors and GGUF shards, other weights formats).
    pub shards: u32,
    /// Sub-model folders (`text_encoder`, `unet`, …): sub-folders with their own `config.json`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<String>,
    /// `model_type` / `architectures[0]` of `config.json`, or the pipeline `_class_name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<String>,
}

impl ModelEntry {
    pub fn is_folder(&self) -> bool {
        self.format == FileFormat::Folder
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FileFormat {
    Safetensors,
    Gguf,
    /// `.pt/.pth/.ckpt/.bin`: never parsed; loading needs approval unless weights-only works.
    Pickle,
    Cube,
    /// `.onnx`: never parsed (an ONNX graph runs no arbitrary code; onnxruntime executes it).
    Onnx,
    Other,
    /// A model folder (Hugging Face / diffusers layout), indexed as a whole.
    Folder,
}

impl FileFormat {
    /// The format a file extension stands for; `None` for files that are not models.
    pub fn from_extension(ext: &str) -> Option<Self> {
        Some(match ext.to_ascii_lowercase().as_str() {
            "safetensors" => Self::Safetensors,
            "gguf" => Self::Gguf,
            "pt" | "pth" | "ckpt" | "bin" => Self::Pickle,
            "cube" => Self::Cube,
            "onnx" => Self::Onnx,
            _ => return None,
        })
    }
}

/// What the header says. Shown as badges in the model browser; drives typing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Detected {
    pub kind: ModelKind,
    #[serde(default)]
    pub arch: Option<ArchId>,
    /// Variant within a kind that does not change the port type: detectors `bbox` | `segm`, text
    /// encoders `clip_l` | `t5xxl`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtype: Option<String>,
    /// `eps` | `v` | `v_ztsnr` | `edm_v` (SDXL-family checkpoints).
    #[serde(default)]
    pub prediction: Option<String>,
    /// `bf16`, `fp16`, `fp8_e4m3fn`, `fp8_e5m2`, `Q8_0`, `Q4_K_S`, …
    #[serde(default)]
    pub dtype: Option<String>,
    /// Capability flags matched by `PortSpec.requires`: VAEs get `decoder` and `encoder`. A 4-channel
    /// (SD-family) VAE has `encoder` only when both `encoder.*` and `quant_conv.*` exist, because the
    /// quant conv mixes the encoder's moments; the 16-channel FLUX autoencoder has no quant conv by
    /// design, so `encoder.*` alone suffices. Truly decoder-only files then refuse VAEEncode at
    /// compile time.
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// LoRA: `kohya`, `locon`, `loha`, `lokr`, `xlabs`, `diffusers`.
    #[serde(default)]
    pub adapter: Option<String>,
    /// Set when the file is recognised but not supported (e.g. a non-SDXL DiT in a checkpoints
    /// folder). Such files are never offered as SDXL.
    #[serde(default)]
    pub unsupported: Option<String>,
    /// The rule that matched, for the "why" tooltip.
    pub rule: String,
}

impl Detected {
    pub(crate) fn new(kind: impl Into<String>, rule: impl Into<String>) -> Self {
        Self {
            kind: ModelKind::new(kind.into()),
            arch: None,
            subtype: None,
            prediction: None,
            dtype: None,
            capabilities: Vec::new(),
            adapter: None,
            unsupported: None,
            rule: rule.into(),
        }
    }
    pub(crate) fn arch(mut self, arch: &str) -> Self {
        self.arch = Some(ArchId::new(arch));
        self
    }
    pub(crate) fn unsupported(mut self, why: impl Into<String>) -> Self {
        self.unsupported = Some(why.into());
        self
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelQuery {
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub query: Option<String>,
    /// `Some(true)`: only model folders; `Some(false)`: only files.
    #[serde(default)]
    pub folder: Option<bool>,
}

#[derive(Clone, Debug, Default)]
pub struct ScanReport {
    pub files: usize,
    pub new: usize,
    pub changed: usize,
    pub removed: usize,
    pub pending_hash: usize,
    /// Files whose header could not be read (truncated or damaged); they are listed unsupported.
    pub unreadable: usize,
}
