//! Model registry: configured roots, header-only detection, SHA-256 hashing with a cache keyed by
//! (path, size, mtime), persisted index, folder watching. Detection rules:
//! `docs/contracts/types.md` §6.

mod declared;
mod detect;
mod detect_adapter;
mod detect_control;
mod detect_folder;
mod detect_plugin;
mod detect_text;
pub mod download;
#[cfg(test)]
mod encoder_tests;
mod fingerprint;
mod hash;
mod header;
mod hint;
mod index;
mod open_slots;
mod registry;
pub mod sidecar;
mod slot_needs;
mod walk;
mod wan;

pub use declared::DeclaredEntry;
pub(crate) use declared::folder_digest;
pub use detect::detect;
pub use detect_plugin::PluginModelRule;
pub(crate) use detect_plugin::rules_fingerprint;
pub use hash::{hash_file, hash_folder};
pub use header::Header;
pub(crate) use header::TensorMeta;
pub use open_slots::{fill_open_slots, fill_open_values, open_slot_edits};
pub use registry::ModelRegistry;
pub(crate) use walk::FolderFile;
pub use walk::folder_files;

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

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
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
    /// Whether the file is of an architecture or a detected sub-type (`flux1`, `wan21.animate`, `qwen3_4b`); `None` when
    /// its architecture is not known.
    pub fn fits(&self, arch: &ArchId) -> Option<bool> {
        let known = self.detected.arch.is_some() || self.detected.subtype.is_some();
        known.then(|| open_slots::arch_fits(arch.as_str(), self))
    }

    /// The most exact architecture known of the file: `wan21.i2v14b` where its rule names a variant.
    pub fn exact_arch(&self) -> Option<String> {
        let arch = self.detected.arch.as_ref();
        wan::variant_id(self).or_else(|| arch.map(ToString::to_string))
    }

    pub fn is_folder(&self) -> bool {
        self.format == FileFormat::Folder
    }

    /// The entry as each kind it can be used as: itself, then once per other kind its file holds
    /// (`detected.also`) with that detection. Slots and kind queries see every role; the index keeps one entry.
    pub fn roles(&self) -> impl Iterator<Item = ModelEntry> + '_ {
        std::iter::once(self.clone()).chain(self.detected.also.iter().map(|d| {
            let mut role = self.clone();
            role.detected = Detected {
                also: Vec::new(),
                dtype: d.dtype.clone().or_else(|| self.detected.dtype.clone()),
                ..d.clone()
            };
            role
        }))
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
    pub(crate) fn from_extension(ext: &str) -> Option<Self> {
        Some(match ext.to_ascii_lowercase().as_str() {
            "safetensors" => Self::Safetensors,
            "gguf" => Self::Gguf,
            "pt" | "pth" | "ckpt" | "bin" | "th" => Self::Pickle,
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
    /// Other kinds the same file is, each found by a plugin's rule (a Stable Audio 3 checkpoint holds its
    /// autoencoder): the file is offered for those kinds too ([`ModelEntry::roles`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub also: Vec<Detected>,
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
            also: Vec::new(),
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
