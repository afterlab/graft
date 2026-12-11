//! Model registry: configured roots, header-only detection, SHA-256 hashing with a cache keyed by
//! (path, size, mtime), persisted index, folder watching. Detection rules:
//! `docs/contracts/types.md` §Model detection.

use leaxer_types::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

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
    /// `<root-relative path>` used as the default friendly name.
    pub name: String,
    pub size: u64,
    pub mtime_ns: u128,
    #[serde(default)]
    pub sha256: Option<Sha256>,
    pub format: FileFormat,
    pub detected: Detected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FileFormat {
    Safetensors,
    Gguf,
    /// `.pt/.pth/.ckpt/.bin`: never parsed; loading needs approval unless weights-only works.
    Pickle,
    Cube,
    Other,
}

/// What the header says. Shown as badges in the model browser; drives typing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Detected {
    pub kind: ModelKind,
    #[serde(default)]
    pub arch: Option<ArchId>,
    /// Variant within a kind that does not change the port type: detectors `bbox` | `segm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtype: Option<String>,
    /// `eps` | `v` | `v_ztsnr` | `edm_v` (SDXL-family checkpoints).
    #[serde(default)]
    pub prediction: Option<String>,
    /// `bf16`, `fp16`, `fp8_e4m3fn`, `fp8_e5m2`, `Q8_0`, `Q4_K_S`, …
    #[serde(default)]
    pub dtype: Option<String>,
    /// Capability flags matched by `PortSpec.requires`: VAEs get `decoder` and, when `encoder.*`
    /// keys are present, `encoder` (truly decoder-only files then refuse VAEEncode at compile time).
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

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelQuery {
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub query: Option<String>,
}

pub struct ModelRegistry {
    roots: Vec<ModelRoot>,
    index_path: PathBuf,
}

impl ModelRegistry {
    pub fn open(roots: Vec<ModelRoot>, index_path: PathBuf) -> Result<Self, std::io::Error> {
        Ok(Self { roots, index_path })
    }
    pub fn roots(&self) -> &[ModelRoot] {
        &self.roots
    }
    /// Rescan headers (cheap) and queue hashing for new/changed files (background).
    pub fn scan(&self) -> Result<ScanReport, std::io::Error> {
        let _ = &self.index_path;
        todo!("core lane")
    }
    pub fn list(&self, q: &ModelQuery) -> Vec<ModelEntry> {
        let _ = q;
        todo!("core lane")
    }
    /// By sha256, then by name within the kind (a name match with a different hash is a warning).
    pub fn resolve(&self, model: &ModelRef) -> Option<ModelEntry> {
        let _ = model;
        todo!("core lane")
    }
    /// Hash now (used when a run needs a not-yet-hashed file).
    pub fn hash_now(&self, path: &Path) -> Result<Sha256, std::io::Error> {
        let _ = path;
        todo!("core lane")
    }
}

#[derive(Clone, Debug, Default)]
pub struct ScanReport {
    pub files: usize,
    pub new: usize,
    pub changed: usize,
    pub removed: usize,
    pub pending_hash: usize,
}

/// Read only the JSON header of a safetensors file (8-byte LE length + JSON).
pub fn read_safetensors_header(path: &Path) -> Result<serde_json::Map<String, serde_json::Value>, std::io::Error> {
    let _ = path;
    todo!("core lane")
}

/// Detect kind/arch/prediction/dtype from a parsed header without loading weights.
pub fn detect(header_keys: &[(&str, &str, &[u64])], folder_hint: Option<&str>) -> Detected {
    let _ = (header_keys, folder_hint);
    todo!("core lane")
}
