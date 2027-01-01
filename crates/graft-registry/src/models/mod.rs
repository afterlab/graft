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
mod find;
mod fingerprint;
mod hash;
#[cfg(test)]
mod hash_tests;
mod header;
mod hint;
#[cfg(test)]
mod identity_tests;
pub mod import;
mod index;
mod language;
mod offers;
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
pub use find::{Looked, ModelMatch, format_of};
pub use hash::{HashState, hash_file, hash_folder};
pub(crate) use header::TensorMeta;
pub use header::{Header, is_cut};
pub use hint::ASSISTANT_FOLDERS;
pub use language::{LanguageModel, language_model};
pub use offers::{Fill, OpenSlot, Room};
pub use open_slots::{
    fill_open_slots, fill_open_values, for_each_ref, input_edits, open_slot_edits,
};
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

    /// [`Self::fits`] for a reference: whether what it saved, or anything else the file is offered as, is of the
    /// architecture.
    pub(crate) fn fits_ref(&self, model: &ModelRef, arch: &ArchId) -> Option<bool> {
        let offered = self.roles().filter(|e| e.detected.kind == model.kind);
        let all = offered.chain(self.for_ref(model));
        let known: Vec<bool> = all.filter_map(|e| e.fits(arch)).collect();
        (!known.is_empty()).then(|| known.contains(&true))
    }

    /// The most exact architecture known of the file: `wan21.i2v14b` where its rule names a variant.
    pub fn exact_arch(&self) -> Option<String> {
        let arch = self.detected.arch.as_ref();
        wan::variant_id(self).or_else(|| arch.map(ToString::to_string))
    }

    pub fn is_folder(&self) -> bool {
        self.format == FileFormat::Folder
    }

    /// The entry as each thing it is offered as: itself, then once per other kind or architecture its file has
    /// (`detected.also`). Slots and pickers see every role; the index keeps one entry.
    pub fn roles(&self) -> impl Iterator<Item = ModelEntry> + '_ {
        std::iter::once(self.clone())
            .chain(self.detected.offered().skip(1).map(|d| self.as_identity(d)))
    }

    fn as_identity(&self, d: &Detected) -> ModelEntry {
        let mut role = self.clone();
        role.detected = Detected {
            also: Vec::new(),
            dtype: d.dtype.clone().or_else(|| self.detected.dtype.clone()),
            ..d.clone()
        };
        role
    }

    /// The entry as the thing a reference means: of its kind, the architecture the workflow saved when the file
    /// has it, else the first. `None` when the file is nothing of that kind.
    pub(crate) fn for_ref(&self, model: &ModelRef) -> Option<ModelEntry> {
        let of_kind = || self.detected.identities().filter(|d| d.kind == model.kind);
        let saved = model.arch.as_ref();
        let d = saved
            .and_then(|arch| of_kind().find(|d| d.is(arch)))
            .or_else(|| of_kind().next())?;
        Some(match std::ptr::eq(d, &self.detected) {
            true => self.clone(),
            false => self.as_identity(d),
        })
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
    /// The plugin whose rule or declaration it was; none for Graft's built-in rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Option<String>")]
    pub plugin: Option<PluginName>,
    /// What else the same file is, by other rules: another kind (a Stable Audio 3 checkpoint holds its
    /// autoencoder) or another architecture. The file is offered as those too ([`ModelEntry::roles`]), and a
    /// workflow keeps the one it was saved with.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub also: Vec<Detected>,
}

impl Detected {
    /// The kind of a language model: the assistant's, and the folders of the music packs' ones.
    pub(crate) const LANGUAGE: &str = "llm";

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
            plugin: None,
            also: Vec::new(),
        }
    }
    /// This, and what another rule says the file is, each kind and architecture once. The first rule names the file,
    /// unless a plugin's was first and this one names a child architecture (RelayVSR's model has every tensor of
    /// the Wan 2.2 5B one it is made from).
    pub(crate) fn and(mut self, mut other: Self) -> Self {
        if self.identities().any(|d| d.same(&other)) {
            return self;
        }
        if self.plugin.is_some() && other.is_child_of(&self) {
            other.also = std::mem::take(&mut self.also);
            std::mem::swap(&mut self, &mut other);
            self.also.insert(0, other);
        } else {
            self.also.push(other);
        }
        self
    }

    /// Everything the file is: this, then `also`.
    pub fn identities(&self) -> impl Iterator<Item = &Detected> + Clone {
        std::iter::once(self).chain(&self.also)
    }

    /// What a new node may take the file as. Not its family beside a child architecture (`wan22` beside
    /// `wan22.relayvsr`), nor what a later rule of the same source says: Graft and each plugin order their rules so
    /// that the first one is right. Those stay for the workflows that saved them. A model of the assistant is only that.
    pub fn offered(&self) -> impl Iterator<Item = &Detected> {
        let assistants = self.plugin.is_none() && self.kind.as_str() == Self::LANGUAGE;
        let many = if assistants { 1 } else { usize::MAX };
        let all = self.identities().enumerate().take(many);
        all.filter_map(|(n, d)| {
            let family = self.identities().any(|o| o.is_child_of(d));
            let mut before = self.identities().take(n);
            let later =
                before.any(|o| o.plugin == d.plugin && (o.kind == d.kind || d.plugin.is_none()));
            (n == 0 || !(family || later)).then_some(d)
        })
    }

    /// Whether a reference's `arch` names this: its architecture, or a text encoder's sub-type.
    fn is(&self, arch: &ArchId) -> bool {
        match &self.arch {
            Some(a) => a == arch,
            None => self.subtype.as_deref() == Some(arch.as_str()),
        }
    }

    fn same(&self, o: &Self) -> bool {
        self.kind == o.kind
            && self.arch == o.arch
            && (self.arch.is_some() || self.subtype == o.subtype)
    }

    fn is_child_of(&self, o: &Self) -> bool {
        self.kind == o.kind
            && matches!((&self.arch, &o.arch), (Some(a), Some(b)) if a != b && a.is_within(b))
    }

    pub(crate) fn of_plugin(mut self, plugin: &PluginName) -> Self {
        self.plugin = Some(plugin.clone());
        self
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
