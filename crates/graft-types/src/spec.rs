//! Node specs and the plugin manifest (contract C4). `graft-plugin.json` is this struct as JSON.

use crate::{
    ArchId, ModelKind, NodeVersion, OpaqueKind, PluginName, PortName, Type, TypeExpr, VarName,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MANIFEST_VERSION: u32 = 1;

/// The version of the Python SDK this build ships (`graft.__version__`, kept equal by a test). A plugin
/// whose `sdk` range excludes it is disabled.
pub const SDK_VERSION: &str = "0.1.0";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginManifest {
    pub manifest_version: u32,
    /// Prefix of node type ids: `graft.core`.
    pub name: PluginName,
    #[schemars(with = "String")]
    pub version: semver::Version,
    pub title: String,
    pub license: String,
    /// Required SDK version range.
    #[schemars(with = "String")]
    pub sdk: semver::VersionReq,
    /// Other plugins this one needs: plugin name → semver range (`{"graft.core": "^0.1"}`). The
    /// registry disables a plugin whose requirements are missing or out of range, with a diagnostic;
    /// `graft.detect` requires `graft.core` because its subgraph nodes call core nodes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub requires: BTreeMap<String, String>,
    /// `None` for Rust (built-in) plugins.
    #[serde(default)]
    pub environment: Option<EnvironmentSpec>,
    #[serde(default)]
    pub archs: Vec<ArchSpec>,
    #[serde(default)]
    pub opaque_types: Vec<OpaqueTypeSpec>,
    pub nodes: Vec<NodeSpec>,
    #[serde(default)]
    pub subgraph_nodes: Vec<SubgraphNodeSpec>,
    /// Display labels for category paths or single segments (`"image/io": "Image I/O"`, `"io": "I/O"`)
    /// where title-casing with the app's terms table would not give the right words. Categories stay
    /// lowercase ids; the SDK also copies the labels that apply to each node into its
    /// `NodeSpec.category_labels`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub category_labels: BTreeMap<String, String>,
    /// Header rules this plugin adds to the model registry, for the files of an architecture it loads. They
    /// stand beside what Graft and other plugins call the same file, so a plugin can add kinds and
    /// architectures but never relabel a file the built-in nodes load.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_rules: Vec<ModelRuleSpec>,
    /// Models this plugin needs or recommends, which Graft can download for the user (with consent:
    /// size, source and licence shown first), resumably and hash-checked, into its own model folder.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<crate::DeclaredModel>,
    /// How the model library shows them (added in 0.1.5). A plugin without cards still lists its models.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cards: Vec<crate::ModelCard>,
    /// Samplers this plugin adds to the list of the nodes that have one ([`Constraints::plugin_choices`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub samplers: Vec<SamplerSpec>,
    /// sha256 of the canonical JSON of `nodes` (sorted keys, no whitespace) with the nodes ordered by
    /// `id`, computed by the SDK at build time and checked by the registry; a mismatch means a stale
    /// manifest. The worker only warns about a difference: what it refuses is another interface
    /// (`interface_hash`). Declaration and import order do not matter.
    pub manifest_hash: String,
    /// sha256 over the plugin's source files at build time. Informational only: cache keys use the
    /// host's own source-tree hash (`impl_hash`, `docs/contracts/core-api.md` §6), never this field.
    #[serde(default)]
    pub code_hash: String,
    /// What a run needs host and worker to agree on ([`crate::interface_hash`]). Not in the file: the
    /// registry computes it from the nodes as written, so it works for every manifest. Empty when the
    /// manifest was not read from a file.
    #[serde(skip)]
    pub interface_hash: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SamplerSpec {
    /// `<plugin>/<name>`: the choice as workflows hold it, so two plugins and later samplers of Graft never clash.
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EnvironmentSpec {
    pub kind: WorkerKind,
    /// `"3.13"`.
    #[serde(default)]
    pub python: Option<String>,
    /// Plugins with the same group may share one environment (one worker per environment).
    pub group: String,
    /// Relative path of the lockfile.
    #[serde(default)]
    pub lock: Option<String>,
    #[serde(default)]
    pub torch: Option<TorchSpec>,
    /// Native exe / WSL distro hints (product scope).
    #[serde(default)]
    pub launch: Option<serde_json::Value>,
    /// Built only for a user who wants it: not by the first-run setup nor by `graft env sync` without a name, but when a
    /// workflow with the plugin's nodes is prepared or run, or by `graft env sync <plugin>`, and always after a question that
    /// names this package, its size and its licence (no rule or remembered answer skips it). Added in 0.1.4.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_demand: Option<OnDemand>,
}

/// Why an environment is built only on demand ([`EnvironmentSpec::on_demand`]): the package the question names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OnDemand {
    /// The package of the plugin's lock that the question names, with its version and size (`bpy`).
    pub package: String,
    /// Its licence (`GPL-3.0`).
    pub license: String,
    /// What it is, in a few words (`Blender as a Python module, which Sand3D programs run on`).
    pub why: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TorchSpec {
    /// `cu130`, `cu128`, `cpu`, `rocm…`; chosen from the driver at environment creation.
    pub indexes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ArchSpec {
    pub id: ArchId,
    #[serde(default)]
    pub parent: Option<ArchId>,
    pub title: String,
    #[serde(default)]
    pub latent: Option<LatentSpec>,
    /// The detected sub-type of the encoder its text slot reads (`qwen3_4b`): Load text encoder offers the family then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_encoder: Option<ArchId>,
    /// Its latents are decoded by a shared autoencoder: Load VAE offers the family then.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub vae: bool,
    /// What a Sampler fed by a model of this architecture is set to; an architecture without one has that of its
    /// nearest parent. PROVISIONAL in 0.1.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<ArchSampling>,
}

/// The Sampler settings that fit an architecture's models (`ArchSpec::sampling`): the family's own, and those of the
/// variants one file of the family can be (Z-Image Turbo and Base). When a model is wired to a new Sampler the app
/// writes them into it; a value typed by hand is never touched.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ArchSampling {
    pub steps: u32,
    pub cfg: f64,
    pub sampler: String,
    pub scheduler: String,
    /// Tried in order: the loader's `variant` setting names one, else the file name says which (`words`,
    /// `pattern`); none of them: the values above.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<SamplingVariant>,
}

/// One variant of `ArchSampling`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SamplingVariant {
    /// The choice of the loader's `variant` input that means it (`turbo`).
    pub name: String,
    /// Words that mark a file of this variant: an entry matches when each of its words (separated by spaces) is in
    /// the file name, read in lower case with `-` as `_` and without its extension (`["turbo", "720p i2v"]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<String>,
    /// A regular expression searched in the file name read the same way, for names that words cannot say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
    pub steps: u32,
    pub cfg: f64,
    pub sampler: String,
    pub scheduler: String,
}

/// A plugin's model detection rule (`docs/contracts/types.md` §6): every listed tensor must exist in
/// the file's header (safetensors or GGUF), under one of the optional key prefixes, with the given
/// shape when one is set. A matching file gets `kind`, `arch`, `subtype` and `capabilities`.
/// A `folder` rule matches model folders instead: its tensors are looked up across every shard of the
/// folder (names in a sub-model folder carry its path, `text_encoder/…`), and its `config` fields
/// and `files` must match too.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelRuleSpec {
    /// The kind the file gets, i.e. the `ModelFile<kind>` ports that accept it.
    pub kind: ModelKind,
    /// The architecture (one of the plugin's `archs` or a known one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<ArchId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtype: Option<String>,
    /// Capability flags matched by `PortSpec.requires`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capabilities: Vec<String>,
    /// Key prefixes tried for every tensor (`""` is always tried first): `["model.", "transformer."]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prefixes: Vec<String>,
    /// Tensors that must all be present; at least one (a folder rule may use `config` or `files`
    /// instead).
    #[serde(default)]
    pub tensors: Vec<TensorRuleSpec>,
    /// The rule matches model folders (`ModelDir<kind>`), not single files.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub folder: bool,
    /// Folder rules: fields of the folder's `config.json` (else `model_index.json`) that must have
    /// these values; a dotted path reaches nested objects, and an array field matches when it contains
    /// the value (`{"model_type": "bert", "architectures": "BertModel"}`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub config: BTreeMap<String, serde_json::Value>,
    /// Folder rules: files that must exist in the folder (relative paths; `*` matches within one path
    /// part: `tokenizer*.json`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// Shown as the rule that matched ("why" in the model browser).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TensorRuleSpec {
    /// A tensor name, or a name prefix ending in `*` (`"blocks.0.*"`: any tensor below it).
    pub name: String,
    /// The expected shape in framework order (GGUF dimensions are reversed to match); `null` entries
    /// match any size. Ignored for a prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<Vec<Option<u64>>>,
}

/// The latent an architecture samples (`docs/contracts/types.md` §4): an image latent is
/// `[B, C, h, w]` (`channels`, `downscale` pixels per cell); a video latent `[B, C, T, h, w]`
/// (`temporal` frames per latent frame, the exact count by `frames_rule`, e.g. `4n+1`); an audio
/// latent `[B, C, L]` (`audio_rate` latent frames per second, decoded at `sample_rate`); a joint
/// latent has one named part each (`parts`), so it never meets an image sampler.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LatentSpec {
    pub channels: u32,
    pub downscale: u32,
    /// What a picture's sides must be a multiple of, in pixels, when that is more than `downscale`
    /// (16 for FLUX.1, which packs its latent 2x2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_step: Option<u32>,
    /// The largest picture the family is made for, in pixels: a larger size preset is not offered for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pixels: Option<u64>,
    #[serde(default, skip_serializing_if = "LatentKind::is_image")]
    pub kind: LatentKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames_rule: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_rate: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parts: BTreeMap<String, LatentSpec>,
}

impl LatentSpec {
    /// An image latent: `channels` per cell, `downscale` pixels per cell side.
    pub fn image(channels: u32, downscale: u32) -> Self {
        Self {
            channels,
            downscale,
            size_step: None,
            max_pixels: None,
            kind: LatentKind::Image,
            temporal: None,
            frames_rule: None,
            audio_rate: None,
            sample_rate: None,
            parts: BTreeMap::new(),
        }
    }

    /// What a picture's sides must be a multiple of, in pixels.
    pub fn step(&self) -> u32 {
        self.size_step.unwrap_or(self.downscale).max(1)
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum LatentKind {
    #[default]
    Image,
    Video,
    Audio,
    /// Joint audio and video (`LatentSpec.parts`).
    Av,
}

impl LatentKind {
    pub fn is_image(&self) -> bool {
        *self == Self::Image
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OpaqueTypeSpec {
    pub kind: OpaqueKind,
    pub title: String,
    #[serde(default)]
    pub description: String,
    /// The value is a model handle (as of `Model<A>`), not an object of a registered class: a node that takes one on
    /// the GPU names the input in `resources.models`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub handle: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubgraphNodeSpec {
    pub id: String,
    pub version: NodeVersion,
    /// Relative path of a graph document whose `interface` becomes the node's ports.
    pub file: String,
    /// Ids this node had before ([`NodeSpec::aliases`]). Old names of its ports are on the document's interface.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub migrations: Vec<Migration>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NodeSpec {
    /// `Sampler`; the full id is `<plugin>@<major>.<minor>/<id>`.
    pub id: String,
    pub version: NodeVersion,
    pub title: String,
    pub category: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub inputs: Vec<PortSpec>,
    #[serde(default)]
    pub outputs: Vec<OutPortSpec>,
    #[serde(default)]
    pub type_params: Vec<TypeParam>,
    /// Groups of inputs of which at least one must be set (a constant or a link), for inputs that
    /// are individually optional (`RandomChoice`: `bank` or `bank_file`). An unmet group is
    /// `input.required` naming every port of the group.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub require_any: Vec<Vec<PortName>>,
    /// Flow nodes: ports derived from a body subgraph named in `props`.
    #[serde(default)]
    pub ports_from: Option<PortsFrom>,
    pub implementations: Vec<ImplSpec>,
    #[serde(default)]
    pub resources: ResourceSpec,
    #[serde(default)]
    pub cache: CachePolicy,
    /// Host only (nodes compiled into Graft): may be constant-folded. A Python node writes `false`.
    #[serde(default)]
    pub pure: bool,
    #[serde(default)]
    pub effect: Option<EffectSpec>,
    /// A default compile target (save, preview).
    #[serde(default)]
    pub output_node: bool,
    /// Output nodes: where its files go. Absent: to folders of the user, so a run that holds files does not run it.
    /// A place this Graft does not know reads as absent. Added in 0.1.6.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lenient_writes"
    )]
    pub writes: Option<Writes>,
    #[serde(default)]
    pub deprecated: Option<String>,
    #[serde(default)]
    pub migrations: Vec<Migration>,
    /// ComfyUI import mapping (product scope, declared now).
    #[serde(default)]
    pub comfy: Option<ComfyAlias>,
    /// Output nodes: a compare view over two outputs; absent = one viewer per output file. An
    /// unknown view kind reads as absent.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lenient_view"
    )]
    pub view: Option<NodeView>,
    /// Display labels for this node's category path or its segments (`"utils/memory": "Memory"`,
    /// `"io": "I/O"`); the app title-cases whatever has no label here.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub category_labels: BTreeMap<String, String>,
    /// Extra search words: synonyms and the names other tools use for this node ("KSampler" for Sampler).
    /// Node search and the palette match them like a title; `comfy.class_type` is searched too.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keywords: Vec<String>,
    /// Ids this node had before. A document, an edit or a search that uses one means this node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    /// How the node takes reference files, so that a name of an asset in its prompt ("@mira") brings them along.
    /// PROVISIONAL in 0.1.5. A declaration this Graft cannot read counts as none: the node then reads words only.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "lenient_references"
    )]
    pub references: Option<ReferenceSpec>,
    /// Text inputs handed on unchanged, and the output each comes out of (Prompt LoRAs: `text` to `text`): a name in
    /// such a text works at the encoder the text ends in. PROVISIONAL in 0.1.5.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub text_through: BTreeMap<PortName, PortName>,
    /// The text inputs in which "@name" means an asset. Absent: every String input with the prompt field. PROVISIONAL
    /// in 0.1.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub names_in: Option<Vec<PortName>>,
}

/// Where an output node writes ([`NodeSpec::writes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Writes {
    /// Only the session's temporary files, or nothing: a preview.
    Session,
}

/// How a node takes reference files ([`NodeSpec::references`]). Which fields count depends on the shape.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReferenceSpec {
    pub shape: ReferenceShape,
    /// Sockets for a picture each, in their order (a list input takes any number). For `link` and `after`: the one socket.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub picture: Vec<PortName>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub video: Vec<PortName>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sound: Vec<PortName>,
    /// `list`: the socket the chain ends in. `link`: the socket the chain comes in at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<PortName>,
    /// `list` and `after`: the small node, of the same plugin, or `<plugin>/<id>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// `link`: the socket for a whole asset (`Opaque<graft.asset>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset: Option<PortName>,
    /// `after`: the small node takes the picture encoded, here. `slots`: the picture socket takes it encoded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent: Option<PortName>,
    /// `after`: the small node encodes the picture itself, with this VAE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vae: Option<PortName>,
    /// `after`: the small node wants the latent the sampler starts from, here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<PortName>,
    /// `after`: a node that sizes the picture first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<ReferenceSize>,
    /// The most files of a kind; a kind with sockets and no number here takes as many as there are sockets.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub most: BTreeMap<crate::asset::FileKind, u32>,
    /// The most files of all kinds together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all: Option<u32>,
    /// A sound needs a picture or a video beside it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sound_needs_picture: bool,
    /// A video's own sound is a reference too and takes the number of a sound before the next one. For `link`: the
    /// switch that turns it off.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_sound: Option<PortName>,
    /// What the prompt calls a file of each kind: `<Picture {n}>`; `{nth}` is "first", "second". A kind without words
    /// is described instead.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub words: BTreeMap<crate::asset::FileKind, String>,
    /// What the prompt calls an asset with several files (`<Subject {n}>`), after a sentence that says which they are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
    /// The encoder of the negative prompt, of the same type and without references of its own, gets the same ones.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pairs: bool,
    /// `none`: the node to use for references instead, `<plugin>/<id>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instead: Option<String>,
    /// `after`: sockets of the encoder that get the same pictures (it looks at them itself).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub also: Vec<PortName>,
    /// `slots`: a list input for the pictures that have no socket of their own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub more: Option<PortName>,
    /// `slots`: the one picture socket takes all pictures as one batch.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub batch: bool,
    /// `spoken`: the socket for what is said in the clip of the voice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub said: Option<PortName>,
    /// `spoken`: a voice without that text cannot be used.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub said_needed: bool,
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceShape {
    /// It reads words only (`instead` may name the node that takes references).
    #[default]
    None,
    /// Free sockets on the node itself, or on the node its conditioning runs into.
    Slots,
    /// One socket that a chain of small nodes ends in, one node for each file.
    List,
    /// The small node of a `list`.
    Link,
    /// Nodes between the encoder and what reads its conditioning, one for each file.
    After,
    /// The text is spoken: a name is said as a word.
    Spoken,
}

/// The node that sizes a picture before it becomes a reference.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReferenceSize {
    /// Of the same plugin, or `<plugin>/<id>`.
    pub node: String,
    pub input: PortName,
    pub output: PortName,
    /// Its settings with one reference, and those that differ with several.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub set: BTreeMap<PortName, serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub set_several: BTreeMap<PortName, serde_json::Value>,
    /// Inputs of the node that take references that the sizing node gets as they are (`width`, `height`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub take: Vec<PortName>,
}

impl ReferenceSpec {
    /// The sockets for a kind of file.
    pub fn sockets(&self, kind: crate::asset::FileKind) -> &[PortName] {
        use crate::asset::FileKind;
        match kind {
            FileKind::Picture => &self.picture,
            FileKind::Video => &self.video,
            FileKind::Sound => &self.sound,
            FileKind::Text | FileKind::Other => &[],
        }
    }
}

fn lenient_references<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Option<ReferenceSpec>, D::Error> {
    let value = Option::<serde_json::Value>::deserialize(d)?;
    Ok(value.and_then(|v| serde_json::from_value(v).ok()))
}

impl NodeSpec {
    /// Whether "@name" in this text input means an asset ([`Self::names_in`]).
    pub fn takes_names(&self, port: &PortName) -> bool {
        match &self.names_in {
            Some(ports) => ports.contains(port),
            None => self.input_port(port).is_some_and(|p| {
                matches!(p.widget, Some(WidgetHint::Prompt {}))
                    && p.ty.concrete() == Some(&crate::Type::String)
            }),
        }
    }

    /// The first port typed with a variable that `type_params` does not list, and that variable. An unknown
    /// type name reads as a variable too (a bare `Latent`, a type of a newer Graft) and would accept anything.
    pub fn undeclared_var(&self) -> Option<(&PortName, &TypeExpr, &VarName)> {
        let ports = self.inputs.iter().map(|p| (&p.name, &p.ty));
        ports
            .chain(self.outputs.iter().map(|p| (&p.name, &p.ty)))
            .find_map(|(name, ty)| {
                let var = ty.var()?;
                let known = self.type_params.iter().any(|t| &t.name == var);
                (!known).then_some((name, ty, var))
            })
    }

    /// A type variable whose name is a word. Those belong to Graft: one letter with digits (`A`, `T2`) is a variable,
    /// and any longer name may become a type in a later 0.1.x.
    pub fn wordy_var(&self) -> Option<&VarName> {
        let word = |v: &&VarName| !v.as_str().bytes().skip(1).all(|b| b.is_ascii_digit());
        self.type_params.iter().map(|t| &t.name).find(word)
    }

    /// The first port of the Secret type, which only Graft's own nodes may take.
    pub fn secret_port(&self) -> Option<&PortName> {
        let inputs = self.inputs.iter().map(|p| (&p.name, &p.ty));
        inputs
            .chain(self.outputs.iter().map(|p| (&p.name, &p.ty)))
            .find(|(_, ty)| ty.concrete().is_some_and(crate::Type::is_secret))
            .map(|(name, _)| name)
    }

    /// The current name of the input (or part of a list input) that `name` used to be; `None` when the name
    /// is current or was never one of this node's.
    pub fn renamed_input(&self, name: &PortName) -> Option<PortName> {
        let base = name.base();
        if self.inputs.iter().any(|p| p.name.as_str() == base) {
            return None;
        }
        let now = self
            .inputs
            .iter()
            .find(|p| p.aliases.iter().any(|a| a.as_str() == base))?;
        Some(name.with_base(&now.name))
    }

    /// The current name of the output that `name` used to be, like [`Self::renamed_input`].
    pub fn renamed_output(&self, name: &PortName) -> Option<PortName> {
        if self.outputs.iter().any(|p| &p.name == name) {
            return None;
        }
        let now = self.outputs.iter().find(|p| p.aliases.contains(name))?;
        Some(now.name.clone())
    }

    /// The choice input that keeps `output` away with these settings, and the values that bring it; `None` when the
    /// node gives it ([`OutPortSpec::when`]). A value the input does not offer is that input's problem: it hides nothing.
    pub fn missing_setting<'s, 'v>(
        &'s self,
        output: &'s OutPortSpec,
        set: &dyn Fn(&PortName) -> Setting<'v>,
    ) -> Option<(&'s PortName, &'s [String])> {
        output.when.iter().find_map(|(input, values)| {
            let port = self.input_port(input)?;
            let value = match set(input) {
                Setting::Linked => return None,
                Setting::Value(v) if !v.is_null() => v,
                _ => port.default.as_ref()?,
            };
            let now = port.constraints.current_choice(value);
            let value = now.as_ref().unwrap_or(value).as_str()?;
            let offered = port.constraints.choices.iter().any(|c| c == value);
            (offered && !values.iter().any(|v| v == value)).then_some((input, values.as_slice()))
        })
    }

    /// This spec with the outputs a node with these settings has; `None` when that is all of them.
    pub fn with_settings<'v>(&self, set: &dyn Fn(&PortName) -> Setting<'v>) -> Option<Self> {
        let hidden = |o: &OutPortSpec| self.missing_setting(o, set).is_some();
        self.outputs.iter().any(hidden).then(|| Self {
            outputs: self
                .outputs
                .iter()
                .filter(|o| !hidden(o))
                .cloned()
                .collect(),
            ..self.clone()
        })
    }

    /// The outputs a new node has, with every input at its default.
    pub fn fresh_outputs(&self) -> impl Iterator<Item = &OutPortSpec> + Clone {
        self.outputs
            .iter()
            .filter(|o| self.missing_setting(o, &|_| Setting::Unset).is_none())
    }

    /// What `with_settings` leaves out, in words: "mode is split or both".
    pub fn setting_words((input, values): (&PortName, &[String])) -> String {
        format!("{input} is {}", values.join(" or "))
    }

    /// Why an output's `when` cannot be followed: it has to name choice inputs of the node and values they offer.
    pub fn when_problem(&self) -> Option<String> {
        self.outputs.iter().find_map(|o| {
            o.when.iter().find_map(|(input, values)| {
                let Some(port) = self.input_port(input) else {
                    return Some(format!(
                        "output {} depends on {input}, which is not an input",
                        o.name
                    ));
                };
                if port.constraints.choices.is_empty() {
                    return Some(format!(
                        "output {} depends on {input}, which has no choices",
                        o.name
                    ));
                }
                let unknown = values
                    .iter()
                    .find(|v| !port.constraints.choices.contains(v));
                unknown.map(|v| {
                    format!(
                        "output {} depends on {input} being {v:?}, which is not one of its choices",
                        o.name
                    )
                })
            })
        })
    }

    /// The display label of a category path prefix or segment, when the spec gives one: the whole path
    /// (`"loaders/flux"`) first, then the last segment (`"flux"`).
    pub fn category_label(&self, path: &str) -> Option<&str> {
        let last = path.rsplit('/').next().unwrap_or(path);
        self.category_labels
            .get(path)
            .or_else(|| self.category_labels.get(last))
            .map(String::as_str)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PortSpec {
    pub name: PortName,
    pub ty: TypeExpr,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub default: Option<serde_json::Value>,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub variadic: Option<Variadic>,
    /// Evaluated only when the implementation asks (Switch, If).
    #[serde(default)]
    pub lazy: bool,
    #[serde(default)]
    pub link_only: bool,
    #[serde(default)]
    pub const_only: bool,
    /// Collapsed under "Advanced" in nodes and the inspector.
    #[serde(default)]
    pub advanced: bool,
    #[serde(default)]
    pub constraints: Constraints,
    #[serde(default)]
    pub widget: Option<WidgetHint>,
    /// Values for the constant `"auto"`, keyed by arch id. The compiler follows this node's arch-typed
    /// outputs downstream to the nodes that bind that variable to a model's arch (e.g. a `Sampler` with
    /// `A = flux1.schnell`); when every reached binding agrees it takes the most specific key the arch is
    /// within, otherwise the family key. The chosen value is written into the resolved graph like a
    /// seed, so it is part of the cache key and the manifest. `TextEncodeFlux.max_length`:
    /// `{"flux1": 512, "flux1.schnell": 256}`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub arch_defaults: BTreeMap<String, serde_json::Value>,
    /// Capabilities the incoming value must have (e.g. `encoder` on `VAEEncode.vae`). Checked at
    /// compile time against capabilities propagated from model files (`OutPortSpec.caps_from`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<String>,
    /// Names this input had before: a saved value, link, recipe field or reroute under one moves here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<PortName>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OutPortSpec {
    pub name: PortName,
    pub ty: TypeExpr,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// This output carries the registry capabilities of the model file on that input
    /// (a decoder-only VAE file yields a `Vae` without `encoder`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caps_from: Option<PortName>,
    /// Names this output had before: links from one read this output.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<PortName>,
    /// The settings with which the node gives this output: a choice input and those of its values. Every input
    /// listed has to hold one of its values; a linked input counts as any. Empty: always.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub when: BTreeMap<PortName, Vec<String>>,
}

/// What one input of a node holds, as [`NodeSpec::missing_setting`] asks for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Setting<'a> {
    /// Nothing: the default counts.
    Unset,
    Value(&'a serde_json::Value),
    /// A link, or a value only the run knows.
    Linked,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Variadic {
    pub min: u32,
    #[serde(default)]
    pub max: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Constraints {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub choices: Vec<String>,
    /// What a choice was called before → the choice it is now.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub choice_aliases: BTreeMap<String, String>,
    /// The choices are model families: the registry adds those of the installed plugins to them, with an image or a video
    /// latent (`latent`), a text encoder (`text_encoder`) or a shared autoencoder (`vae`); see [`ArchSpec`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch_choices: Option<String>,
    /// The registry adds what installed plugins bring to the choices: their samplers (`samplers`), named
    /// `<plugin>/<name>`. The node then runs code of that plugin, which its cache key counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin_choices: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regex: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub multiline: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extensions: Vec<String>,
}

impl Constraints {
    /// The plugin that brings this choice, when it is no choice of Graft's own ([`Self::plugin_choices`]).
    pub fn plugin_of<'c>(&self, choice: &'c str) -> Option<&'c str> {
        self.plugin_choices.as_ref()?;
        choice.split_once('/').map(|(plugin, _)| plugin)
    }

    /// `value` with every old choice in it (the text, or texts of a list) under its current name; `None` when
    /// nothing changes.
    pub fn current_choice(&self, value: &serde_json::Value) -> Option<serde_json::Value> {
        use serde_json::Value;
        match value {
            Value::String(s) if !self.choices.contains(s) => {
                self.choice_aliases.get(s).cloned().map(Value::String)
            }
            Value::Array(items) if !self.choice_aliases.is_empty() => {
                let now: Vec<Value> = items
                    .iter()
                    .map(|v| self.current_choice(v).unwrap_or_else(|| v.clone()))
                    .collect();
                (now != *items).then_some(Value::Array(now))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TypeParam {
    pub name: VarName,
    pub kind: TypeParamKind,
    #[serde(default)]
    pub bind: Option<BindRule>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TypeParamKind {
    Arch {
        #[serde(default)]
        bound: Option<ArchId>,
    },
    /// A whole-type variable (`T`). `one_of` bounds what it may bind to (empty = any type), e.g.
    /// `Compare` declares `one_of: [Int, Float, String]`; binding outside it is `Mismatch::Bound`.
    Type {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        one_of: Vec<Type>,
    },
}

/// How an output-only variable gets bound.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BindRule {
    /// From a constant string input (`EmptyLatent.arch`).
    FromInput(PortName),
    /// From the registry's detected architecture of a `ModelFile` input.
    FromModelFile(PortName),
    /// From a constant string input (`input`) unless it is `auto` or empty, then from the detected architecture of
    /// the `ModelFile` input `file` (`LoadVAE.family`: an SD 1.x autoencoder looks like an SDXL one).
    FromInputOrModelFile { input: PortName, file: PortName },
}

impl BindRule {
    /// The value of a `FromInputOrModelFile` input that defers to the model file.
    pub const AUTO: &str = "auto";
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PortsFrom {
    /// Ports come from the interface of the subgraph(s) named by these props (`body`, `then`, `else`).
    Subgraph { props: Vec<String> },
}

/// The closed set of app-provided widgets. Plugins choose; they never ship UI code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WidgetHint {
    Slider {
        #[serde(default)]
        log: bool,
    },
    Number {},
    Text {},
    Prompt {},
    Select {},
    Toggle {},
    Seed {},
    /// On a `String` port: `#RRGGBB` or `#RRGGBBAA`.
    Color {
        #[serde(default)]
        alpha: bool,
    },
    Image {},
    /// On a `File<image/png>` port: the painted mask is saved as a PNG next to the document.
    MaskPainter {
        #[serde(default)]
        image_port: Option<PortName>,
    },
    /// On a `String` port: JSON `{"master": [[x,y],…], "r": …}` control points in 0..1.
    Curve {
        #[serde(default)]
        channels: CurveChannels,
    },
    /// On a `String` port: OpenPose keypoint JSON (`canvas_width`, `canvas_height`, `people` with body-18,
    /// hand and face points in pixels), edited in the pose editor over the image the node's `image_port`
    /// input holds.
    Pose {
        #[serde(default)]
        image_port: Option<PortName>,
    },
    /// On a `String` port: boxes `x0,y0,x1,y1; …` as fractions 0..1 of the image the node's
    /// `image_port` input holds (a blank square without one), drawn over it; `single` keeps one box.
    Bbox {
        #[serde(default)]
        image_port: Option<PortName>,
        #[serde(default)]
        single: bool,
    },
    /// On a `String` port: points `x,y; …` as fractions 0..1, clicked on the image `image_port` holds.
    Points {
        #[serde(default)]
        image_port: Option<PortName>,
    },
    /// On an `Int` port `x` of a node that also has `Int` inputs `y`, `width` and `height`: the crop
    /// rectangle in pixels, drawn over the image `image_port` holds; the four inputs change as one edit.
    Crop {
        #[serde(default)]
        image_port: Option<PortName>,
    },
    File {
        #[serde(default)]
        extensions: Vec<String>,
    },
    Model {
        kind: ModelKind,
        #[serde(default)]
        arch: Option<ArchId>,
        /// The architecture the picker filters by follows another input of the node (a text encoder's
        /// `family`): that input's value is looked up in `archs`; a value not listed leaves `arch`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        arch_from: Option<ArchFrom>,
        /// Instead of one `arch`: the input takes files of any of these (FLUX.2 klein's encoder is
        /// `qwen3_4b` or `qwen3_8b`).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        archs: Vec<ArchId>,
    },
    /// On `File<video/*>`: pick / drop, poster, inline player; a frame-range overlay from sibling
    /// `start_frame` / `frame_count` / `every_nth` inputs when present.
    Video {},
    /// On `File<audio/*>`: pick / drop, waveform, play / pause / scrub, duration.
    Audio {},
    /// On `File<text/*>`: pick / drop, scrollable monospace preview of the first 200 lines.
    TextFile {
        #[serde(default)]
        extensions: Vec<String>,
    },
    /// On a `String` port holding ABC notation: the lead sheet drawn as the text is typed, a click
    /// on a note selects its text, the structure check's problems, and a sine audition.
    AbcScore {},
    /// On a `Float` port holding seconds (the range's start or end): a region dragged on the
    /// waveform of `audio_port` (an audio file input) writes `start` and `end` in one edit.
    TimeRange {
        audio_port: PortName,
        start: PortName,
        end: PortName,
    },
    /// On a `String` port of song lyrics: section tags (`[Verse]`, `[Chorus]`) highlighted, warnings
    /// for unknown tags and tags not on their own line, an outline, an insert-section menu, and the
    /// character and line counts (and an estimated token count) against the model's limits.
    Lyrics {
        #[serde(default)]
        max_chars: Option<u32>,
        #[serde(default)]
        max_tokens: Option<u32>,
    },
    /// On a `String` port: a music caption form (genre, subgenre, BPM, key, scale, time signature,
    /// vocals, timbre, instruments, arrangement, mood, language, duration) whose value is the
    /// composed caption, one `Label: value` line per filled field (control-media.md §6).
    StructuredCaption {},
    /// On a `String` port of an output node: the folder it saves into, a path field with a button that opens
    /// the folder dialog. Empty: the run's outputs folder; a relative folder is inside that. The engine makes
    /// the folder and hands it to the node as `output_dir`.
    Folder {},
    /// Host only (the Variable node). On a `String` port of a Variable node: the name of a variable saved in Preferences > Variables, typed or
    /// picked from a list that says whether each is a secret; a name that is not saved yet can be typed and added.
    Variable {},
    /// Host only (the HTTP request node). On a `String` port holding JSON rows `[{"name": "title", "value": "Sunset", "kind": "text"}]` (HTTP request's
    /// fields): edited as rows (name, value typed or wired, kind text / yes-no / list) in a dialog, the stored
    /// text staying that JSON.
    Fields {},
    /// A list of rows the user adds, removes and reorders; each row has one cell per column. On a
    /// `String` port the value is a JSON array of row objects keyed by column name (`[{"lora": {…},
    /// "on": true, "model_strength": 1.0}]`, a model cell holding the model reference); on a
    /// `List<ModelFile<kind>>` port with a single model column it is the list of references.
    RepeatRows {
        columns: Vec<RowColumn>,
        /// A `List<ModelFile<kind>>` input that editors keep equal to the model column's
        /// references, in row order, for the rows that have one (the engine resolves and hashes
        /// model files only on model-typed ports). Editors do not show it as its own row.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        files: Option<PortName>,
        /// A prompt input whose `<lora:name:weight>` tags editors resolve to installed files and add
        /// as rows (the rows' model column then lists every file a tag names).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tags_from: Option<PortName>,
    },
}

/// One column of a `RepeatRows` widget.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RowColumn {
    /// The key of the cell in each row object.
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub cell: RowCell,
}

/// The control of one `RepeatRows` cell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RowCell {
    /// A model picker cell for files of this kind (the value is a model reference or null).
    Model { kind: ModelKind },
    /// An on/off toggle.
    Toggle {
        #[serde(default = "row_cell_on")]
        default: bool,
    },
    /// A number scrubbed by dragging, within `min..=max` in `step`s.
    Number {
        min: f64,
        max: f64,
        step: f64,
        default: f64,
    },
}

fn row_cell_on() -> bool {
    true
}

/// A model picker's architecture taken from another input's value (`WidgetHint::Model::arch_from`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ArchFrom {
    /// The node input whose constant value chooses the architecture (`family`).
    pub input: PortName,
    /// That input's values and the architecture (or detected sub-type, `qwen3vl_8b`) each one asks for.
    pub archs: BTreeMap<String, ArchId>,
}

impl WidgetHint {
    /// The architectures (or detected sub-types) a model picker lists, empty for every file of its kind.
    /// `value` gives the text another input of the node holds.
    pub fn model_archs(&self, value: impl Fn(&PortName) -> Option<String>) -> Vec<ArchId> {
        let Self::Model {
            arch,
            arch_from,
            archs,
            ..
        } = self
        else {
            return Vec::new();
        };
        let followed = arch_from
            .as_ref()
            .and_then(|from| from.archs.get(&value(&from.input)?).cloned());
        match followed {
            Some(a) => vec![a],
            None if archs.is_empty() => arch.iter().cloned().collect(),
            None => archs.clone(),
        }
    }

    /// The widget a port without one gets, by its type: `select` when it has choices, `number` for
    /// Int/Float, `text` for String, `toggle`, `seed`, the model picker, and for files `image`,
    /// `video`, `audio` or `text_file` by the mime's top-level type (else `file`). `None` for types
    /// that only arrive through links.
    pub fn default_for(ty: &Type, has_choices: bool) -> Option<Self> {
        Some(match ty {
            _ if has_choices => Self::Select {},
            Type::Int | Type::Float => Self::Number {},
            Type::String => Self::Text {},
            Type::Bool => Self::Toggle {},
            Type::Seed => Self::Seed {},
            Type::ModelFile(kind) | Type::ModelDir(kind) => Self::Model {
                kind: kind.clone(),
                arch: None,
                arch_from: None,
                archs: Vec::new(),
            },
            Type::File(mime) => match mime.as_str().split('/').next().unwrap_or_default() {
                "image" => Self::Image {},
                "video" => Self::Video {},
                "audio" => Self::Audio {},
                "text" => Self::TextFile {
                    extensions: Vec::new(),
                },
                _ => Self::File {
                    extensions: Vec::new(),
                },
            },
            _ => return None,
        })
    }
}

/// How the app draws an output node's body instead of one viewer per output file (closed set).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NodeView {
    /// Two outputs shown against each other (wipe, side by side, difference, onion); `mode_input` is
    /// the input whose value is the initial mode (switching modes in the viewer is a `set_input` on it).
    Compare {
        a: PortName,
        b: PortName,
        media: CompareMedia,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mode_input: Option<PortName>,
    },
    /// The sound of output `source` with a region taken from (and written back to) the `Float`
    /// seconds inputs `start` and `end`: dragging on the waveform sets both in one edit.
    AudioRange {
        source: PortName,
        start: PortName,
        end: PortName,
    },
    /// The sounds of the output ports `sources` (one lane each, in this order, a port without a file
    /// is left out) on one clock, each with solo, mute and gain; "Apply" writes the mix as nodes.
    Stems { sources: Vec<PortName> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompareMedia {
    Image,
    Video,
    /// Two sounds on one clock: stacked waveforms and an A/B toggle at the same position.
    Audio,
}

/// A view this build does not know falls back to the default display instead of refusing the manifest.
fn lenient_writes<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Writes>, D::Error> {
    let raw: Option<serde_json::Value> = Deserialize::deserialize(d)?;
    Ok(raw.and_then(|v| serde_json::from_value(v).ok()))
}

#[cfg(test)]
mod writes_tests {
    use super::*;

    /// A manifest of 0.1.5 has no `writes`, and a word a later Graft adds is as good as none: the node is held.
    #[test]
    fn a_node_says_that_it_only_writes_for_the_session() {
        let read = |more: &str| {
            let text = format!(
                r#"{{"id": "A", "version": "1.0", "title": "A", "category": "t", "inputs": [], "outputs": [], "implementations": []{more}}}"#
            );
            serde_json::from_str::<NodeSpec>(&text).unwrap()
        };
        assert_eq!(
            read(r#", "writes": "session""#).writes,
            Some(Writes::Session)
        );
        assert_eq!(read(r#", "writes": "elsewhere""#).writes, None);
        let old = read("");
        assert_eq!(old.writes, None);
        assert!(!serde_json::to_string(&old).unwrap().contains("writes"));
    }
}

fn lenient_view<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<NodeView>, D::Error> {
    let raw: Option<serde_json::Value> = Deserialize::deserialize(d)?;
    Ok(raw.and_then(|v| serde_json::from_value(v).ok()))
}

#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CurveChannels {
    #[default]
    Master,
    Rgb,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImplSpec {
    pub worker: WorkerKind,
    /// `graft_core.sampling.nodes:sampler` | Rust fn id | native op name.
    pub entry: String,
    /// Host only: for Graft's own nodes, the SDK has no way to set it. The highest one that can run is used.
    #[serde(default)]
    pub priority: i32,
    /// Host only, as `priority`. Empty = all platforms.
    #[serde(default)]
    pub platforms: Vec<Platform>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkerKind {
    Rust,
    Python,
    Native,
    Wsl2,
    ComfyCompat,
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Platform {
    Windows,
    Linux,
    Macos,
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResourceSpec {
    #[serde(default)]
    pub device: Device,
    /// Inputs carrying Model/Clip/Vae/ModelFile values (drive scheduling and swap minimisation).
    #[serde(default)]
    pub models: Vec<PortName>,
    /// Activations beyond model weights.
    #[serde(default)]
    pub vram_hint_mb: Option<u32>,
    /// GPU chain member: co-locate with its producers.
    #[serde(default)]
    pub chain: bool,
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    Gpu,
    Cpu,
    #[default]
    Any,
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CachePolicy {
    #[default]
    Memory,
    Disk,
    /// Never cached, and everything downstream is recomputed.
    None,
    /// Runs every time it is reached and is never cached, but its outputs are its inputs passed on, so
    /// the nodes downstream keep their cache keys (Free VRAM, Unload model).
    Passthrough,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EffectSpec {
    pub kind: String,
    pub requires_approval: bool,
}

/// Declarative migration from an older major. Runs in Rust on load (no Python).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Migration {
    pub from: u16,
    pub ops: Vec<MigrationOp>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MigrationOp {
    RenameInput {
        from: PortName,
        to: PortName,
    },
    RenameOutput {
        from: PortName,
        to: PortName,
    },
    RemoveInput {
        name: PortName,
    },
    AddInput {
        name: PortName,
        value: serde_json::Value,
    },
    MapValue {
        input: PortName,
        map: BTreeMap<String, serde_json::Value>,
    },
    Retype {
        to: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ComfyAlias {
    pub class_type: String,
    #[serde(default)]
    pub inputs: BTreeMap<String, PortName>,
    #[serde(default)]
    pub outputs: Vec<PortName>,
    /// `widgets_values` order; `~name` marks a ComfyUI-only value that is skipped.
    #[serde(default)]
    pub widgets: Vec<String>,
}
