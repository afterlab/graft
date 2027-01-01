//! Graph document (`.graft`). Unknown fields are preserved through `extra`.

use graft_types::*;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, str::FromStr};

pub(crate) const FORMAT_TAG: &str = "graft.graph";
pub const FORMAT_VERSION: u32 = 1;

pub type NodeMap = imbl::OrdMap<NodeId, Node>;

/// Visits every node of a map mutably (`imbl::OrdMap` has no `iter_mut`).
pub fn for_each_node_mut(nodes: &mut NodeMap, mut f: impl FnMut(&NodeId, &mut Node)) {
    let ids: Vec<NodeId> = nodes.keys().cloned().collect();
    for id in ids {
        if let Some(n) = nodes.get_mut(&id) {
            f(&id, n);
        }
    }
}

/// Fields this build does not know, kept as they are, so a document saved by a newer Graft loses nothing here.
pub type Extra = BTreeMap<String, serde_json::Value>;

/// Defaulted fields are left out on save, so a load → save round trip adds nothing.
fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GraphDoc {
    /// Always `"graft.graph"`.
    pub format: String,
    pub version: u32,
    /// UUIDv7; stable across saves, new on "save as copy".
    pub id: String,
    #[serde(default, skip_serializing_if = "is_default")]
    pub meta: GraphMeta,
    #[serde(default, skip_serializing_if = "is_default")]
    pub requires: Requires,
    #[schemars(with = "BTreeMap<NodeId, Node>")]
    pub nodes: NodeMap,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub subgraphs: BTreeMap<SubgraphId, Subgraph>,
    #[serde(default, skip_serializing_if = "is_default")]
    pub interface: Interface,
    /// Wildcard banks the graph references, so a recipe stays one file: `__name__` resolves here
    /// first, then in the configured wildcard folders. Part of cache keys through the expanded text.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub banks: BTreeMap<String, Bank>,
    /// The assets "@name" means in this workflow's texts and Asset nodes, by identity, version and content. Any other
    /// "@word" is text.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub assets: BTreeMap<String, AssetBinding>,
    /// Ignored by validation, compile and cache keys.
    #[serde(default, skip_serializing_if = "is_default")]
    pub layout: Layout,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GraphMeta {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Present when the graph is published as a recipe (MCP recipe tool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<RecipeMeta>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A wildcard bank carried by the document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum Bank {
    /// Entries inline, one string per entry (multi-line entries keep their newlines).
    Embedded {
        entries: Vec<String>,
        #[serde(flatten)]
        extra: Extra,
    },
    /// A bank file referenced like a model: by content hash and name, with optional download
    /// sources; resolved in the wildcard folders (a hash mismatch is a warning, as for `ModelRef`).
    Ref {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sha256: Option<Sha256>,
        name: String,
        /// [`ModelSource`]s as written, so one of a kind this build does not know stays.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        #[schemars(with = "Vec<ModelSource>")]
        sources: Vec<serde_json::Value>,
        #[serde(flatten)]
        extra: Extra,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RecipeMeta {
    /// `[a-z0-9_]+`; the MCP tool is `recipe_<slug>`.
    pub slug: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub publish: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Requires {
    /// Plugin name → what the document needs of it: a semver requirement (documents written by hand or
    /// by older builds) or the plugin as it was installed when the document was saved.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub plugins: BTreeMap<String, PluginRequirement>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Requires {
    /// Whether `plugin` came with the Graft that saved the document: nobody can install it. `graft.` is Graft's own
    /// unless the document records a source.
    pub fn part_of_graft(&self, plugin: &str) -> bool {
        match self.plugins.get(plugin).and_then(PluginRequirement::pin) {
            Some(pin) => pin.source == "builtin",
            None => plugin.starts_with("graft."),
        }
    }

    /// The Graft that has a part this one lacks, as the document records it.
    pub fn other_graft(&self, plugin: &str) -> Option<&str> {
        let pin = self.plugins.get(plugin)?.pin()?;
        let other = pin.source == "builtin" && pin.version != env!("CARGO_PKG_VERSION");
        other.then_some(pin.version.as_str())
    }

    /// What is wrong with a node whose type this Graft does not know, and what to do.
    pub fn unknown_node(&self, ty: &NodeTypeRef) -> (String, String) {
        let plugin = match ty {
            NodeTypeRef::Plugin { plugin, .. } if self.part_of_graft(plugin.as_str()) => plugin,
            _ => {
                return (
                    format!("node type {ty} is not installed"),
                    "install the plugin that provides it, or replace the node".to_owned(),
                );
            }
        };
        match self.other_graft(plugin.as_str()) {
            Some(version) => (
                format!("node type {ty} is not in this Graft, but in Graft {version}"),
                format!("open the workflow with Graft {version}, or replace the node"),
            ),
            None => (
                format!("node type {ty} is not in this Graft"),
                "replace the node, or open the workflow with the Graft that made it".to_owned(),
            ),
        }
    }
}

/// One entry of `requires.plugins` (graph-format.md §2 "Plugin requirements").
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum PluginRequirement {
    /// A semver requirement such as `^0.1`; any installed version satisfies the check on open.
    Range(String),
    /// Where the plugin came from and exactly which version, recorded on save.
    Pinned(PluginPin),
}

/// A plugin as it was installed when the document was saved.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginPin {
    /// `builtin` (shipped with Graft), `local` (a plugin folder or link with no git source), or the git
    /// path: `github.com/owner/repo`, any `host/path`, an optional `//subdir`, or a `file://` URL.
    pub source: String,
    /// The plugin's version (`builtin`, `local`) or the git tag it was installed at (else the
    /// requested branch or `latest`).
    pub version: String,
    /// The exact git commit (git sources).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// The fetch URL when it is not the one the git path implies (`https://<host>/<path>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Content hash of the repository tree at `commit` (`sha256:<hex>`); vendored sources must match it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
    #[serde(flatten)]
    pub extra: Extra,
}

impl PluginRequirement {
    /// The pin, when the entry is one.
    pub fn pin(&self) -> Option<&PluginPin> {
        match self {
            Self::Pinned(p) => Some(p),
            Self::Range(_) => None,
        }
    }
}

impl From<&str> for PluginRequirement {
    fn from(range: &str) -> Self {
        Self::Range(range.to_owned())
    }
}

/// Read and written in `unknown.rs`, which keeps what this build does not know of an input in `extra` under `inputs`.
#[derive(Clone, Debug, PartialEq, schemars::JsonSchema)]
pub struct Node {
    #[serde(rename = "type")]
    pub ty: NodeTypeRef,
    #[serde(default)]
    pub inputs: BTreeMap<PortName, Input>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "NodeMode::is_active")]
    pub mode: NodeMode,
    /// Spec-defined non-port settings (flow bodies: `body`, `then`, `else`, `over`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub props: BTreeMap<String, serde_json::Value>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// `{ "from": "n_ckpt:model" }` or `{ "value": <json> }`. Every input may be either.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum Input {
    Link { from: OutPortRef },
    Const { value: serde_json::Value },
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NodeMode {
    #[default]
    Active,
    /// Each output is fed from the first input of an assignable type.
    Bypass,
    /// The node and everything only it feeds are pruned.
    Muted,
}

impl NodeMode {
    pub fn is_active(&self) -> bool {
        *self == Self::Active
    }
}

/// `"root"` or a subgraph id.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Scope {
    Root,
    Subgraph(SubgraphId),
}

impl Scope {
    pub fn is_root(&self) -> bool {
        *self == Self::Root
    }
    /// The key of this scope in `layout`: `"root"` or the subgraph id.
    pub(crate) fn layout_key(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Root => f.write_str("root"),
            Self::Subgraph(id) => id.fmt(f),
        }
    }
}

impl FromStr for Scope {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Ok(if s == "root" {
            Self::Root
        } else {
            Self::Subgraph(SubgraphId::new(s))
        })
    }
}
graft_types::string_serde!(Scope, "Scope");

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Subgraph {
    pub title: String,
    pub inputs: Vec<InterfacePort>,
    pub outputs: Vec<SubgraphOutput>,
    #[schemars(with = "BTreeMap<NodeId, Node>")]
    pub nodes: NodeMap,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Read and written in `unknown.rs`: a widget this build does not have is `None` here (the port gets the default control of
/// its type) and stays in `extra` under `widget`, like what is unknown in a widget or the constraints.
#[derive(Clone, Debug, PartialEq, schemars::JsonSchema)]
pub struct InterfacePort {
    pub name: PortName,
    #[serde(rename = "type")]
    pub ty: TypeExpr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub widget: Option<WidgetHint>,
    #[serde(default, skip_serializing_if = "is_default")]
    pub constraints: Constraints,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Names this port of a plugin's subgraph node had before ([`PortSpec::aliases`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<PortName>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubgraphOutput {
    pub name: PortName,
    #[serde(rename = "type")]
    pub ty: TypeExpr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// What feeds it inside the subgraph; absent while nothing is wired to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<OutPortRef>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Root interface: recipes, MCP recipe tools and `graft run --input`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Interface {
    #[serde(default)]
    pub inputs: Vec<InterfaceInput>,
    #[serde(default)]
    pub outputs: Vec<InterfaceOutput>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Overrides the constants of every bound node input; the graph stays runnable on its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InterfaceInput {
    #[serde(flatten)]
    pub port: InterfacePort,
    pub bind: Vec<InPortRef>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InterfaceOutput {
    pub name: PortName,
    pub from: OutPortRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Names this output of a plugin's subgraph node had before ([`OutPortSpec::aliases`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<PortName>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Per-scope layout keyed `"root"` or by subgraph id. Coordinates are graph units
/// (logical pixels at zoom 1 with the default rem size).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Layout(pub BTreeMap<String, ScopeLayout>);

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScopeLayout {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nodes: BTreeMap<NodeId, NodeLayout>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reroutes: BTreeMap<RerouteId, [f32; 2]>,
    /// A link (identified by its destination) passes through these reroutes in order.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub routes: BTreeMap<String, Vec<RerouteId>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub frames: BTreeMap<FrameId, Frame>,
    /// Sticky notes: Markdown text on the canvas, saved with the workflow, never run.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub notes: BTreeMap<NoteId, Note>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viewport: Option<Viewport>,
    /// How many runs the app's Run button queues for this document (root scope only; absent = 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_count: Option<u32>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NodeLayout {
    pub pos: [f32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f32>,
    /// The height of a node sized by hand. Only nodes that show media in their body (previews,
    /// compares, loaders with a preview) keep one; other nodes follow their content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f32>,
    /// Per-port row heights for resizable rows (prompts, previews).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rows: BTreeMap<PortName, f32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub collapsed: bool,
    /// A label-colour token (`label3`) or `#RRGGBB` ([`is_node_color`]); tints the node card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<TokenName>,
    /// A locked node refuses `move_nodes`, `remove_nodes` and `dissolve_nodes` until unlocked.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A node colour is a design-token name (`label3`: lower-case letters, digits and underscores,
/// starting with a letter) or an opaque `#RRGGBB` colour.
pub(crate) fn is_node_color(s: &str) -> bool {
    match s.strip_prefix('#') {
        Some(hex) => hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()),
        None => {
            s.starts_with(|c: char| c.is_ascii_lowercase())
                && s.len() <= 32
                && s.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Frame {
    /// x, y, width, height.
    pub rect: [f32; 4],
    pub title: String,
    pub color: TokenName,
    /// A locked frame does not move or resize (its context menu or `UpdateFrame` unlocks it).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
    /// Bypass or mute every node the frame holds ([`ScopeLayout::frame_modes`]); written only when
    /// not active.
    #[serde(default, skip_serializing_if = "FrameMode::is_active")]
    pub mode: FrameMode,
    #[serde(flatten)]
    pub extra: Extra,
}

/// A sticky note: a Markdown text box on the canvas. It belongs to the document, not to any node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Note {
    /// x, y, width, height (graph units).
    pub rect: [f32; 4],
    /// Markdown source.
    pub text: String,
    /// A label-colour token (`label3`).
    pub color: TokenName,
    #[serde(flatten)]
    pub extra: Extra,
}

/// What a frame does to the nodes it holds. Anything but `Active` overrides their own modes.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum FrameMode {
    #[default]
    Active,
    /// Every node inside is bypassed.
    Bypass,
    /// Every node inside is muted.
    Mute,
}

impl FrameMode {
    pub fn is_active(&self) -> bool {
        *self == Self::Active
    }

    /// The node mode this frame mode imposes (`None` while active).
    pub fn node_mode(self) -> Option<NodeMode> {
        match self {
            Self::Active => None,
            Self::Bypass => Some(NodeMode::Bypass),
            Self::Mute => Some(NodeMode::Muted),
        }
    }

    /// "Active", "Bypassed", "Muted".
    pub fn label(self) -> &'static str {
        match self {
            Self::Active => "Active",
            Self::Bypass => "Bypassed",
            Self::Mute => "Muted",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Viewport {
    pub center: [f32; 2],
    pub zoom: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

/// Why a text is not a graph document this build can open.
#[derive(Debug, thiserror::Error)]
pub enum DocError {
    #[error("not a valid graph document: {0}")]
    Json(#[from] serde_json::Error),
    #[error("not a Graft graph (format {0:?}, expected \"graft.graph\")")]
    Format(String),
    #[error("graph format version {0} is newer than this build supports ({FORMAT_VERSION})")]
    Version(u32),
}

/// Lower-case RFC 4648 base32 alphabet used for generated ids.
const BASE32: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";

/// Characters after the prefix of a generated id (`n_` + 6 = 30 random bits).
pub(crate) const GENERATED_ID_CHARS: usize = 6;

/// 32 random bits from the random tail of a UUIDv7 (the OS RNG behind `uuid`).
pub(crate) fn random_u32() -> u32 {
    let b = uuid::Uuid::now_v7().into_bytes();
    u32::from_le_bytes([b[12], b[13], b[14], b[15]])
}

/// `prefix` + 6 base32 characters drawn from `entropy`, retried until `taken` says the id is
/// free. Pass a deterministic `entropy` for reproducible ids (demos, fixtures).
pub(crate) fn fresh_id(
    prefix: &str,
    mut entropy: impl FnMut() -> u32,
    taken: impl Fn(&str) -> bool,
) -> String {
    loop {
        let bits = entropy();
        let mut id = String::with_capacity(prefix.len() + GENERATED_ID_CHARS);
        id.push_str(prefix);
        id.extend((0..GENERATED_ID_CHARS).map(|i| BASE32[(bits >> (5 * i) & 31) as usize] as char));
        if !taken(&id) {
            return id;
        }
    }
}

impl GraphDoc {
    /// An empty document with a fresh UUIDv7 id.
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            format: FORMAT_TAG.to_owned(),
            version: FORMAT_VERSION,
            id: uuid::Uuid::now_v7().to_string(),
            meta: GraphMeta {
                title: title.into(),
                ..GraphMeta::default()
            },
            requires: Requires::default(),
            nodes: NodeMap::new(),
            subgraphs: BTreeMap::new(),
            interface: Interface::default(),
            banks: BTreeMap::new(),
            assets: BTreeMap::new(),
            layout: Layout::default(),
            extra: BTreeMap::new(),
        }
    }
    /// Parses without checking the format tag (`cargo xtask check-graph`, fragments).
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }
    /// Parses and checks the format tag and version: the entry point for opening documents. Both are read
    /// first, so a document of a newer version is refused as that, whatever else is in it.
    pub fn load(text: &str) -> Result<Self, DocError> {
        #[derive(Deserialize)]
        struct Head {
            format: String,
            version: u32,
        }
        let head: Head = serde_json::from_str(text)?;
        if head.format != FORMAT_TAG {
            return Err(DocError::Format(head.format));
        }
        if head.version > FORMAT_VERSION {
            return Err(DocError::Version(head.version));
        }
        Ok(serde_json::from_str(text)?)
    }
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("graph documents always serialise")
    }
    /// The same document under a new id ("save as copy").
    pub fn with_new_id(mut self) -> Self {
        self.id = uuid::Uuid::now_v7().to_string();
        self
    }

    // ---- scopes ----

    /// `root`, then every subgraph in id order.
    pub fn scopes(&self) -> impl Iterator<Item = Scope> + '_ {
        std::iter::once(Scope::Root).chain(self.subgraphs.keys().cloned().map(Scope::Subgraph))
    }
    pub fn has_scope(&self, scope: &Scope) -> bool {
        match scope {
            Scope::Root => true,
            Scope::Subgraph(id) => self.subgraphs.contains_key(id),
        }
    }
    pub fn scope_nodes(&self, scope: &Scope) -> Option<&NodeMap> {
        match scope {
            Scope::Root => Some(&self.nodes),
            Scope::Subgraph(id) => self.subgraphs.get(id).map(|s| &s.nodes),
        }
    }
    pub(crate) fn scope_nodes_mut(&mut self, scope: &Scope) -> Option<&mut NodeMap> {
        match scope {
            Scope::Root => Some(&mut self.nodes),
            Scope::Subgraph(id) => self.subgraphs.get_mut(id).map(|s| &mut s.nodes),
        }
    }
    pub fn node(&self, scope: &Scope, id: &NodeId) -> Option<&Node> {
        self.scope_nodes(scope)?.get(id)
    }
    pub fn node_mut(&mut self, scope: &Scope, id: &NodeId) -> Option<&mut Node> {
        self.scope_nodes_mut(scope)?.get_mut(id)
    }
    /// The layout of a scope, if it has one.
    pub fn scope_layout(&self, scope: &Scope) -> Option<&ScopeLayout> {
        self.layout.0.get(&scope.layout_key())
    }
    /// The layout of a scope, created empty when missing.
    pub fn scope_layout_mut(&mut self, scope: &Scope) -> &mut ScopeLayout {
        self.layout.0.entry(scope.layout_key()).or_default()
    }
    /// Every link of a scope as `(destination, source)`, in destination order.
    pub fn links<'a>(
        &'a self,
        scope: &Scope,
    ) -> impl Iterator<Item = (InPortRef, &'a OutPortRef)> + 'a {
        self.scope_nodes(scope).into_iter().flat_map(|nodes| {
            nodes.iter().flat_map(|(id, n)| {
                n.inputs
                    .iter()
                    .filter_map(move |(port, input)| match input {
                        Input::Link { from } => Some((
                            InPortRef {
                                node: id.clone(),
                                port: port.clone(),
                            },
                            from,
                        )),
                        Input::Const { .. } => None,
                    })
            })
        })
    }
    /// What feeds an input: the link of a node input, or of a subgraph output (`$out:image`).
    pub fn link_source(&self, scope: &Scope, to: &InPortRef) -> Option<&OutPortRef> {
        if to.node.is_subgraph_outputs() {
            let Scope::Subgraph(id) = scope else {
                return None;
            };
            let outputs = &self.subgraphs.get(id)?.outputs;
            return outputs.iter().find(|o| o.name == to.port)?.from.as_ref();
        }
        match self.node(scope, &to.node)?.inputs.get(&to.port)? {
            Input::Link { from } => Some(from),
            Input::Const { .. } => None,
        }
    }
    /// The inputs fed by a node's outputs within its scope, the subgraph's own outputs (`$out:image`)
    /// included.
    pub fn consumers(&self, scope: &Scope, node: &NodeId) -> Vec<(InPortRef, PortName)> {
        let outputs = match scope {
            Scope::Subgraph(id) => self.subgraphs.get(id).map(|s| s.outputs.as_slice()),
            Scope::Root => None,
        };
        let read = outputs.into_iter().flatten().filter_map(|o| {
            let from = o.from.as_ref().filter(|f| &f.node == node)?;
            let to = InPortRef {
                node: NodeId::new(NodeId::SUBGRAPH_OUTPUTS),
                port: o.name.clone(),
            };
            Some((to, from.port.clone()))
        });
        self.links(scope)
            .filter(|(_, from)| &from.node == node)
            .map(|(to, from)| (to, from.port.clone()))
            .chain(read)
            .collect()
    }
    /// Local subgraph calls (`@sub/<id>`) of a scope: `(calling node, subgraph)`.
    pub fn subgraph_calls<'a>(
        &'a self,
        scope: &Scope,
    ) -> impl Iterator<Item = (&'a NodeId, &'a SubgraphId)> + 'a {
        self.scope_nodes(scope).into_iter().flat_map(|nodes| {
            nodes.iter().filter_map(|(id, n)| match &n.ty {
                NodeTypeRef::Subgraph(sg) => Some((id, sg)),
                NodeTypeRef::Plugin { .. } => None,
            })
        })
    }

    // ---- id generation ----

    /// A fresh `n_xxxxxx` id, unique within the scope (and never the reserved `$in`).
    pub fn fresh_node_id(&self, scope: &Scope) -> NodeId {
        self.fresh_node_id_with(scope, random_u32)
    }
    /// [`Self::fresh_node_id`] with caller-supplied entropy (reproducible ids).
    pub fn fresh_node_id_with(&self, scope: &Scope, entropy: impl FnMut() -> u32) -> NodeId {
        let nodes = self.scope_nodes(scope);
        NodeId::new(fresh_id("n_", entropy, |id| {
            nodes.is_some_and(|n| n.contains_key(&NodeId::new(id)))
        }))
    }
    /// A fresh `r_xxxxxx` reroute id, unique within the scope's layout.
    pub fn fresh_reroute_id(&self, scope: &Scope) -> RerouteId {
        let layout = self.scope_layout(scope);
        RerouteId::new(fresh_id("r_", random_u32, |id| {
            layout.is_some_and(|l| l.reroutes.contains_key(&RerouteId::new(id)))
        }))
    }
    /// A fresh `f_xxxxxx` frame id, unique within the scope's layout.
    pub fn fresh_frame_id(&self, scope: &Scope) -> FrameId {
        let layout = self.scope_layout(scope);
        FrameId::new(fresh_id("f_", random_u32, |id| {
            layout.is_some_and(|l| l.frames.contains_key(&FrameId::new(id)))
        }))
    }
    /// A fresh `sn_xxxxxx` note id, unique within the scope's layout.
    pub fn fresh_note_id(&self, scope: &Scope) -> NoteId {
        let layout = self.scope_layout(scope);
        NoteId::new(fresh_id("sn_", random_u32, |id| {
            layout.is_some_and(|l| l.notes.contains_key(&NoteId::new(id)))
        }))
    }
    /// A fresh `sg_xxxxxx` subgraph id, unique in the document.
    pub fn fresh_subgraph_id(&self) -> SubgraphId {
        SubgraphId::new(fresh_id("sg_", random_u32, |id| {
            self.subgraphs.contains_key(&SubgraphId::new(id))
        }))
    }
}
