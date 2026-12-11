//! Graph document (`.leaxer.json`). Unknown fields are preserved through `extra`.

use leaxer_types::*;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, str::FromStr};

pub const FORMAT_TAG: &str = "leaxer.graph";
pub const FORMAT_VERSION: u32 = 1;

pub type NodeMap = imbl::OrdMap<NodeId, Node>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GraphDoc {
    /// Always `"leaxer.graph"`.
    pub format: String,
    pub version: u32,
    /// UUIDv7; stable across saves, new on "save as copy".
    pub id: String,
    #[serde(default)]
    pub meta: GraphMeta,
    #[serde(default)]
    pub requires: Requires,
    #[schemars(with = "BTreeMap<NodeId, Node>")]
    pub nodes: NodeMap,
    #[serde(default)]
    pub subgraphs: BTreeMap<SubgraphId, Subgraph>,
    #[serde(default)]
    pub interface: Interface,
    /// Wildcard banks the graph references, so a recipe stays one file: `__name__` resolves here
    /// first, then in the configured wildcard folders. Part of cache keys through the expanded text.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub banks: BTreeMap<String, Bank>,
    /// Ignored by validation, compile and cache keys.
    #[serde(default)]
    pub layout: Layout,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GraphMeta {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Present when the graph is published as a recipe (app mode form, MCP recipe tool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<RecipeMeta>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// A wildcard bank carried by the document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum Bank {
    /// Entries inline, one string per entry (multi-line entries keep their newlines).
    Embedded { entries: Vec<String> },
    /// A bank file referenced like a model: by content hash and name, with optional download
    /// sources; resolved in the wildcard folders (a hash mismatch is a warning, as for `ModelRef`).
    Ref {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sha256: Option<Sha256>,
        name: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        sources: Vec<ModelSource>,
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
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Requires {
    /// Plugin name → semver requirement.
    #[serde(default)]
    pub plugins: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// `{ "from": "n_ckpt:model" }` or `{ "value": <json> }`. Every input may be either.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum Input {
    Link { from: OutPortRef },
    Const { value: serde_json::Value },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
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
        Ok(if s == "root" { Self::Root } else { Self::Subgraph(SubgraphId::new(s)) })
    }
}
leaxer_types::string_serde!(Scope, "Scope");

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Subgraph {
    pub title: String,
    pub inputs: Vec<InterfacePort>,
    pub outputs: Vec<SubgraphOutput>,
    #[schemars(with = "BTreeMap<NodeId, Node>")]
    pub nodes: NodeMap,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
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
    #[serde(default)]
    pub constraints: Constraints,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubgraphOutput {
    pub name: PortName,
    #[serde(rename = "type")]
    pub ty: TypeExpr,
    pub from: OutPortRef,
}

/// Root interface: app mode, recipes, MCP recipe tools and `leaxer run --input`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Interface {
    #[serde(default)]
    pub inputs: Vec<InterfaceInput>,
    #[serde(default)]
    pub outputs: Vec<InterfaceOutput>,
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
}

/// Per-scope layout keyed `"root"` or by subgraph id. Coordinates are graph units
/// (logical pixels at zoom 1 with the default rem size).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Layout(pub BTreeMap<String, ScopeLayout>);

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScopeLayout {
    #[serde(default)]
    pub nodes: BTreeMap<NodeId, NodeLayout>,
    #[serde(default)]
    pub reroutes: BTreeMap<RerouteId, [f32; 2]>,
    /// A link (identified by its destination) passes through these reroutes in order.
    #[serde(default)]
    pub routes: BTreeMap<String, Vec<RerouteId>>,
    #[serde(default)]
    pub frames: BTreeMap<FrameId, Frame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viewport: Option<Viewport>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NodeLayout {
    pub pos: [f32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f32>,
    /// Per-port row heights for resizable rows (prompts, previews).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rows: BTreeMap<PortName, f32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub collapsed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<TokenName>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Frame {
    /// x, y, width, height.
    pub rect: [f32; 4],
    pub title: String,
    pub color: TokenName,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Viewport {
    pub center: [f32; 2],
    pub zoom: f32,
}

impl GraphDoc {
    pub fn new(title: impl Into<String>) -> Self {
        let _ = title.into();
        todo!("core lane: new document with a UUIDv7 id")
    }
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).expect("graph documents always serialise")
    }
    pub fn scope_nodes(&self, scope: &Scope) -> Option<&NodeMap> {
        match scope {
            Scope::Root => Some(&self.nodes),
            Scope::Subgraph(id) => self.subgraphs.get(id).map(|s| &s.nodes),
        }
    }
}
