//! Parts of a workflow, what changed in it, and what one edit did: the shapes of the questions and the answers.

use crate::{Diagnostic, GraphDoc, Input, Origin, Revision, Scope, Selection};
use graft_types::{InPortRef, NodeId, NodeTypeRef, OutPortRef, PortName, SubgraphId, TypeExpr};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// A part of a workflow. What is left out does not narrow it; the rest must all hold.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GraphQuery {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<Scope>,
    /// How many levels of subgraphs inside `scope`; all of them when left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<String>,
    /// Short or full node types.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub types: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub find: Option<Find>,
    /// `node` or `node:port`: what it reads, all the way up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
    /// `node` or `node:port`: what reads it, all the way down.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub downstream: Option<String>,
    /// Only what a run would use now.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub active: bool,
    /// Also the value of every input, with where it comes from.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub values: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Find {
    /// Nodes that load a model.
    Models,
    /// Nodes that name a file.
    Files,
    /// Output nodes.
    Outputs,
    /// Nodes that do something outside Graft.
    Effects,
    /// Nodes no output reads.
    Unconnected,
    /// Bypassed and muted nodes.
    Off,
}

/// The answer to a [`GraphQuery`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GraphPart {
    pub revision: Revision,
    /// The document with the asked nodes only.
    pub graph: GraphDoc,
    /// Links between a node of the part and one that is left out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cut: Vec<CutLink>,
    /// The subgraphs the part shows nodes of.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<ScopePlace>,
    /// With `values`: scope, node, input.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, BTreeMap<NodeId, BTreeMap<PortName, InputValue>>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CutLink {
    pub scope: Scope,
    pub from: OutPortRef,
    pub to: InPortRef,
}

/// Where a subgraph stands: every node that calls it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScopePlace {
    pub scope: Scope,
    pub title: String,
    pub called_by: Vec<CallPlace>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CallPlace {
    pub scope: Scope,
    pub node: NodeId,
}

/// Where the value of an input comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValueFrom {
    /// Set on the node itself.
    Own,
    Link,
    /// The default of its type, or of the subgraph it calls.
    Default,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InputValue {
    pub is: ValueFrom,
    /// The output it is linked to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<OutPortRef>,
    /// The value that results; none when only a run makes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
}

/// A subgraph of a document: its sockets, what they lead to inside, and each place that calls it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubgraphAbout {
    /// `@sub/<id>`.
    pub r#type: String,
    pub id: SubgraphId,
    pub title: String,
    pub revision: Revision,
    pub inputs: Vec<SubgraphSocket>,
    pub outputs: Vec<SubgraphSocket>,
    /// The subgraphs used inside, all levels.
    pub inside: Vec<SubgraphId>,
    pub calls: Vec<SubgraphUse>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubgraphSocket {
    pub name: PortName,
    pub r#type: TypeExpr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    /// `node:port` inside: what an input feeds, or what an output is fed by.
    pub inner: Vec<String>,
}

/// One node that calls a subgraph, with what its sockets get there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubgraphUse {
    pub scope: Scope,
    pub node: NodeId,
    pub inputs: BTreeMap<PortName, InputValue>,
}

/// An edit in numbers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EditSummary {
    pub nodes_modified: usize,
    pub links_changed: usize,
    pub problems_resolved: usize,
    pub problems_introduced: usize,
    pub problems_remaining: usize,
}

/// What is different between two states of a document.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Changes {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes_added: Vec<NodePlace>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes_removed: Vec<NodePlace>,
    /// Another title, type, mode or other field of a node.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes_changed: Vec<FieldChange>,
    /// Values and links of inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs_changed: Vec<InputChange>,
    /// `interface`, `meta`, `layout`, or the id of a subgraph whose sockets changed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub other: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NodePlace {
    pub scope: Scope,
    pub node: NodeId,
    pub r#type: NodeTypeRef,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FieldChange {
    pub scope: Scope,
    pub node: NodeId,
    pub field: String,
    pub before: Value,
    pub after: Value,
}

/// None: the input was not set, or is not any more.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InputChange {
    pub scope: Scope,
    pub to: InPortRef,
    pub before: Option<Input>,
    pub after: Option<Input>,
}

/// What happened to a document since a revision.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChangesSince {
    pub since: Revision,
    pub revision: Revision,
    /// The history does not reach back that far, or the document was opened again: read the graph.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub too_old: bool,
    #[serde(default)]
    pub changes: Changes,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems_new: Vec<Diagnostic>,
    /// The ids of the problems that are gone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems_gone: Vec<String>,
    /// What is selected now.
    #[serde(default)]
    pub selection: Selection,
}

/// What one edit changed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EditChanges {
    pub edit: String,
    pub label: String,
    /// Who made it.
    pub origin: Origin,
    /// The document's revision now.
    pub revision: Revision,
    pub changes: Changes,
}

/// An edit taken back.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Undone {
    /// The new step that takes it back; its own `edit` takes that back again.
    pub applied: crate::Applied,
    /// What was changed since and therefore stays.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kept: Vec<Kept>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Kept {
    pub scope: Scope,
    /// A node, `node:port` or what else stays.
    pub what: String,
    pub why: String,
}
