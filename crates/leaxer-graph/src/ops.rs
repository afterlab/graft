//! Typed edit operations and transactions. JSON shape (MCP `edit_graph`): `{"op": "connect", …}`.

use crate::{Diagnostic, Frame, Fragment, GraphMeta, InterfaceInput, InterfaceOutput, InterfacePort,
            NodeLayout, NodeMode, Scope, SubgraphOutput, Viewport, Input};
use leaxer_types::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Document revision: +1 per applied transaction (undo and redo included).
pub type Revision = u64;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Transaction {
    pub ops: Vec<EditOp>,
    /// Shown in undo history and toasts: "Connect ckpt.model → sampler.model", "Agent: add hires fix".
    #[serde(default)]
    pub label: Option<String>,
    /// Consecutive transactions with the same key merge into one history entry (slider scrubs).
    #[serde(default)]
    pub coalesce: Option<CoalesceKey>,
}

/// `(node, port, gesture id)` for a widget scrub; any string for other gestures.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CoalesceKey(pub String);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EditOp {
    /// `id` may be chosen by the caller (agents use readable ids); subsequent ops of the same
    /// transaction may reference it.
    AddNode {
        scope: Scope,
        #[serde(default)]
        id: Option<NodeId>,
        #[serde(rename = "type")]
        ty: NodeTypeRef,
        #[serde(default)]
        inputs: BTreeMap<PortName, Input>,
        #[serde(default)]
        pos: Option<[f32; 2]>,
        #[serde(default)]
        title: Option<String>,
        #[serde(default)]
        props: BTreeMap<String, serde_json::Value>,
    },
    /// `reconnect`: splice links through, like bypass, where types allow.
    RemoveNodes { scope: Scope, ids: Vec<NodeId>, #[serde(default)] reconnect: bool },
    /// Replaces an existing link on the target. Refused with `TypeMismatch` per `can_connect`.
    Connect { scope: Scope, from: OutPortRef, to: InPortRef },
    /// The input falls back to its constant or default.
    Disconnect { scope: Scope, to: InPortRef },
    SetInput { scope: Scope, to: InPortRef, value: serde_json::Value },
    ResetInput { scope: Scope, to: InPortRef },
    /// Insert a node on an existing link, wiring the best-matching ports (one undo step).
    InsertOnLink {
        scope: Scope,
        link: InPortRef,
        #[serde(default)]
        id: Option<NodeId>,
        #[serde(rename = "type")]
        ty: NodeTypeRef,
        pos: [f32; 2],
    },
    SetNodeMode { scope: Scope, ids: Vec<NodeId>, mode: NodeMode },
    SetNodeTitle { scope: Scope, id: NodeId, title: Option<String> },
    SetNodeProps { scope: Scope, id: NodeId, props: BTreeMap<String, serde_json::Value> },
    /// Upgrade with the declared migration chain.
    ChangeNodeVersion { scope: Scope, id: NodeId, to: NodeTypeRef },
    /// `values` → adds `values.N`.
    AddVariadicPort { scope: Scope, id: NodeId, port: PortName },
    RemoveVariadicPort { scope: Scope, to: InPortRef },
    MoveNodes { scope: Scope, ids: Vec<NodeId>, delta: [f32; 2] },
    SetNodeLayout { scope: Scope, id: NodeId, layout: NodeLayout },
    AddReroute { scope: Scope, #[serde(default)] id: Option<RerouteId>, pos: [f32; 2] },
    MoveReroutes { scope: Scope, ids: Vec<RerouteId>, delta: [f32; 2] },
    RemoveReroutes { scope: Scope, ids: Vec<RerouteId> },
    SetRoute { scope: Scope, to: InPortRef, via: Vec<RerouteId> },
    AddFrame { scope: Scope, #[serde(default)] id: Option<FrameId>, frame: Frame },
    UpdateFrame { scope: Scope, id: FrameId, frame: Frame },
    RemoveFrames { scope: Scope, ids: Vec<FrameId> },
    /// Selection → subgraph + one call node ("group").
    CollapseToSubgraph { scope: Scope, ids: Vec<NodeId>, #[serde(default)] subgraph: Option<SubgraphId>, title: String },
    /// Call node → inlined nodes ("ungroup").
    ExpandSubgraphCall { scope: Scope, id: NodeId },
    SetSubgraphInterface { id: SubgraphId, inputs: Vec<InterfacePort>, outputs: Vec<SubgraphOutput> },
    RemoveSubgraph { id: SubgraphId },
    ExposeInput { input: InterfaceInput },
    UnexposeInput { name: PortName },
    ExposeOutput { output: InterfaceOutput },
    UnexposeOutput { name: PortName },
    SetMeta { meta: GraphMeta },
    /// Never recorded in history.
    SetViewport { scope: Scope, viewport: Viewport },
    /// Ids are remapped on collision; the mapping is returned in `Applied::id_map`.
    Paste { scope: Scope, fragment: Fragment, at: [f32; 2] },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Applied {
    pub revision: Revision,
    /// What undo replays.
    pub inverse: Transaction,
    /// Requested or fragment id → actual id (AddNode, Paste, AddFrame, …).
    pub id_map: BTreeMap<String, String>,
    pub changes: ChangeSet,
    /// Warnings produced by the edit (e.g. a now-missing required input).
    pub diagnostics: Vec<Diagnostic>,
}

/// Fine-grained invalidation for the UI and MCP: no full reloads.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChangeSet {
    pub nodes_added: Vec<(Scope, NodeId)>,
    pub nodes_removed: Vec<(Scope, NodeId)>,
    pub inputs_changed: Vec<(Scope, InPortRef)>,
    pub layout_changed: Vec<Scope>,
    /// Socket types re-inferred (an arch variable resolved or changed).
    pub types_changed: Vec<(Scope, NodeId)>,
    pub subgraphs_changed: Vec<SubgraphId>,
    pub interface_changed: bool,
    pub meta_changed: bool,
}

/// A refused transaction. The document is unchanged. Display text goes to the status line / MCP.
#[derive(Clone, Debug, PartialEq, thiserror::Error, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "error", rename_all = "snake_case")]
pub enum EditError {
    #[error("unknown scope {scope}")]
    UnknownScope { scope: Scope },
    #[error("unknown node {id} in {scope}")]
    UnknownNode { scope: Scope, id: NodeId },
    #[error("unknown node type {ty}")]
    UnknownNodeType { ty: NodeTypeRef },
    #[error("node {node} has no port {port}")]
    UnknownPort { node: NodeId, port: PortName },
    #[error("cannot connect {from} to {to}: {reason}")]
    TypeMismatch { from: OutPortRef, to: InPortRef, found: Type, expected: TypeExpr, reason: Mismatch },
    #[error("the link would create a cycle through {path:?}")]
    Cycle { path: Vec<NodeId> },
    #[error("id {id} already exists")]
    DuplicateId { id: String },
    #[error("invalid value for {to}: {reason}")]
    InvalidValue { to: InPortRef, reason: String },
    #[error("{to} only accepts a constant")]
    ConstOnly { to: InPortRef },
    #[error("{to} only accepts a link")]
    LinkOnly { to: InPortRef },
    #[error("the graph changed (revision {actual}, expected {expected}); re-read it and retry")]
    StaleRevision { expected: Revision, actual: Revision },
    #[error("op {index}: {reason}")]
    InvalidOp { index: usize, reason: String },
}
