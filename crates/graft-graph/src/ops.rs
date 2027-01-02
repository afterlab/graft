//! Typed edit operations and transactions. JSON shape (MCP `edit_graph`): `{"op": "connect", …}`.

use crate::{
    Bank, Diagnostic, Extra, Fragment, Frame, GraphMeta, Input, Interface, InterfaceInput,
    InterfaceOutput, InterfacePort, Node, NodeLayout, NodeMode, Note, Scope, ScopeLayout,
    SubgraphOutput, Viewport,
};
use graft_types::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Document revision: +1 per applied transaction (undo and redo included).
pub type Revision = u64;

/// The most runs one request queues (the app's Run count, `graft run --count`, MCP `run` count).
pub const MAX_RUN_COUNT: u32 = 9999;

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

impl CoalesceKey {
    const TURN: &'static str = "turn/";

    /// The key of one turn of the assistant: every edit made with it is one undo step, whatever is clicked on the
    /// canvas between them. Only an edit of the user's own in between starts a second step.
    pub fn turn(id: &str) -> Self {
        Self(format!("{}{id}", Self::TURN))
    }

    pub fn is_turn(&self) -> bool {
        self.turn_id().is_some()
    }

    /// The turn this is the key of.
    pub fn turn_id(&self) -> Option<&str> {
        self.0.strip_prefix(Self::TURN)
    }
}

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
    RemoveNodes {
        scope: Scope,
        ids: Vec<NodeId>,
        #[serde(default)]
        reconnect: bool,
    },
    /// Replaces an existing link on the target. Refused with `TypeMismatch` per `can_connect`.
    Connect {
        scope: Scope,
        from: OutPortRef,
        to: InPortRef,
    },
    /// The input falls back to its constant or default; a part of a list input (`values.2`) stays, empty.
    /// `$out:<name>` as the destination (here and in `Connect`) is an output of the subgraph itself.
    Disconnect {
        scope: Scope,
        to: InPortRef,
    },
    SetInput {
        scope: Scope,
        to: InPortRef,
        value: serde_json::Value,
    },
    ResetInput {
        scope: Scope,
        to: InPortRef,
    },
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
    SetNodeMode {
        scope: Scope,
        ids: Vec<NodeId>,
        mode: NodeMode,
    },
    SetNodeTitle {
        scope: Scope,
        id: NodeId,
        title: Option<String>,
    },
    SetNodeProps {
        scope: Scope,
        id: NodeId,
        props: BTreeMap<String, serde_json::Value>,
    },
    /// Upgrade with the declared migration chain.
    ChangeNodeVersion {
        scope: Scope,
        id: NodeId,
        to: NodeTypeRef,
    },
    /// Another node type in the place of a node: id, title, place, colour, mode and every input and output whose name
    /// both have stay (values the new one does not take, and the wires of the others, go).
    ReplaceNode {
        scope: Scope,
        id: NodeId,
        #[serde(rename = "type")]
        ty: NodeTypeRef,
    },
    /// `values` → adds an empty `values.N` after the last one stored; `values.4` → adds that one, when
    /// it is at most the next after what the node shows. Refused at the port's maximum.
    AddVariadicPort {
        scope: Scope,
        id: NodeId,
        port: PortName,
    },
    /// Removes one part of a list input, down to the port's minimum; the parts after it move up with
    /// their wires and values.
    RemoveVariadicPort {
        scope: Scope,
        to: InPortRef,
    },
    MoveNodes {
        scope: Scope,
        ids: Vec<NodeId>,
        delta: [f32; 2],
    },
    /// Sets (`Some`) or clears (`None`) the colour of each node: a label token (`label3`) or
    /// `#RRGGBB`. Layout only; a node without a layout gets one at the origin.
    SetNodeColor {
        scope: Scope,
        ids: Vec<NodeId>,
        #[serde(default)]
        color: Option<TokenName>,
    },
    /// Locks or unlocks each node. A locked node cannot be moved, removed or dissolved (`node.locked`).
    SetNodeLocked {
        scope: Scope,
        ids: Vec<NodeId>,
        locked: bool,
    },
    /// Removes the nodes and feeds each consumer of their outputs from the node's first linked input that
    /// fits it (the bypass rule); `links_added` lists the new links.
    DissolveNodes {
        scope: Scope,
        ids: Vec<NodeId>,
    },
    /// `None` removes the node's layout (it is placed automatically again).
    SetNodeLayout {
        scope: Scope,
        id: NodeId,
        layout: Option<NodeLayout>,
    },
    AddReroute {
        scope: Scope,
        #[serde(default)]
        id: Option<RerouteId>,
        pos: [f32; 2],
    },
    MoveReroutes {
        scope: Scope,
        ids: Vec<RerouteId>,
        delta: [f32; 2],
    },
    RemoveReroutes {
        scope: Scope,
        ids: Vec<RerouteId>,
    },
    SetRoute {
        scope: Scope,
        to: InPortRef,
        via: Vec<RerouteId>,
    },
    AddFrame {
        scope: Scope,
        #[serde(default)]
        id: Option<FrameId>,
        frame: Frame,
    },
    UpdateFrame {
        scope: Scope,
        id: FrameId,
        frame: Frame,
    },
    RemoveFrames {
        scope: Scope,
        ids: Vec<FrameId>,
    },
    AddNote {
        scope: Scope,
        #[serde(default)]
        id: Option<NoteId>,
        note: Note,
    },
    UpdateNote {
        scope: Scope,
        id: NoteId,
        note: Note,
    },
    RemoveNotes {
        scope: Scope,
        ids: Vec<NoteId>,
    },
    /// Selection → subgraph + one call node ("Convert to Subgraph").
    CollapseToSubgraph {
        scope: Scope,
        ids: Vec<NodeId>,
        #[serde(default)]
        subgraph: Option<SubgraphId>,
        /// Id of the call node that replaces the selection; generated when absent.
        #[serde(default)]
        call: Option<NodeId>,
        title: String,
    },
    /// Call node → inlined nodes ("Unpack Subgraph").
    ExpandSubgraphCall {
        scope: Scope,
        id: NodeId,
        /// Subgraph node id → id in this scope. Ids not listed stay when free, else are generated;
        /// the applied transaction lists them all, so redo recreates the same ids.
        #[serde(default)]
        ids: BTreeMap<NodeId, NodeId>,
    },
    /// The subgraph's sockets, in order. A socket keeps its wires and values inside and in every node
    /// that runs the subgraph while its name is listed, or while `renamed_*` (old name → new name)
    /// says what it is called now; the wires of a socket that is gone end. Refused when a flow node
    /// with this body could no longer run.
    SetSubgraphInterface {
        id: SubgraphId,
        inputs: Vec<InterfacePort>,
        outputs: Vec<SubgraphOutput>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        renamed_inputs: BTreeMap<PortName, PortName>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        renamed_outputs: BTreeMap<PortName, PortName>,
    },
    RemoveSubgraph {
        id: SubgraphId,
    },
    /// The call node `id` runs a copy of its subgraph from now on; the other calls keep the old one. Added in 0.1.6.
    CopySubgraph {
        scope: Scope,
        id: NodeId,
        /// Id of the copy; generated when absent.
        #[serde(default)]
        subgraph: Option<SubgraphId>,
    },
    /// Changes single sockets of a subgraph; those not named stay as they are, with their wires and values
    /// ([`EditOp::SetSubgraphInterface`] takes the whole list). Names are those before the op, but in `order_*`, which puts
    /// the sockets it names first. A new socket has the type of the port inside. Added in 0.1.6.
    ChangeSockets {
        id: SubgraphId,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        add_inputs: Vec<NewInput>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        add_outputs: Vec<NewOutput>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        rename_inputs: BTreeMap<PortName, PortName>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        rename_outputs: BTreeMap<PortName, PortName>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        remove_inputs: Vec<PortName>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        remove_outputs: Vec<PortName>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        order_inputs: Vec<PortName>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        order_outputs: Vec<PortName>,
    },
    ExposeInput {
        input: InterfaceInput,
    },
    UnexposeInput {
        name: PortName,
    },
    ExposeOutput {
        output: InterfaceOutput,
    },
    UnexposeOutput {
        name: PortName,
    },
    SetMeta {
        meta: GraphMeta,
    },
    /// Never recorded in history.
    SetViewport {
        scope: Scope,
        viewport: Viewport,
    },
    /// The app's Run count for the document (`layout.root.run_count`, 1 to 9999; 1 clears it). Never
    /// recorded in history, like the viewport.
    SetRunCount {
        count: u32,
    },
    /// Ids are remapped on collision; the mapping is returned in `Applied::id_map`. `at` is where the
    /// fragment's top-left corner lands; `None` keeps the fragment's own coordinates.
    Paste {
        scope: Scope,
        fragment: Fragment,
        #[serde(default)]
        at: Option<[f32; 2]>,
    },
    /// Plugin requirements of the document (`requires.plugins`).
    SetRequires {
        plugins: BTreeMap<String, crate::PluginRequirement>,
    },
    /// Adds, replaces (`Some`) or removes (`None`) one embedded or referenced wildcard bank.
    SetBank {
        name: String,
        #[serde(default)]
        bank: Option<Bank>,
    },
    /// "@name" means this version of an asset. Writing a new name does it by itself.
    BindAsset {
        name: String,
        id: AssetId,
        version: u32,
        /// The engine fills it in.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asset: Option<AssetBinding>,
    },
    /// "@name" is plain text again.
    UnbindAsset {
        name: String,
    },
    /// The inverse of structural edits: puts the named scopes (and the interface) back exactly as
    /// they were. Valid anywhere, but meant for undo.
    Restore {
        scopes: Vec<ScopeSnapshot>,
        #[serde(default)]
        interface: Option<Interface>,
    },
}

/// An input `change_sockets` adds to a subgraph: what is given to it goes to `to`, a port inside.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NewInput {
    pub name: PortName,
    pub to: InPortRef,
}

/// An output `change_sockets` adds to a subgraph: it gives what the port `from` inside gives.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NewOutput {
    pub name: PortName,
    pub from: OutPortRef,
}

/// One scope as it was before an edit. `state: None` means the scope (a subgraph) did not exist.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScopeSnapshot {
    pub scope: Scope,
    #[serde(default)]
    pub state: Option<ScopeContents>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScopeContents {
    pub nodes: BTreeMap<NodeId, Node>,
    #[serde(default)]
    pub layout: ScopeLayout,
    /// Title and interface of a subgraph scope; `None` for the root.
    #[serde(default)]
    pub header: Option<SubgraphHeader>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SubgraphHeader {
    pub title: String,
    pub inputs: Vec<InterfacePort>,
    pub outputs: Vec<SubgraphOutput>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Applied {
    pub revision: Revision,
    /// What undo replays.
    pub inverse: Transaction,
    /// Requested or fragment id → actual id (AddNode, Paste, AddFrame, …). An op that asked for no id
    /// is listed as `#<op index>` so the caller can learn the generated one.
    pub id_map: BTreeMap<String, String>,
    pub changes: ChangeSet,
    /// Warnings produced by the edit (e.g. a now-missing required input).
    pub diagnostics: Vec<Diagnostic>,
    /// For each Sampler the edit wired a model into: the settings that fit that model, with the edits that would give
    /// them (the app's gestures make those in the same step; an agent's edit does only what it says). PROVISIONAL in 0.1.1.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fitting: Vec<crate::Fitting>,
    /// `e_...`: the edit, for its changes and for taking it back while the document is open. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<String>,
    /// The edit in numbers. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<crate::EditSummary>,
}

/// Fine-grained invalidation for the UI and MCP: no full reloads.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChangeSet {
    pub nodes_added: Vec<(Scope, NodeId)>,
    pub nodes_removed: Vec<(Scope, NodeId)>,
    pub inputs_changed: Vec<(Scope, InPortRef)>,
    pub layout_changed: Vec<Scope>,
    /// Links that exist after the edit and did not before: `(scope, destination, source)` (a
    /// dissolve lists the links it made here).
    #[serde(default)]
    pub links_added: Vec<(Scope, InPortRef, OutPortRef)>,
    /// Links that existed before the edit and are gone: `(scope, destination, source)`.
    #[serde(default)]
    pub links_removed: Vec<(Scope, InPortRef, OutPortRef)>,
    /// Nodes of another type or version now, and those whose socket types were inferred anew (an arch variable resolved or changed).
    pub types_changed: Vec<(Scope, NodeId)>,
    pub subgraphs_changed: Vec<SubgraphId>,
    pub interface_changed: bool,
    pub meta_changed: bool,
}

/// A refused transaction. The document is unchanged. Display text goes to the status line / MCP.
#[derive(
    Clone, Debug, PartialEq, thiserror::Error, Serialize, Deserialize, schemars::JsonSchema,
)]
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
    #[error("node {node} gives its output {port} only when {setting}; set that first")]
    HiddenOutput {
        node: NodeId,
        port: PortName,
        setting: String,
    },
    #[error("cannot connect {from} to {to}: {reason}")]
    TypeMismatch {
        from: OutPortRef,
        to: InPortRef,
        found: Box<Type>,
        expected: Box<TypeExpr>,
        reason: Box<Mismatch>,
    },
    #[error("the link would create a cycle through {}", .path.iter().map(ToString::to_string).collect::<Vec<_>>().join(" -> "))]
    Cycle { path: Vec<NodeId> },
    #[error("node {id} in {scope} is locked; unlock it before moving or deleting it (node.locked)")]
    Locked { scope: Scope, id: NodeId },
    #[error("{color:?} is not a node colour (a label token such as label3, or #RRGGBB)")]
    InvalidColor { color: String },
    #[error("node {id}: {reason}")]
    InvalidSize { id: NodeId, reason: String },
    #[error("id {id} already exists")]
    DuplicateId { id: String },
    #[error("invalid value for {to}: {reason}")]
    InvalidValue { to: InPortRef, reason: String },
    #[error("{to} only accepts a constant")]
    ConstOnly { to: InPortRef },
    #[error("{to} only accepts a link")]
    LinkOnly { to: InPortRef },
    #[error("the graph changed (revision {actual}, expected {expected}); re-read it and retry")]
    StaleRevision {
        expected: Revision,
        actual: Revision,
    },
    #[error("op {index}: {reason}")]
    InvalidOp { index: usize, reason: String },
    #[error(
        "interface input {name} has type {ty}, which has no constant form (interface.type); declare a File input bound to a loader instead"
    )]
    InterfaceType { name: PortName, ty: String },
}
