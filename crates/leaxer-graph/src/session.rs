//! One open document: snapshot, revision, history, selection.

use crate::*;
use leaxer_types::*;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, path::PathBuf, sync::Arc};

/// Where an edit came from. Agent edits share the undo stack and are labelled in the UI.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Origin {
    Ui,
    Mcp { client: String },
    Cli,
    Undo,
    Redo,
    System,
}

/// Read-only view of node specs the session needs for type checking edits. Implemented by
/// `leaxer_registry::NodeRegistry`.
pub trait SpecSource: Send + Sync {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>>;
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId>;
}

/// Read-only view of the model registry: the detected architecture of a referenced file.
pub trait ModelTypes: Send + Sync {
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId>;
}

/// Copy/paste payload: nodes, their internal links, layout and the subgraphs they call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Fragment {
    pub format: String,
    #[schemars(with = "std::collections::BTreeMap<NodeId, Node>")]
    pub nodes: NodeMap,
    #[serde(default)]
    pub layout: ScopeLayout,
    #[serde(default)]
    pub subgraphs: std::collections::BTreeMap<SubgraphId, Subgraph>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum Item {
    Node(Scope, NodeId),
    Reroute(Scope, RerouteId),
    Frame(Scope, FrameId),
    Link(Scope, InPortRef),
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "op", content = "items", rename_all = "snake_case")]
pub enum SelectOp {
    Set(Vec<Item>),
    Add(Vec<Item>),
    Remove(Vec<Item>),
    Toggle(Vec<Item>),
    Clear,
    All(Scope),
}

/// Session state outside the document and outside undo. Undo restores the selection that
/// existed before the undone transaction.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Selection {
    pub items: BTreeSet<Item>,
    pub primary: Option<Item>,
}

/// Bound socket types of one node instance, for drawing and snapping.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResolvedPorts {
    pub inputs: Vec<(PortName, Option<Type>)>,
    pub outputs: Vec<(PortName, Option<Type>)>,
    pub bindings: Bindings,
}

/// The ranked answer used by wire snapping and by `Connect` (same function, so the preview
/// never disagrees with the commit).
#[derive(Clone, Debug, PartialEq)]
pub enum Connectable {
    Exact,
    Coerces(Coercion),
    Maps,
    No(Mismatch),
}

#[derive(Clone, Debug)]
pub struct HistoryEntry {
    pub tx: Transaction,
    pub inverse: Transaction,
    pub label: String,
    pub origin: Origin,
    pub selection_before: Selection,
}

/// Two bounded stacks (default 500). Any new edit clears redo.
#[derive(Clone, Debug, Default)]
pub struct History {
    pub undo: Vec<HistoryEntry>,
    pub redo: Vec<HistoryEntry>,
    pub open_coalesce: Option<CoalesceKey>,
}

pub struct LoadReport {
    pub migrated: Vec<(Scope, NodeId, NodeTypeRef)>,
    pub diagnostics: Diagnostics,
}

pub struct Session {
    doc: Arc<GraphDoc>,
    revision: Revision,
    history: History,
    selection: Selection,
    specs: Arc<dyn SpecSource>,
    models: Arc<dyn ModelTypes>,
    path: Option<PathBuf>,
    dirty: bool,
}

impl Session {
    /// Runs declarative migrations and initial validation.
    pub fn new(doc: GraphDoc, specs: Arc<dyn SpecSource>, models: Arc<dyn ModelTypes>) -> (Session, LoadReport) {
        let _ = (doc, specs, models);
        todo!("core lane")
    }
    pub fn snapshot(&self) -> Arc<GraphDoc> {
        self.doc.clone()
    }
    pub fn revision(&self) -> Revision {
        self.revision
    }
    pub fn path(&self) -> Option<&PathBuf> {
        self.path.as_ref()
    }
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }
    /// All-or-nothing. `base`: optimistic concurrency (MCP passes the revision it read).
    pub fn apply(&mut self, tx: Transaction, origin: Origin, base: Option<Revision>) -> Result<Applied, EditError> {
        let _ = (tx, origin, base, &self.history, &self.specs, &self.models);
        todo!("core lane")
    }
    pub fn undo(&mut self, origin: Origin) -> Option<Applied> {
        let _ = origin;
        todo!("core lane")
    }
    pub fn redo(&mut self, origin: Origin) -> Option<Applied> {
        let _ = origin;
        todo!("core lane")
    }
    /// The UI calls this at pointer-up / focus-out.
    pub fn end_coalescing(&mut self) {
        self.history.open_coalesce = None;
    }
    pub fn history(&self) -> &History {
        &self.history
    }
    pub fn selection(&self) -> &Selection {
        &self.selection
    }
    pub fn select(&mut self, op: SelectOp) -> &Selection {
        let _ = op;
        todo!("core lane")
    }
    pub fn validate(&self) -> Diagnostics {
        todo!("core lane")
    }
    pub fn port_types(&self, scope: &Scope, node: &NodeId) -> ResolvedPorts {
        let _ = (scope, node);
        todo!("core lane")
    }
    pub fn can_connect(&self, scope: &Scope, from: &OutPortRef, to: &InPortRef) -> Connectable {
        let _ = (scope, from, to);
        todo!("core lane")
    }
    pub fn mark_saved(&mut self, path: PathBuf) {
        self.path = Some(path);
        self.dirty = false;
    }
}
