//! The editor: the core session of the open document, the node catalog it types against and the
//! scopes open as tabs. The UI changes the document only through transactions on this session
//! (`leaxer_graph::Session`); selection, undo and redo are session state too.

mod catalog;
mod locks;

pub use catalog::{Catalog, DocModels, Entry, read_bounded};

/// Graph documents larger than this are refused rather than read.
pub const MAX_GRAPH_BYTES: u64 = 64 << 20;

use leaxer_graph::*;
use leaxer_types::*;
use std::sync::Arc;

pub struct Editor {
    session: Session,
    catalog: Arc<Catalog>,
    /// The scope the canvas shows.
    scope: Scope,
    /// Open tabs, root first.
    tabs: Vec<Scope>,
    /// Diagnostics from opening the document (migrations, initial validation).
    pub load_diagnostics: Diagnostics,
}

impl Editor {
    pub fn new(doc: GraphDoc, catalog: Arc<Catalog>) -> Self {
        let specs: Arc<dyn SpecSource> = catalog.clone();
        let (session, report) = Session::new(doc, specs, Arc::new(DocModels));
        Self { session, catalog, scope: Scope::Root, tabs: vec![Scope::Root], load_diagnostics: report.diagnostics }
    }

    pub fn doc(&self) -> Arc<GraphDoc> {
        self.session.snapshot()
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn catalog(&self) -> &Arc<Catalog> {
        &self.catalog
    }

    pub fn revision(&self) -> Revision {
        self.session.revision()
    }

    pub fn scope(&self) -> &Scope {
        &self.scope
    }

    pub fn tabs(&self) -> &[Scope] {
        &self.tabs
    }

    /// Shows a scope, opening a tab for it when it has none.
    pub fn open_scope(&mut self, scope: Scope) {
        if !self.tabs.contains(&scope) {
            self.tabs.push(scope.clone());
        }
        self.scope = scope;
    }

    /// Closes a subgraph tab (the root tab stays); the root is shown when it was the current one.
    pub fn close_scope(&mut self, scope: &Scope) {
        if scope.is_root() {
            return;
        }
        self.tabs.retain(|s| s != scope);
        if self.scope == *scope {
            self.scope = Scope::Root;
        }
    }

    /// Drops tabs whose subgraph no longer exists (after an ungroup or an undo).
    pub fn prune_tabs(&mut self) {
        let doc = self.session.snapshot();
        self.tabs.retain(|s| doc.has_scope(s));
        if !doc.has_scope(&self.scope) {
            self.scope = Scope::Root;
        }
    }

    /// A tab's title: the graph title for the root, the subgraph title otherwise.
    pub fn scope_title(&self, scope: &Scope) -> String {
        let doc = self.session.snapshot();
        match scope {
            Scope::Root if doc.meta.title.is_empty() => "Graph".to_owned(),
            Scope::Root => doc.meta.title.clone(),
            Scope::Subgraph(id) => doc.subgraphs.get(id).map_or_else(|| id.to_string(), |s| s.title.clone()),
        }
    }

    /// One UI transaction on the current revision.
    pub fn apply(&mut self, tx: Transaction) -> Result<Applied, EditError> {
        self.session.apply(tx, Origin::Ui, None)
    }

    pub fn undo(&mut self) -> Option<Applied> {
        self.session.undo(Origin::Ui)
    }

    pub fn redo(&mut self) -> Option<Applied> {
        self.session.redo(Origin::Ui)
    }

    /// The document was written to `path`: it is clean now.
    pub fn mark_saved(&mut self, path: std::path::PathBuf) {
        self.session.mark_saved(path);
    }

    pub fn end_coalescing(&mut self) {
        self.session.end_coalescing();
    }

    pub fn select(&mut self, op: SelectOp) -> &Selection {
        self.session.select(op)
    }

    pub fn selection(&self) -> &Selection {
        self.session.selection()
    }

    pub fn can_connect(&self, from: &OutPortRef, to: &InPortRef) -> Connectable {
        self.session.can_connect(&self.scope, from, to)
    }

    /// The ports one node instance has: its plugin spec, a flow node's body-derived ports, or a
    /// subgraph call's interface. `None` when the type is not installed.
    pub fn instance_spec(&self, doc: &GraphDoc, node: &Node) -> Option<Arc<NodeSpec>> {
        match &node.ty {
            NodeTypeRef::Plugin { .. } => {
                let spec = self.catalog.resolve(&node.ty)?;
                if spec.ports_from.is_some() {
                    return Some(flow_ports(&spec, &node.props, &doc.subgraphs).map(Arc::new).unwrap_or(spec));
                }
                Some(spec)
            }
            NodeTypeRef::Subgraph(id) => doc.subgraphs.get(id).map(|sg| Arc::new(call_spec(id, sg))),
        }
    }
}

/// A subgraph call's ports as a node spec (interface inputs and outputs).
fn call_spec(id: &SubgraphId, sg: &Subgraph) -> NodeSpec {
    let spec = serde_json::json!({
        "id": id.to_string(), "version": "1.0", "title": sg.title, "category": "groups", "implementations": [],
    });
    let mut spec: NodeSpec = serde_json::from_value(spec).expect("a minimal node spec");
    spec.inputs = sg.inputs.iter().map(|i| leaxer_graph::flow::port(i, i.ty.clone())).collect();
    spec.outputs = sg.outputs.iter().map(|o| OutPortSpec { name: o.name.clone(), ty: o.ty.clone(), label: None, caps_from: None }).collect();
    spec
}
