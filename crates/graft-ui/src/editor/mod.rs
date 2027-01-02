//! The editor: the core session of the open document, the node catalog it types against and the
//! scopes open as tabs. The UI changes the document only through transactions on this session
//! (`graft_graph::Session`); selection, undo and redo are session state too.

mod catalog;
mod locks;
mod store;

pub use catalog::{Catalog, DocModels, Entry, read_bounded};
pub use store::Store;

/// Graph documents larger than this are refused rather than read.
pub const MAX_GRAPH_BYTES: u64 = 64 << 20;

use graft_graph::*;
use graft_types::*;
use std::sync::Arc;

/// How many times the whole edit history was copied on this thread (tests).
#[cfg(test)]
pub(crate) mod copies {
    thread_local! {
        pub(crate) static HISTORY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
}

/// What the history list is made of.
pub struct HistoryRows {
    /// All the steps that can be undone.
    pub total: usize,
    /// The newest of them, oldest first: label and who made the edit.
    pub done: Vec<(String, Origin)>,
    /// What was undone, the next to be redone first.
    pub undone: Vec<(String, Origin)>,
}

/// Gives each editor (each open workflow) a number that stays with it when its tab moves.
static NEXT_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct Editor {
    store: Store,
    /// Identifies the workflow for run events and agent edits, whatever its tab position.
    uid: u64,
    catalog: Arc<Catalog>,
    /// The scope the canvas shows.
    scope: Scope,
    /// Open tabs, root first.
    tabs: Vec<Scope>,
}

impl Editor {
    pub fn new(doc: GraphDoc, catalog: Arc<Catalog>) -> Self {
        let specs: Arc<dyn SpecSource> = catalog.clone();
        let (session, _) = Session::new(doc, specs, Arc::new(DocModels));
        Self::with_store(Store::Local(std::cell::RefCell::new(session)), catalog)
    }

    /// An editor whose document lives in the engine's document table (one engine document per
    /// workflow); `path` is the file it was read from. Falls back to a local session when the
    /// engine refuses the document.
    pub fn in_engine(
        engine: &Arc<graft_core::LocalEngine>,
        doc: GraphDoc,
        path: Option<std::path::PathBuf>,
        catalog: Arc<Catalog>,
    ) -> Self {
        match Store::open_in_engine(engine, doc.clone(), path.clone(), catalog.clone()) {
            Ok(store) => Self::with_store(store, catalog),
            Err(e) => {
                tracing::warn!("the engine did not open the document, editing it locally: {e}");
                let mut editor = Self::new(doc, catalog);
                if let Some(path) = path {
                    editor.mark_saved(path);
                }
                editor
            }
        }
    }

    /// A workflow that is an engine document opened by another client (an MCP agent): the canvas shows it as a tab.
    pub fn attach(
        engine: &Arc<graft_core::LocalEngine>,
        doc: graft_core::DocId,
        catalog: Arc<Catalog>,
    ) -> Option<Self> {
        let store = Store::attach(engine, doc, catalog.clone())?;
        Some(Self::with_store(store, catalog))
    }

    fn with_store(store: Store, catalog: Arc<Catalog>) -> Self {
        let uid = NEXT_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            store,
            uid,
            catalog,
            scope: Scope::Root,
            tabs: vec![Scope::Root],
        }
    }

    pub fn uid(&self) -> u64 {
        self.uid
    }

    /// The engine document this workflow is, when it lives in the engine.
    pub fn doc_id(&self) -> Option<&graft_core::DocId> {
        self.store.doc_id()
    }

    /// The workflow is the one on screen now.
    pub fn activate(&self) {
        self.store.activate();
    }

    /// The document as it is now was saved, or its changes were given up: a crash does not bring them back.
    pub fn forget_recovery(&self) {
        self.store.forget_recovery();
    }

    /// Runs `f` on the session (the engine's or the local one).
    pub fn with<R>(&self, f: impl FnOnce(&mut Session) -> R) -> R {
        self.store.with(f)
    }

    pub fn path(&self) -> Option<std::path::PathBuf> {
        self.with(|s| s.path().cloned())
    }

    /// The file at this full path, if the workflow may read it: nothing else is shown on its cards.
    pub fn readable(&self, path: std::path::PathBuf) -> Option<std::path::PathBuf> {
        self.with(|s| s.reads(&path)).then_some(path)
    }

    pub fn is_dirty(&self) -> bool {
        self.with(|s| s.is_dirty())
    }

    /// The edit history as the list shows it, read where it is: the edits themselves are not copied.
    pub fn history_rows(&self, most: usize) -> HistoryRows {
        self.with(|s| {
            let h = s.history();
            let done = h.labels();
            let first = done.len().saturating_sub(most);
            let row = |label: &str, origin: &Origin| (label.to_owned(), origin.clone());
            HistoryRows {
                total: done.len(),
                done: done[first..]
                    .iter()
                    .map(|(label, origin)| row(label, origin))
                    .collect(),
                undone: h
                    .redo
                    .iter()
                    .rev()
                    .map(|e| row(&e.label, &e.origin))
                    .collect(),
            }
        })
    }

    /// How many steps there are to undo and to redo.
    pub fn history_len(&self) -> (usize, usize) {
        self.with(|s| (s.history().undo.len(), s.history().redo.len()))
    }

    /// A copy of the whole history, for the tests that compare it.
    #[cfg(test)]
    pub fn history(&self) -> History {
        copies::HISTORY.with(|c| c.set(c.get() + 1));
        self.with(|s| s.history().clone())
    }

    pub fn doc(&self) -> Arc<GraphDoc> {
        self.with(|s| s.snapshot())
    }

    pub fn catalog(&self) -> &Arc<Catalog> {
        &self.catalog
    }

    /// Types the workflow against `catalog` from now on (plugins changed).
    pub fn set_catalog(&mut self, catalog: Arc<Catalog>) {
        self.store.set_catalog(catalog.clone());
        self.catalog = catalog;
    }

    pub fn revision(&self) -> Revision {
        self.with(|s| s.revision())
    }

    pub fn scope(&self) -> &Scope {
        &self.scope
    }

    pub fn tabs(&self) -> &[Scope] {
        &self.tabs
    }

    /// Shows a scope. The open scopes are the path the breadcrumb shows: going back to one of them drops
    /// the deeper ones, a new one goes at the end.
    pub fn open_scope(&mut self, scope: Scope) {
        match self.tabs.iter().position(|s| *s == scope) {
            Some(at) => self.tabs.truncate(at + 1),
            None => self.tabs.push(scope.clone()),
        }
        self.scope = scope;
    }

    /// Drops tabs whose subgraph no longer exists (after an ungroup or an undo).
    pub fn prune_tabs(&mut self) {
        let doc = self.with(|s| s.snapshot());
        self.tabs.retain(|s| doc.has_scope(s));
        if !doc.has_scope(&self.scope) {
            self.scope = Scope::Root;
        }
    }

    /// A tab's title: the graph title for the root, the subgraph title otherwise.
    pub fn scope_title(&self, scope: &Scope) -> String {
        let doc = self.with(|s| s.snapshot());
        match scope {
            Scope::Root if doc.meta.title.is_empty() => "Workflow".to_owned(),
            Scope::Root => doc.meta.title.clone(),
            Scope::Subgraph(id) => doc
                .subgraphs
                .get(id)
                .map_or_else(|| id.to_string(), |s| s.title.clone()),
        }
    }

    /// One UI transaction on the current revision. A gesture that wires a model into a Sampler also gives it the
    /// settings that fit that model, in the same undo step (`Session::with_fitting`); a text that names an asset binds it.
    pub fn apply(&mut self, tx: Transaction) -> Result<Applied, EditError> {
        self.store.apply(tx)
    }

    /// The settings that fit the model wired into a Sampler, with the edits that give it all of them.
    pub fn model_settings(&self, scope: &Scope, node: &NodeId) -> Option<graft_graph::Fitting> {
        self.with(|s| s.model_settings(scope, node))
    }

    pub fn undo(&mut self) -> Option<Applied> {
        self.with(|s| s.undo(Origin::Ui))
    }

    pub fn redo(&mut self) -> Option<Applied> {
        self.with(|s| s.redo(Origin::Ui))
    }

    /// The document was written to `path`: it is clean now.
    pub fn mark_saved(&mut self, path: std::path::PathBuf) {
        self.with(|s| s.mark_saved(path));
    }

    pub fn end_coalescing(&mut self) {
        self.with(|s| s.end_coalescing());
    }

    pub fn select(&mut self, op: SelectOp) -> Selection {
        self.with(|s| s.select(op).clone())
    }

    pub fn selection(&self) -> Selection {
        self.with(|s| s.selection().clone())
    }

    pub fn can_connect(&self, from: &OutPortRef, to: &InPortRef) -> Connectable {
        self.with(|s| s.can_connect(&self.scope, from, to))
    }

    /// The ports one node instance has: its plugin spec, a flow node's body-derived ports, or a
    /// subgraph call's interface. `None` when the type is not installed.
    pub fn instance_spec(&self, doc: &GraphDoc, node: &Node) -> Option<Arc<NodeSpec>> {
        match &node.ty {
            NodeTypeRef::Plugin { .. } => {
                let spec = graft_graph::with_settings(self.catalog.resolve(&node.ty)?, node);
                if spec.ports_from.is_some() {
                    return Some(
                        flow_ports(&spec, &node.props, &doc.subgraphs)
                            .map(Arc::new)
                            .unwrap_or(spec),
                    );
                }
                Some(spec)
            }
            NodeTypeRef::Subgraph(id) => doc.subgraphs.get(id).map(|sg| {
                let spec_of = |ty: &NodeTypeRef| self.catalog.resolve(ty);
                Arc::new(graft_graph::sockets::call_spec(doc, id, sg, &spec_of))
            }),
        }
    }
}
