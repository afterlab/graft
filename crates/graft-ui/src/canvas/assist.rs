//! What the Assistant panel asks of the canvas: the document on screen, the names its nodes go by, showing nodes it
//! speaks of, and a pasted picture as a file. Here too is where the view goes when an agent edits out of sight.

use gpui_kit::*;
use graft_core::DocId;
use graft_graph::{ChangeSet, GraphDoc, Item, Scope, SelectOp};
use graft_types::{NodeId, NodeSpec, NodeTypeRef};
use std::path::PathBuf;
use std::sync::Arc;

use super::gesture::{Gesture, MoveDrag};
use super::view::CanvasView;
use super::viewport::Viewport;
use super::{geometry, runpaths};
use crate::display;
use crate::editor::Catalog;

/// The names the user sees on the cards of one workflow, for ids and types of the engine.
#[derive(Clone)]
pub struct Names {
    pub doc: Arc<GraphDoc>,
    catalog: Arc<Catalog>,
}

impl Names {
    /// The title on the card of a node.
    pub fn node(&self, id: &str) -> Option<String> {
        runpaths::title_of(&self.doc, &self.catalog, id)
    }

    /// The title of a node type, named "Sampler" or in full.
    pub fn kind(&self, ty: &str) -> String {
        let id = ty.rsplit('/').next().unwrap_or(ty);
        self.spec(id)
            .map_or_else(|| display::words(id), |s| display::title(&s.title))
    }

    fn spec(&self, id: &str) -> Option<Arc<NodeSpec>> {
        let entry = self.catalog.entries().iter().find(|e| e.spec.id == id)?;
        Some(entry.spec.clone())
    }

    /// An input of a node as its row says it: "Steps".
    pub fn port(&self, node: &str, port: &str) -> String {
        let spec = runpaths::resolve(&self.doc, node).and_then(|(_, _, n)| match &n.ty {
            ty @ NodeTypeRef::Plugin { .. } => self.catalog.resolve(ty),
            NodeTypeRef::Subgraph(_) => None,
        });
        let label = spec.and_then(|s| {
            let port = s.inputs.iter().find(|p| p.name.as_str() == port)?;
            port.label.clone()
        });
        display::port(port, label.as_deref())
    }

    /// Every node of the workflow itself, with its title.
    pub fn all(&self) -> Vec<(String, String)> {
        let nodes = self.doc.scope_nodes(&Scope::Root);
        let ids = nodes.into_iter().flat_map(|n| n.keys());
        ids.filter_map(|id| Some((id.to_string(), self.node(id.as_str())?)))
            .collect()
    }
}

impl CanvasView {
    /// The document on screen. None without an engine.
    pub fn current_doc(&self) -> Option<DocId> {
        self.editor.doc_id().cloned()
    }

    pub fn names(&self) -> Names {
        Names {
            doc: self.editor.doc(),
            catalog: self.editor.catalog().clone(),
        }
    }

    /// Selects these nodes of the workflow and brings them into view.
    pub fn show_nodes(&mut self, ids: &[String], cx: &mut Context<Self>) {
        if let [one] = ids {
            return self.reveal_node(one, cx);
        }
        if *self.editor.scope() != Scope::Root {
            self.cancel_gesture(cx);
            self.editor.open_scope(Scope::Root);
            self.refresh(cx);
        }
        let known: Vec<NodeId> = {
            let graph = self.shared.graph.borrow();
            let there = ids.iter().filter(|id| graph.find(id).is_some());
            there.map(|id| NodeId::new(id.as_str())).collect()
        };
        if known.is_empty() {
            return;
        }
        if let (Some(canvas), Some(all)) = (self.shared.bounds.get(), self.around(&known)) {
            self.viewport = Viewport::fit(all, canvas);
        }
        let items = known.into_iter().map(|id| Item::Node(Scope::Root, id));
        self.select(SelectOp::Set(items.collect()), cx);
    }

    /// The box around these nodes of the scope on screen.
    fn around(&self, ids: &[NodeId]) -> Option<Bounds<f32>> {
        let graph = self.shared.graph.borrow();
        ids.iter()
            .filter_map(|id| graph.find(id.as_str()))
            .map(|ix| geometry::node_bounds(&graph.nodes[ix as usize]))
            .reduce(|a, b| a.union(&b))
    }

    /// After an agent's edit on screen: the view moves to what it changed, but only when none of it can be seen.
    pub(super) fn follow_agent(&mut self, changes: &ChangeSet) {
        let scope = self.editor.scope().clone();
        let here = super::agent::touched(changes).filter(|(s, _)| *s == scope);
        let ids: Vec<NodeId> = here.map(|(_, id)| id).collect();
        let idle = matches!(self.gesture, super::gesture::Gesture::Idle);
        let (Some(canvas), true) = (self.shared.bounds.get(), idle) else {
            return;
        };
        let view = self.viewport.visible(canvas);
        let seen = |id: &NodeId| {
            self.around(std::slice::from_ref(id))
                .is_some_and(|b| b.intersects(&view))
        };
        if ids.iter().any(seen) {
            return;
        }
        let Some(all) = self.around(&ids) else { return };
        let whole = Viewport::fit(all, canvas);
        self.viewport.center = whole.center;
        self.viewport.zoom = self.viewport.zoom.min(whole.zoom);
    }

    /// Where pasted and dropped pictures go; a file dialog starts here.
    pub fn inputs_folder(&self) -> PathBuf {
        self.inputs_dir()
    }

    /// A file of a run that is only kept while Graft runs, copied to the inputs folder.
    pub fn keep_file(&self, path: &std::path::Path) -> std::io::Result<PathBuf> {
        let part = |p: Option<&std::ffi::OsStr>| p.unwrap_or_default().to_string_lossy().into_owned();
        let (stem, ext) = (part(path.file_stem()), part(path.extension()));
        super::drop::write_new(&std::fs::read(path)?, &self.inputs_dir(), &stem, &ext)
    }

    /// The results of the nodes that are being dragged: the Assistant takes them when they are let go over it.
    pub fn dragged_results(&self) -> Vec<PathBuf> {
        match &self.gesture {
            Gesture::Move(m) => self.results_of(m),
            _ => Vec::new(),
        }
    }

    pub(super) fn results_of(&self, m: &MoveDrag) -> Vec<PathBuf> {
        let graph = self.shared.graph.borrow();
        let prefixes = runpaths::scope_prefixes(&self.editor.doc(), self.editor.scope());
        let of = |ix: u32| {
            let id = &graph.nodes.get(ix as usize)?.id;
            let path = |p: &String| if p.is_empty() { id.to_string() } else { format!("{p}/{id}") };
            let paths: Vec<String> = prefixes.iter().map(path).collect();
            Some(self.runs.files_any(&paths)?.records.iter().map(|r| r.path.clone()).collect::<Vec<_>>())
        };
        m.nodes.iter().filter_map(|(ix, _)| of(*ix)).flatten().collect()
    }

    /// A picture from the clipboard, saved into the inputs folder as Paste on the canvas does.
    pub fn save_pasted(&self, image: &Image) -> std::io::Result<PathBuf> {
        let ext = image.format.extension();
        super::drop::write_new(&image.bytes, &self.inputs_dir(), "pasted", ext)
    }
}
