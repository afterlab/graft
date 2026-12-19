//! Loader nodes from the model browser: a dropped model row adds its loader node at the drop point,
//! and a picked model is set on the selected loader node. Both are one transaction on the editor's
//! session (so one undo step), then the node is selected.

use gpui_kit::*;
use graft_graph::{Item, SelectOp, resolve_spec};
use graft_types::{NodeId, WidgetHint};

use super::view::CanvasView;
use crate::editor::DocModels;
use crate::models::{LoaderRequest, input_of_loader};

impl CanvasView {
    /// Adds the loader for `request` at a window position (the pointer or the canvas centre when
    /// `None`); the new node is selected. Returns its id.
    pub fn add_loader(&mut self, request: &LoaderRequest, at: Option<Point<Pixels>>, cx: &mut Context<Self>) -> Result<NodeId, String> {
        let at = at.unwrap_or_else(|| self.drop_point());
        let graph = self.shared.bounds.get().map_or(self.viewport.center, |b| self.viewport.to_graph(at, b));
        let scope = self.editor.scope().clone();
        let id = self.editor.doc().fresh_node_id(&scope);
        let tx = request.transaction(scope.clone(), Some(id.clone()), [graph.x, graph.y])?;
        self.transact(tx, cx).ok_or_else(|| format!("{} was refused", request.label))?;
        self.select(SelectOp::Set(vec![Item::Node(scope, id.clone())]), cx);
        Ok(id)
    }

    /// The selected loader node with the kind and the architectures of the files it takes, when exactly one loader is selected.
    pub fn selected_loader(&self) -> Option<(NodeId, String, Vec<String>)> {
        let scope = self.editor.scope();
        let doc = self.editor.doc();
        let selection = self.editor.selection();
        let mut found = selection.items.iter().filter_map(|item| match item {
            Item::Node(s, id) if s == scope => {
                let node = doc.node(scope, id)?;
                let spec = resolve_spec(&**self.editor.catalog(), &DocModels, &node.ty)?;
                let port = input_of_loader(&spec)?;
                let Some(WidgetHint::Model { kind, .. }) = &port.widget else { return None };
                let archs = graft_graph::model_archs(&spec, node, port).iter().map(ToString::to_string).collect();
                Some((id.clone(), kind.to_string(), archs))
            }
            _ => None,
        });
        let first = found.next()?;
        found.next().is_none().then_some(first)
    }

}
