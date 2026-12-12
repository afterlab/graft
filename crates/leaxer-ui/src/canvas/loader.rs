//! Loader nodes from the model browser: a dropped model row adds its loader node at the drop point,
//! and a picked model is set on the selected loader node. Both are one transaction on the editor's
//! session (so one undo step), then the node is selected.

use gpui_kit::*;
use leaxer_graph::{Item, SelectOp};
use leaxer_types::NodeId;

use super::view::CanvasView;
use crate::models::{LoaderRequest, kind_of_loader};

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

    /// The selected loader node (id and model kind), when exactly one loader is selected.
    pub fn selected_loader(&self) -> Option<(NodeId, &'static str)> {
        let scope = self.editor.scope();
        let doc = self.editor.doc();
        let selection = self.editor.selection();
        let mut found = selection.items.iter().filter_map(|item| match item {
            Item::Node(s, id) if s == scope => {
                let kind = kind_of_loader(&doc.node(scope, id)?.ty.to_string())?;
                Some((id.clone(), kind))
            }
            _ => None,
        });
        let first = found.next()?;
        found.next().is_none().then_some(first)
    }

    /// Sets the picked model on the selected loader node of the same type.
    pub fn set_loader_model(&mut self, request: &LoaderRequest, cx: &mut Context<Self>) -> Result<NodeId, String> {
        let scope = self.editor.scope().clone();
        let doc = self.editor.doc();
        let selected = self.editor.selection().items.iter().find_map(|item| match item {
            Item::Node(s, id) if *s == scope && doc.node(&scope, id).is_some_and(|n| n.ty.to_string() == request.node_type) => Some(id.clone()),
            _ => None,
        });
        let id = selected.ok_or_else(|| format!("select a {} node first", request.node_type.rsplit('/').next().unwrap_or("loader")))?;
        let tx = request.set_input(scope, id.clone())?;
        self.transact(tx, cx).ok_or_else(|| format!("{} was refused", request.label))?;
        Ok(id)
    }
}
