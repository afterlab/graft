//! Loader nodes from the model browser: a dropped model row adds its loader node at the drop point,
//! and a picked model is set on the selected loader node. Both are one transaction on the editor's
//! session (so one undo step), then the node is selected.

use gpui_kit::*;
use leaxer_graph::{Item, SelectOp};
use leaxer_types::{NodeId, Type};

use super::controls::Key;
use super::model::Value;
use super::view::CanvasView;
use crate::models::{LoaderRequest, kind_of_loader};

/// What the canvas asks its host for.
#[derive(Clone, Debug)]
pub enum CanvasEvent {
    /// A click on the model field of a loader node: open the model picker for `kind` below the field
    /// (window coordinates). The node is already selected, so a pick lands on it
    /// ([`CanvasView::set_loader_model`]).
    PickModel { kind: &'static str, current: Option<String>, at: Point<Pixels> },
}

impl EventEmitter<CanvasEvent> for CanvasView {}

impl CanvasView {
    /// A click on a select row: when it is the model field of a loader node, select the node and
    /// ask the host for the picker instead of opening the one-option list. Returns whether it did.
    pub(super) fn open_model_picker(&mut self, key: Key, cx: &mut Context<Self>) -> bool {
        let (id, is_model, label) = {
            let graph = self.shared.graph.borrow();
            let node = &graph.nodes[key.0 as usize];
            let row = &node.inputs[key.1 as usize];
            let label = match (&row.value, &row.widget) {
                (Value::Choice(i), Some(super::model::WidgetKind::Select { options })) => options.get(*i).map(|o| o.to_string()),
                _ => None,
            };
            (node.id.to_string(), matches!(row.port.ty, Some(Type::ModelFile(_))), label)
        };
        let scope = self.editor.scope().clone();
        let node_id = NodeId::new(id);
        let Some(kind) = self.editor.doc().node(&scope, &node_id).and_then(|n| kind_of_loader(&n.ty.to_string())) else { return false };
        if !is_model {
            return false;
        }
        let Some(canvas) = self.shared.bounds.get() else { return false };
        let field = self.viewport.rect_to_screen(super::geometry::control_rect(&self.shared.graph.borrow().nodes[key.0 as usize], key.1 as usize), canvas);
        self.select(SelectOp::Set(vec![Item::Node(scope, node_id)]), cx);
        let current = label.filter(|name| name != "none");
        cx.emit(CanvasEvent::PickModel { kind, current, at: point(field.origin.x, field.origin.y + field.size.height) });
        true
    }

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
        let mut found = self.editor.selection().items.iter().filter_map(|item| match item {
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
