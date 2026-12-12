//! The document's interface for the interface and recipe dialog: what is exposed, what the selected
//! nodes could expose, and the edits that change it. Everything goes through `transact`, so each
//! change is one undoable step with the usual refusal notices.

use gpui_kit::*;
use leaxer_graph::{EditOp, Input, Interface, InterfaceInput, InterfaceOutput, InterfacePort, RecipeMeta, Transaction};
use leaxer_types::{InPortRef, OutPortRef, PortName};

use super::view::CanvasView;

/// How many candidates the dialog lists at most; a bigger selection is narrowed by the user.
const MAX_CANDIDATES: usize = 24;

/// A read-only view of the document's interface and of what the selection could add to it.
#[derive(Clone, Debug, Default)]
pub struct InterfaceState {
    pub interface: Interface,
    pub recipe: Option<RecipeMeta>,
    /// Inputs of the selected nodes that are free constants and not yet exposed.
    pub input_candidates: Vec<InterfaceInput>,
    /// Outputs of the selected nodes that are not yet exposed.
    pub output_candidates: Vec<InterfaceOutput>,
    /// Interface edits apply to the root graph only.
    pub root: bool,
}

/// `name`, or `node_name` when `name` is taken; `None` when neither is a valid port name.
fn free_name(node: &str, name: &str, taken: &dyn Fn(&str) -> bool) -> Option<PortName> {
    [name.to_owned(), format!("{node}_{name}")].into_iter().find(|n| PortName::is_valid(n) && !taken(n)).map(PortName::new)
}

impl CanvasView {
    pub fn interface_state(&self) -> InterfaceState {
        let doc = self.editor.doc();
        let root = self.editor.scope().is_root();
        let mut state = InterfaceState { interface: doc.interface.clone(), recipe: doc.meta.recipe.clone(), root, ..Default::default() };
        if !root {
            return state;
        }
        let scope = self.editor.scope().clone();
        for id in self.selected_nodes() {
            let Some(node) = doc.node(&scope, &id) else { continue };
            let Some(spec) = self.editor.instance_spec(&doc, node) else { continue };
            let title = node.title.clone().unwrap_or_else(|| spec.title.clone());
            for p in &spec.inputs {
                let bind = InPortRef { node: id.clone(), port: p.name.clone() };
                let free = !p.link_only && p.variadic.is_none() && !matches!(node.inputs.get(&p.name), Some(Input::Link { .. }));
                let constant = p.ty.concrete().is_some_and(|t| t.is_constant_capable());
                let known = doc.interface.inputs.iter().any(|e| e.bind.contains(&bind)) || state.input_candidates.iter().any(|c| c.bind.contains(&bind));
                if !free || !constant || known || state.input_candidates.len() >= MAX_CANDIDATES {
                    continue;
                }
                let taken = |n: &str| doc.interface.inputs.iter().any(|e| e.port.name.as_str() == n) || state.input_candidates.iter().any(|c| c.port.name.as_str() == n);
                let Some(name) = free_name(id.as_str(), p.name.as_str(), &taken) else { continue };
                let port = InterfacePort {
                    name,
                    ty: p.ty.clone(),
                    default: None,
                    label: Some(p.label.clone().unwrap_or_else(|| p.name.to_string())),
                    widget: p.widget.clone(),
                    constraints: p.constraints.clone(),
                    group: Some(title.clone()),
                };
                state.input_candidates.push(InterfaceInput { port, bind: vec![bind] });
            }
            for out in &spec.outputs {
                let from = OutPortRef { node: id.clone(), port: out.name.clone() };
                let known = doc.interface.outputs.iter().any(|e| e.from == from) || state.output_candidates.iter().any(|c| c.from == from);
                if known || state.output_candidates.len() >= MAX_CANDIDATES {
                    continue;
                }
                let taken = |n: &str| doc.interface.outputs.iter().any(|e| e.name.as_str() == n) || state.output_candidates.iter().any(|c| c.name.as_str() == n);
                let Some(name) = free_name(id.as_str(), out.name.as_str(), &taken) else { continue };
                state.output_candidates.push(InterfaceOutput { name, from, label: out.label.clone() });
            }
        }
        state
    }

    /// One undoable interface edit; `false` when the document refused it (a notice says why).
    pub fn edit_interface(&mut self, ops: Vec<EditOp>, label: &str, cx: &mut Context<Self>) -> bool {
        self.end_coalescing();
        self.transact(Transaction { ops, label: Some(label.to_owned()), coalesce: None }, cx).is_some()
    }

    /// Publish (or unpublish) the document as a recipe, or drop its recipe entry with `None`.
    pub fn set_recipe(&mut self, recipe: Option<RecipeMeta>, cx: &mut Context<Self>) -> bool {
        let mut meta = self.editor.doc().meta.clone();
        if meta.recipe == recipe {
            return true;
        }
        let label = match &recipe {
            Some(r) if r.publish => format!("Publish recipe {}", r.slug),
            Some(_) => "Edit recipe".to_owned(),
            None => "Remove recipe".to_owned(),
        };
        meta.recipe = recipe;
        self.edit_interface(vec![EditOp::SetMeta { meta }], &label, cx)
    }

}
