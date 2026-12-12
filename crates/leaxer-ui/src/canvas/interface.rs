//! What the interface and recipe dialog (Graph menu) reads and changes: the root interface (inputs
//! and outputs bound to node ports), the selected node's ports that can be exposed, and the
//! recipe publication in the document metadata. Each change is one transaction.

use gpui_kit::*;
use leaxer_graph::{EditOp, Input, InterfaceInput, InterfaceOutput, InterfacePort, RecipeMeta, Scope, Transaction};
use leaxer_types::{InPortRef, OutPortRef, PortName};

use super::view::CanvasView;

#[derive(Clone, Debug, Default)]
pub struct InterfaceView {
    pub title: String,
    /// Declared inputs: name and "type, bound to node.port".
    pub inputs: Vec<(String, String)>,
    pub outputs: Vec<(String, String)>,
    /// The selected node's title and what of it can be exposed (port names).
    pub node: Option<String>,
    pub expose_in: Vec<String>,
    pub expose_out: Vec<String>,
    /// The recipe slug and whether it is published.
    pub recipe: Option<(String, bool)>,
}

fn slug(title: &str) -> String {
    let s: String = title.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    let s = s.split('_').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("_");
    if s.is_empty() { "recipe".to_owned() } else { s }
}

impl CanvasView {
    /// The first selected node of the root graph, with its spec.
    fn exposable(&self) -> Option<(leaxer_types::NodeId, std::sync::Arc<leaxer_types::NodeSpec>)> {
        if !self.editor.scope().is_root() {
            return None;
        }
        let id = self.selected_nodes().into_iter().next()?;
        let doc = self.editor.doc();
        let node = doc.node(self.editor.scope(), &id)?;
        let spec = self.editor.instance_spec(&doc, node)?;
        Some((id, spec))
    }

    pub fn interface_view(&self) -> InterfaceView {
        let doc = self.editor.doc();
        let bound = |b: &[InPortRef]| b.iter().map(|r| format!("{}.{}", r.node, r.port)).collect::<Vec<_>>().join(", ");
        let inputs: Vec<(String, String)> = doc.interface.inputs.iter().map(|i| (i.port.name.to_string(), format!("{}, bound to {}", i.port.ty, bound(&i.bind)))).collect();
        let outputs: Vec<(String, String)> = doc.interface.outputs.iter().map(|o| (o.name.to_string(), format!("from {}.{}", o.from.node, o.from.port))).collect();
        let mut view = InterfaceView {
            title: if doc.meta.title.is_empty() { "Untitled".to_owned() } else { doc.meta.title.clone() },
            recipe: doc.meta.recipe.as_ref().map(|r| (r.slug.clone(), r.publish)),
            ..InterfaceView::default()
        };
        if let Some((id, spec)) = self.exposable()
            && let Some(node) = doc.node(self.editor.scope(), &id)
        {
            view.node = Some(node.title.clone().unwrap_or_else(|| spec.title.clone()));
            let taken = |name: &str, node: &str| doc.interface.inputs.iter().any(|i| i.bind.iter().any(|b| b.node.as_str() == node && b.port.as_str() == name));
            view.expose_in = spec
                .inputs
                .iter()
                .filter(|p| !p.link_only && !matches!(node.inputs.get(&p.name), Some(Input::Link { .. })) && !taken(p.name.as_str(), id.as_str()))
                .map(|p| p.name.to_string())
                .collect();
            view.expose_out = spec.outputs.iter().filter(|o| !doc.interface.outputs.iter().any(|x| x.from.node == id && x.from.port == o.name)).map(|o| o.name.to_string()).collect();
        }
        view.inputs = inputs;
        view.outputs = outputs;
        view
    }

    fn interface_edit(&mut self, op: EditOp, label: String, cx: &mut Context<Self>) {
        self.transact(Transaction { ops: vec![op], label: Some(label), coalesce: None }, cx);
        cx.emit(super::events::CanvasEvent::WorkflowsChanged);
    }

    fn unique_name(&self, base: &str, node: &str, outputs: bool) -> String {
        let doc = self.editor.doc();
        let taken = |n: &str| if outputs { doc.interface.outputs.iter().any(|o| o.name.as_str() == n) } else { doc.interface.inputs.iter().any(|i| i.port.name.as_str() == n) };
        if !taken(base) {
            return base.to_owned();
        }
        let long = format!("{node}_{base}");
        (1..).map(|k| if k == 1 { long.clone() } else { format!("{long}_{k}") }).find(|n| !taken(n)).unwrap_or(long)
    }

    /// Exposes the selected node's input `port` as an interface input.
    pub fn expose_input(&mut self, port: &str, cx: &mut Context<Self>) {
        let Some((id, spec)) = self.exposable() else { return };
        let Some(p) = spec.inputs.iter().find(|p| p.name.as_str() == port) else { return };
        let doc = self.editor.doc();
        let current = doc.node(self.editor.scope(), &id).and_then(|n| match n.inputs.get(&p.name) {
            Some(Input::Const { value }) => Some(value.clone()),
            _ => None,
        });
        let name = self.unique_name(port, id.as_str(), false);
        let input = InterfaceInput {
            port: InterfacePort { name: PortName::new(name.as_str()), ty: p.ty.clone(), default: current.or_else(|| p.default.clone()), label: p.label.clone(), widget: None, constraints: p.constraints.clone(), group: None },
            bind: vec![InPortRef { node: id.clone(), port: p.name.clone() }],
        };
        self.interface_edit(EditOp::ExposeInput { input }, format!("Expose input {name}"), cx);
    }

    pub fn expose_output(&mut self, port: &str, cx: &mut Context<Self>) {
        let Some((id, spec)) = self.exposable() else { return };
        let Some(o) = spec.outputs.iter().find(|o| o.name.as_str() == port) else { return };
        let name = self.unique_name(port, id.as_str(), true);
        let output = InterfaceOutput { name: PortName::new(name.as_str()), from: OutPortRef { node: id.clone(), port: o.name.clone() }, label: o.label.clone() };
        self.interface_edit(EditOp::ExposeOutput { output }, format!("Expose output {name}"), cx);
    }

    pub fn unexpose_input(&mut self, name: &str, cx: &mut Context<Self>) {
        self.interface_edit(EditOp::UnexposeInput { name: PortName::new(name) }, format!("Remove input {name}"), cx);
    }

    pub fn unexpose_output(&mut self, name: &str, cx: &mut Context<Self>) {
        self.interface_edit(EditOp::UnexposeOutput { name: PortName::new(name) }, format!("Remove output {name}"), cx);
    }

    /// Publish (or unpublish) the graph as a recipe: the slug comes from the title the first time.
    pub fn publish_recipe(&mut self, publish: bool, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let mut meta = doc.meta.clone();
        let current = meta.recipe.take();
        meta.recipe = Some(RecipeMeta { slug: current.as_ref().map_or_else(|| slug(&doc.meta.title), |r| r.slug.clone()), description: current.map(|r| r.description).unwrap_or_else(|| doc.meta.description.clone()), publish });
        let label = if publish { "Publish recipe" } else { "Unpublish recipe" };
        let _ = Scope::Root;
        self.interface_edit(EditOp::SetMeta { meta }, label.to_owned(), cx);
    }
}
