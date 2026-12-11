//! Typing a document: resolves node specs and types node instances from their links, so drawing,
//! snapping, `Connect` and validation all agree (one function, `leaxer_types::type_node`).

use crate::topology::{adjacency, path};
use crate::{EditError, GraphDoc, Input, ModelTypes, Node, Scope, SpecSource, Subgraph};
use leaxer_types::*;
use serde_json::json;
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    rc::Rc,
    sync::Arc,
};

type TypingKey = (Scope, NodeId);

/// Types one document snapshot. Results are cached, so build a new `Typer` after every change.
pub(crate) struct Typer<'a> {
    pub doc: &'a GraphDoc,
    specs: &'a dyn SpecSource,
    models: &'a dyn ModelTypes,
    spec_cache: RefCell<HashMap<NodeTypeRef, Option<Arc<NodeSpec>>>>,
    typings: RefCell<HashMap<TypingKey, Option<Rc<NodeTyping>>>>,
    active: RefCell<Vec<TypingKey>>,
}

impl<'a> Typer<'a> {
    pub fn new(doc: &'a GraphDoc, specs: &'a dyn SpecSource, models: &'a dyn ModelTypes) -> Self {
        Self { doc, specs, models, spec_cache: RefCell::default(), typings: RefCell::default(), active: RefCell::default() }
    }

    pub fn models(&self) -> &'a dyn ModelTypes {
        self.models
    }

    /// The spec a node type resolves to: exact version, else the newest installed minor of the same
    /// major, or the synthesized spec of a local subgraph call.
    pub fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        if let Some(hit) = self.spec_cache.borrow().get(ty) {
            return hit.clone();
        }
        let found = match ty {
            NodeTypeRef::Subgraph(id) => self.doc.subgraphs.get(id).map(|sg| Arc::new(call_spec(id, sg))),
            NodeTypeRef::Plugin { plugin, version, name } => self.specs.spec(ty).or_else(|| {
                let compatible = |s: &&Arc<NodeSpec>| s.version.major == version.major && s.version.minor >= version.minor;
                let all = self.specs.versions(plugin, name);
                all.iter().filter(compatible).max_by_key(|s| s.version.minor).cloned()
            }),
        };
        self.spec_cache.borrow_mut().insert(ty.clone(), found.clone());
        found
    }

    pub fn node_spec(&self, scope: &Scope, id: &NodeId) -> Result<(&'a Node, Arc<NodeSpec>), EditError> {
        let node = self.doc.node(scope, id).ok_or_else(|| EditError::UnknownNode { scope: scope.clone(), id: id.clone() })?;
        let spec = self.spec(&node.ty).ok_or_else(|| EditError::UnknownNodeType { ty: node.ty.clone() })?;
        Ok((node, spec))
    }

    pub fn typing(&self, scope: &Scope, id: &NodeId) -> Option<Rc<NodeTyping>> {
        let key = (scope.clone(), id.clone());
        if let Some(hit) = self.typings.borrow().get(&key) {
            return hit.clone();
        }
        if self.active.borrow().contains(&key) {
            return None;
        }
        self.active.borrow_mut().push(key.clone());
        let typed = self.type_instance(scope, id, None).map(Rc::new);
        self.active.borrow_mut().pop();
        self.typings.borrow_mut().insert(key, typed.clone());
        typed
    }

    /// Types one node, optionally pretending the link on `skip` is absent (a link about to be replaced).
    fn type_instance(&self, scope: &Scope, id: &NodeId, skip: Option<&PortName>) -> Option<NodeTyping> {
        let node = self.doc.node(scope, id)?;
        let spec = self.spec(&node.ty)?;
        let mut links = BTreeMap::new();
        for (port, input) in &node.inputs {
            if let (Input::Link { from }, false) = (input, skip == Some(port))
                && let Some(t) = self.output_type(scope, from)
            {
                links.insert(port.clone(), t);
            }
        }
        Some(type_node(&spec, &links, &self.bound_archs(&spec, node)))
    }

    /// The type an output port carries, `None` while it depends on an unbound variable.
    pub fn output_type(&self, scope: &Scope, from: &OutPortRef) -> Option<Type> {
        if from.node.is_subgraph_inputs() {
            let Scope::Subgraph(sg) = scope else { return None };
            let port = self.doc.subgraphs.get(sg)?.inputs.iter().find(|p| p.name == from.port)?;
            return port.ty.concrete().cloned();
        }
        self.typing(scope, &from.node)?.outputs.iter().find(|(n, _)| n == &from.port)?.1.clone()
    }

    /// Arch variables fixed by `TypeParam.bind` rules from this node's constants.
    fn bound_archs(&self, spec: &NodeSpec, node: &Node) -> BTreeMap<VarName, ArchId> {
        let constant = |port: &PortName| match node.inputs.get(port) {
            Some(Input::Const { value }) => Some(value.clone()),
            Some(Input::Link { .. }) => None,
            None => spec.inputs.iter().find(|p| &p.name == port).and_then(|p| p.default.clone()),
        };
        let mut bound = BTreeMap::new();
        for tp in &spec.type_params {
            let arch = match &tp.bind {
                Some(BindRule::FromInput(port)) => constant(port).and_then(|v| v.as_str().filter(|s| ArchId::is_valid(s)).map(ArchId::new)),
                Some(BindRule::FromModelFile(port)) => {
                    constant(port).and_then(|v| serde_json::from_value::<ModelRef>(v).ok()).and_then(|m| self.models.arch_of(&m).or(m.arch))
                }
                None => None,
            };
            if let Some(a) = arch {
                bound.insert(tp.name.clone(), a);
            }
        }
        bound
    }

    /// What `from` → `to` would do: the one answer behind wire snapping and `Connect`.
    /// Errors name a missing node or port, a const-only port or a cycle.
    pub fn can_connect(&self, scope: &Scope, from: &OutPortRef, to: &InPortRef) -> Result<Connectable, EditError> {
        let (_, to_spec) = self.node_spec(scope, &to.node)?;
        let unknown_port = |node: &NodeId, port: &PortName| EditError::UnknownPort { node: node.clone(), port: port.clone() };
        let port = to_spec.input_port(&to.port).ok_or_else(|| unknown_port(&to.node, &to.port))?;
        if port.const_only {
            return Err(EditError::ConstOnly { to: to.clone() });
        }
        if from.node.is_subgraph_inputs() {
            let Scope::Subgraph(sg) = scope else { return Err(unknown_port(&from.node, &from.port)) };
            if !self.doc.subgraphs.get(sg).is_some_and(|s| s.inputs.iter().any(|p| p.name == from.port)) {
                return Err(unknown_port(&from.node, &from.port));
            }
        } else {
            let (_, from_spec) = self.node_spec(scope, &from.node)?;
            if !from_spec.outputs.iter().any(|o| o.name == from.port) {
                return Err(unknown_port(&from.node, &from.port));
            }
            if from.node == to.node {
                return Err(EditError::Cycle { path: vec![to.node.clone()] });
            }
            if let Some(p) = path(&adjacency(self.doc, scope), &to.node, &from.node) {
                return Err(EditError::Cycle { path: p });
            }
        }
        // A source that is still unresolved cannot be judged; validation re-checks the link later.
        let Some(src) = self.output_type(scope, from) else { return Ok(Connectable::Exact) };
        let env = self.type_instance(scope, &to.node, Some(&to.port)).map(|t| t.bindings).unwrap_or_default();
        Ok(connectable(&src, &port.ty, &env))
    }
}

/// The spec of a local subgraph call: its interface becomes ordinary typed ports.
fn call_spec(id: &SubgraphId, sg: &Subgraph) -> NodeSpec {
    let inputs: Vec<_> = sg
        .inputs
        .iter()
        .map(|p| {
            json!({"name": p.name, "ty": p.ty, "label": p.label, "default": p.default, "optional": p.default.is_some(),
                        "constraints": p.constraints, "widget": p.widget})
        })
        .collect();
    let outputs: Vec<_> = sg.outputs.iter().map(|o| json!({"name": o.name, "ty": o.ty})).collect();
    serde_json::from_value(json!({"id": id, "version": "1.0", "title": sg.title, "category": "subgraph",
                                  "inputs": inputs, "outputs": outputs, "implementations": []}))
    .expect("a subgraph interface is always a valid node spec")
}
