//! Typing a document: resolves node specs and types node instances from their links, so drawing,
//! snapping, `Connect` and validation all agree (one function, `graft_types::type_node`).

use crate::flow::{flow_ports, port};
use crate::sockets::call_spec;
use crate::topology::{adjacency, path};
use crate::{EditError, GraphDoc, Input, Loader, ModelTypes, Node, Scope, SpecSource};
use graft_types::*;
use serde_json::json;
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    rc::Rc,
    sync::Arc,
};

type TypingKey = (Scope, NodeId);

/// The spec a plugin node type resolves to as the editor sees it: an installed spec (newest compatible
/// minor), or for a plugin's subgraph node (`FaceDetailer`) the spec its document's interface implies.
pub fn resolve_spec(
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
    ty: &NodeTypeRef,
) -> Option<Arc<NodeSpec>> {
    let empty = GraphDoc::new("");
    Typer::new(&empty, specs, models).spec(ty)
}

/// The spec of one node of a document, with the ports its settings and its body give it.
pub fn node_spec(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    scope: &Scope,
    id: &NodeId,
) -> Result<Arc<NodeSpec>, EditError> {
    let typer = Typer::new(doc, specs, &crate::NoModels);
    typer.node_spec(scope, id).map(|(_, spec)| spec)
}

/// `spec` with the outputs a node with these inputs has (`OutPortSpec::when`): the spec itself when that is all.
pub fn with_settings(spec: Arc<NodeSpec>, node: &Node) -> Arc<NodeSpec> {
    let set = |port: &PortName| setting(node, port);
    spec.with_settings(&set).map_or(spec, Arc::new)
}

fn setting<'n>(node: &'n Node, port: &PortName) -> Setting<'n> {
    match node.inputs.get(port) {
        None => Setting::Unset,
        Some(Input::Const { value }) => Setting::Value(value),
        Some(Input::Link { .. }) => Setting::Linked,
    }
}

/// An output its node declares and does not give with the settings it has now.
pub(crate) struct HiddenOutput {
    /// "mode is split or both".
    pub setting: String,
    /// The edit that brings the output back.
    pub bring: crate::EditOp,
}

/// Types one document snapshot. Results are cached, so build a new `Typer` after every change.
pub(crate) struct Typer<'a> {
    pub doc: &'a GraphDoc,
    specs: &'a dyn SpecSource,
    models: &'a dyn ModelTypes,
    spec_cache: RefCell<HashMap<NodeTypeRef, Option<Arc<NodeSpec>>>>,
    typings: RefCell<HashMap<TypingKey, Option<Rc<NodeTyping>>>>,
    active: RefCell<Vec<TypingKey>>,
    /// Whether plugin subgraph nodes resolve (off while typing such a document's own outputs).
    plugin_docs: bool,
}

impl<'a> Typer<'a> {
    pub fn new(doc: &'a GraphDoc, specs: &'a dyn SpecSource, models: &'a dyn ModelTypes) -> Self {
        Self {
            doc,
            specs,
            models,
            spec_cache: RefCell::default(),
            typings: RefCell::default(),
            active: RefCell::default(),
            plugin_docs: true,
        }
    }

    pub fn specs(&self) -> &'a dyn SpecSource {
        self.specs
    }

    pub fn models(&self) -> &'a dyn ModelTypes {
        self.models
    }

    /// The spec a node type resolves to: exact version, else the newest installed minor of the same
    /// major, or the synthesized spec of a local subgraph call or of a plugin's subgraph node (its
    /// document's interface). Flow nodes get their per-instance ports from [`Self::instance_spec`].
    pub fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        if let Some(hit) = self.spec_cache.borrow().get(ty) {
            return hit.clone();
        }
        let found = match ty {
            NodeTypeRef::Subgraph(id) => self
                .doc
                .subgraphs
                .get(id)
                .map(|sg| Arc::new(call_spec(self.doc, id, sg, &|ty| self.spec(ty)))),
            NodeTypeRef::Plugin {
                plugin,
                version,
                name,
            } => self
                .specs
                .spec(ty)
                .or_else(|| {
                    let compatible = |s: &&Arc<NodeSpec>| {
                        s.version.major == version.major && s.version.minor >= version.minor
                    };
                    let all = self.specs.versions(plugin, name);
                    all.iter()
                        .filter(compatible)
                        .max_by_key(|s| s.version.minor)
                        .cloned()
                })
                .or_else(|| {
                    let pdoc = self.specs.subgraph_node(ty).filter(|_| self.plugin_docs)?;
                    let declared = self.specs.subgraph_versions(plugin, name).into_iter();
                    let declared = declared
                        .filter(|s| {
                            s.version.major == version.major && s.version.minor >= version.minor
                        })
                        .max_by_key(|s| s.version.minor);
                    let mut spec = self.subgraph_node_spec(name, *version, &pdoc);
                    if let Some(s) = declared {
                        spec.version = s.version;
                        spec.aliases = s.aliases;
                        spec.migrations = s.migrations;
                    }
                    Some(Arc::new(spec))
                }),
        };
        self.spec_cache
            .borrow_mut()
            .insert(ty.clone(), found.clone());
        found
    }

    pub(crate) fn node_spec(
        &self,
        scope: &Scope,
        id: &NodeId,
    ) -> Result<(&'a Node, Arc<NodeSpec>), EditError> {
        let node = self
            .doc
            .node(scope, id)
            .ok_or_else(|| EditError::UnknownNode {
                scope: scope.clone(),
                id: id.clone(),
            })?;
        let spec = self
            .instance_spec(node)
            .ok_or_else(|| EditError::UnknownNodeType {
                ty: node.ty.clone(),
            })?;
        Ok((node, spec))
    }

    /// The spec of one node instance: a flow node (`ports_from`) has the ports its body subgraphs imply
    /// (`flow_ports`, as the compiler types it); a body that does not fit keeps the bare spec, and
    /// validation reports it as `flow.interface`. An output that depends on a choice is there only with it.
    pub fn instance_spec(&self, node: &Node) -> Option<Arc<NodeSpec>> {
        Some(with_settings(self.declared_spec(node)?, node))
    }

    /// [`Self::instance_spec`] with every output, also those the node's settings keep away: for names, which hold with
    /// any setting.
    pub(crate) fn declared_spec(&self, node: &Node) -> Option<Arc<NodeSpec>> {
        let spec = self.spec(&node.ty)?;
        if spec.ports_from.is_none() {
            return Some(spec);
        }
        Some(flow_ports(&spec, &node.props, &self.doc.subgraphs).map_or(spec, Arc::new))
    }

    /// The output `from` names when its node declares it and its settings keep it away.
    pub(crate) fn hidden_output(&self, scope: &Scope, from: &OutPortRef) -> Option<HiddenOutput> {
        let node = self.doc.node(scope, &from.node)?;
        let spec = self.declared_spec(node)?;
        let output = spec.outputs.iter().find(|o| o.name == from.port)?;
        let missing = spec.missing_setting(output, &|port| setting(node, port))?;
        Some(HiddenOutput {
            setting: NodeSpec::setting_words(missing),
            bring: crate::EditOp::SetInput {
                scope: scope.clone(),
                to: InPortRef {
                    node: from.node.clone(),
                    port: missing.0.clone(),
                },
                value: json!(missing.1.first()?),
            },
        })
    }

    /// Why nothing can be read from `from`, an output that is not there.
    pub(crate) fn no_output(&self, scope: &Scope, from: &OutPortRef) -> EditError {
        match self.hidden_output(scope, from) {
            Some(hidden) => EditError::HiddenOutput {
                node: from.node.clone(),
                port: from.port.clone(),
                setting: hidden.setting,
            },
            None => EditError::UnknownPort {
                node: from.node.clone(),
                port: from.port.clone(),
            },
        }
    }

    /// A plugin's subgraph node (`FaceDetailer`): the document's interface inputs are its inputs, its
    /// interface outputs typed by what they read inside the document.
    fn subgraph_node_spec(&self, name: &str, version: NodeVersion, pdoc: &GraphDoc) -> NodeSpec {
        let mut inner = Typer::new(pdoc, self.specs, self.models);
        inner.plugin_docs = false;
        let outputs: Vec<_> = pdoc
            .interface
            .outputs
            .iter()
            .filter_map(|o| {
                let ty = inner
                    .output_type(&Scope::Root, &o.from)
                    .map(TypeExpr::Concrete)
                    .or_else(|| {
                        let (_, s) = inner.node_spec(&Scope::Root, &o.from.node).ok()?;
                        s.outputs
                            .iter()
                            .find(|p| p.name == o.from.port)
                            .map(|p| p.ty.clone())
                    })?;
                Some(json!({"name": o.name, "ty": ty, "label": o.label, "aliases": o.aliases}))
            })
            .collect();
        // An input without a default is optional when every inner port it binds may stay unset
        // (`FaceDetailer.sam`, `negative`), or when it binds none: the compiler then leaves those ports out.
        let inputs: Vec<PortSpec> = pdoc
            .interface
            .inputs
            .iter()
            .map(|i| {
                let mut p = port(&i.port, i.port.ty.clone());
                let may_stay_unset = |b: &InPortRef| {
                    inner
                        .node_spec(&Scope::Root, &b.node)
                        .ok()
                        .and_then(|(_, s)| {
                            s.input_port(&b.port)
                                .map(|ps| ps.optional || ps.default.is_some())
                        })
                };
                if i.port.default.is_none()
                    && i.bind.iter().all(|b| may_stay_unset(b) == Some(true))
                {
                    p.optional = true;
                }
                p
            })
            .collect();
        let title = if pdoc.meta.title.is_empty() {
            name.to_owned()
        } else {
            pdoc.meta.title.clone()
        };
        // The document's meta places the node in the Add Node tree like a manifest node: `category` (a path),
        // `category_labels` (path or segment to display label); its tags are the search keywords.
        let category = pdoc
            .meta
            .extra
            .get("category")
            .and_then(|v| v.as_str())
            .filter(|c| !c.trim().is_empty())
            .unwrap_or("subgraph");
        let labels = pdoc
            .meta
            .extra
            .get("category_labels")
            .filter(|v| v.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));
        serde_json::from_value(json!({"id": name, "version": version, "title": title, "category": category, "description": pdoc.meta.description,
                                      "keywords": pdoc.meta.tags, "category_labels": labels,
                                      "inputs": inputs, "outputs": outputs, "implementations": []}))
        .expect("a subgraph node interface is always a valid node spec")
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
    fn type_instance(
        &self,
        scope: &Scope,
        id: &NodeId,
        skip: Option<&PortName>,
    ) -> Option<NodeTyping> {
        let node = self.doc.node(scope, id)?;
        let spec = self.instance_spec(node)?;
        if crate::named::kind(&node.ty) == Some(crate::named::NamedKind::Get) {
            return Some(self.type_get(scope, id, &spec));
        }
        let (mut links, mut consts) = (BTreeMap::new(), BTreeMap::new());
        for (port, input) in &node.inputs {
            match (input, skip == Some(port)) {
                (Input::Link { from }, false) => {
                    if let Some(t) = self.output_type(scope, from) {
                        links.insert(port.clone(), t);
                    }
                }
                (Input::Const { value }, _) if !value.is_null() => {
                    consts.insert(port.clone(), value.clone());
                }
                _ => {}
            }
        }
        Some(type_node_consts(
            &spec,
            &links,
            &consts,
            &self.bound_archs(scope, id, &spec, node),
        ))
    }

    /// A Get carries the type of the value its Set holds (unbound without exactly one Set of its name).
    fn type_get(&self, scope: &Scope, id: &NodeId, spec: &NodeSpec) -> NodeTyping {
        let mut typing =
            type_node_consts(spec, &BTreeMap::new(), &BTreeMap::new(), &BTreeMap::new());
        let value = PortName::new(crate::named::VALUE);
        let held = self
            .doc
            .scope_nodes(scope)
            .and_then(|nodes| crate::named::ScopeWires::of(nodes).set_of(id).cloned())
            .and_then(|set| self.typing(scope, &set))
            .and_then(|t| {
                t.inputs
                    .iter()
                    .find(|(p, _)| *p == value)
                    .and_then(|(_, t)| t.clone())
            });
        if let Some(ty) = held {
            for tp in &spec.type_params {
                typing.bindings.types.insert(tp.name.clone(), ty.clone());
            }
            for (p, t) in typing.outputs.iter_mut() {
                if *p == value {
                    *t = Some(ty.clone());
                }
            }
        }
        typing
    }

    /// The type an output port carries, `None` while it depends on an unbound variable.
    pub(crate) fn output_type(&self, scope: &Scope, from: &OutPortRef) -> Option<Type> {
        if from.node.is_subgraph_inputs() {
            let Scope::Subgraph(sg) = scope else {
                return None;
            };
            let port = self
                .doc
                .subgraphs
                .get(sg)?
                .inputs
                .iter()
                .find(|p| p.name == from.port)?;
            return port.ty.concrete().cloned();
        }
        self.typing(scope, &from.node)?
            .outputs
            .iter()
            .find(|(n, _)| n == &from.port)?
            .1
            .clone()
    }

    /// Arch variables fixed by `TypeParam.bind` rules from this node's constants.
    pub(crate) fn bound_archs(
        &self,
        scope: &Scope,
        id: &NodeId,
        spec: &NodeSpec,
        node: &Node,
    ) -> BTreeMap<VarName, ArchId> {
        let constant = |port: &PortName| match node.inputs.get(port) {
            Some(Input::Const { value }) => Some(value.clone()),
            Some(Input::Link { .. }) => None,
            None => spec
                .inputs
                .iter()
                .find(|p| &p.name == port)
                .and_then(|p| p.default.clone()),
        };
        let of_file = |tp: &TypeParam, port: &PortName| {
            let model = serde_json::from_value::<ModelRef>(constant(port)?).ok()?;
            let text = |p: &PortName| constant(p)?.as_str().map(str::to_owned);
            let loader = Loader::new(&node.ty, spec, tp, port, text);
            self.models.arch_for(&model, &loader)
        };
        let mut bound = BTreeMap::new();
        for tp in &spec.type_params {
            let arch = match &tp.bind {
                Some(BindRule::FromInput(port)) => constant(port)
                    .and_then(|v| v.as_str().filter(|s| ArchId::is_valid(s)).map(ArchId::new)),
                Some(BindRule::FromModelFile(port)) => of_file(tp, port),
                Some(BindRule::FromInputOrModelFile { .. }) if self.is_auto_family(spec, node) => {
                    self.encoder_family(scope, id, node, spec)
                }
                Some(BindRule::FromInputOrModelFile { input, file }) => constant(input)
                    .and_then(|v| {
                        v.as_str()
                            .filter(|s| *s != BindRule::AUTO && ArchId::is_valid(s))
                            .map(ArchId::new)
                    })
                    .or_else(|| of_file(tp, file)),
                None => None,
            };
            if let Some(a) = arch {
                bound.insert(tp.name.clone(), a);
            }
        }
        bound
    }

    /// [`Self::can_connect`] for a subgraph's own output (`$out:image`): the socket exists, the source
    /// exists and its value fits the socket's type as it is (a list does not become one item here).
    fn can_give_back(
        &self,
        scope: &Scope,
        from: &OutPortRef,
        to: &InPortRef,
    ) -> Result<Connectable, EditError> {
        let unknown = |node: &NodeId, port: &PortName| EditError::UnknownPort {
            node: node.clone(),
            port: port.clone(),
        };
        let sg = match scope {
            Scope::Subgraph(id) => self.doc.subgraphs.get(id),
            Scope::Root => None,
        }
        .ok_or_else(|| unknown(&to.node, &to.port))?;
        let socket = sg
            .outputs
            .iter()
            .find(|o| o.name == to.port)
            .ok_or_else(|| unknown(&to.node, &to.port))?;
        let exists = if from.node.is_subgraph_inputs() {
            sg.inputs.iter().any(|p| p.name == from.port)
        } else {
            let (_, spec) = self.node_spec(scope, &from.node)?;
            spec.outputs.iter().any(|o| o.name == from.port)
        };
        if !exists {
            return Err(self.no_output(scope, from));
        }
        let Some(src) = self.output_type(scope, from) else {
            return Ok(Connectable::Exact);
        };
        Ok(match connectable(&src, &socket.ty, &Bindings::default()) {
            Connectable::Maps => Connectable::No(Mismatch::Kind {
                expected: socket.ty.to_string(),
                found: src.to_string(),
            }),
            c => c,
        })
    }

    /// What `from` → `to` would do: the one answer behind wire snapping and `Connect`.
    /// Errors name a missing node or port, a const-only port or a cycle.
    pub fn can_connect(
        &self,
        scope: &Scope,
        from: &OutPortRef,
        to: &InPortRef,
    ) -> Result<Connectable, EditError> {
        if to.node.is_subgraph_outputs() {
            return self.can_give_back(scope, from, to);
        }
        let (_, to_spec) = self.node_spec(scope, &to.node)?;
        let unknown_port = |node: &NodeId, port: &PortName| EditError::UnknownPort {
            node: node.clone(),
            port: port.clone(),
        };
        let port = to_spec
            .input_port(&to.port)
            .ok_or_else(|| unknown_port(&to.node, &to.port))?;
        if port.const_only {
            return Err(EditError::ConstOnly { to: to.clone() });
        }
        if from.node.is_subgraph_inputs() {
            let Scope::Subgraph(sg) = scope else {
                return Err(unknown_port(&from.node, &from.port));
            };
            if !self
                .doc
                .subgraphs
                .get(sg)
                .is_some_and(|s| s.inputs.iter().any(|p| p.name == from.port))
            {
                return Err(unknown_port(&from.node, &from.port));
            }
        } else {
            let (_, from_spec) = self.node_spec(scope, &from.node)?;
            if !from_spec.outputs.iter().any(|o| o.name == from.port) {
                return Err(self.no_output(scope, from));
            }
            if from.node == to.node {
                return Err(EditError::Cycle {
                    path: vec![to.node.clone()],
                });
            }
            if let Some(p) = path(&adjacency(self.doc, scope), &to.node, &from.node) {
                return Err(EditError::Cycle { path: p });
            }
        }
        // A source that is still unresolved cannot be judged; validation re-checks the link later.
        let Some(src) = self.output_type(scope, from) else {
            return Ok(Connectable::Exact);
        };
        let env = self
            .type_instance(scope, &to.node, Some(&to.port))
            .map(|t| t.bindings)
            .unwrap_or_default();
        Ok(connectable(&src, &port.ty, &env))
    }
}
