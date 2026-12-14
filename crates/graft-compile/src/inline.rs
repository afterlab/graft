//! Steps 1–2: resolve every node type (exact version, else the newest compatible minor, else a
//! plugin's subgraph node) and inline subgraph calls (`@sub/…` and subgraph-implemented plugin nodes)
//! with scoped paths (`n_call/n_inner`). Flow nodes stay single nodes with their derived ports.

use crate::diags::Diags;
use crate::flat::{Deferred, DocRef, FIn, FNode, Flat, FlowInfo, Origin, join};
use crate::{Ctx, NodePath};
use graft_graph::{
    GraphDoc, Input, InterfacePort, NodeMode, Scope, Severity, SpecSource, Subgraph, flow_ports,
};
use graft_types::*;
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

/// What a document node resolved to.
enum Resolved {
    Spec(PluginName, Arc<NodeSpec>),
    Local(SubgraphId),
    Plugin(Arc<GraphDoc>),
    Unknown,
}

/// What a scope's node id stands for after inlining.
enum Entry {
    Node(usize),
    Call(BTreeMap<PortName, FIn>),
}

/// The newest installed spec compatible with a reference: exact, else same major and the highest
/// minor at or above the requested one.
pub(crate) fn resolve_spec(specs: &dyn SpecSource, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
    let NodeTypeRef::Plugin {
        plugin,
        version,
        name,
    } = ty
    else {
        return None;
    };
    let newest = specs
        .versions(plugin, name)
        .into_iter()
        .filter(|s| s.version.major == version.major && s.version.minor >= version.minor)
        .max_by_key(|s| s.version.minor);
    newest.or_else(|| specs.spec(ty))
}

struct Inliner<'c, 'a> {
    cx: &'c Ctx<'a>,
    flat: Flat,
    /// Scopes being inlined, to refuse recursion.
    stack: Vec<String>,
}

/// The root scope of the (overridden) user document. Its diagnostics wait in `Flat::deferred` until
/// pruning knows which nodes a target needs.
pub(crate) fn root(cx: &Ctx<'_>) -> Flat {
    let mut inl = Inliner {
        cx,
        flat: Flat::default(),
        stack: Vec::new(),
    };
    let doc = DocRef::User;
    let entries = inl.scope(
        &doc,
        &Scope::Root,
        "",
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    );
    let outputs = cx
        .doc
        .interface
        .outputs
        .iter()
        .filter_map(|o| Some((o.name.clone(), read(&entries, &BTreeMap::new(), &o.from)?)))
        .collect();
    inl.flat.outputs = outputs;
    inl.flat
}

/// A flow node's body subgraph `sg`, its inputs as region parameters.
pub(crate) fn body(cx: &Ctx<'_>, info: &FlowInfo, sg: &SubgraphId, path: &str) -> Flat {
    let mut inl = Inliner {
        cx,
        flat: Flat::default(),
        stack: Vec::new(),
    };
    let doc = info.doc.clone();
    let owned = inl.doc(&doc);
    let Some(sub) = owned.subgraphs.get(sg) else {
        return inl.flat;
    };
    let params: BTreeMap<PortName, FIn> = sub
        .inputs
        .iter()
        .map(|p| (p.name.clone(), FIn::Param(p.name.clone())))
        .collect();
    // Inside a Map body an `over` parameter is one element: the body declares the element type.
    inl.flat.params = sub
        .inputs
        .iter()
        .filter_map(|p| Some((p.name.clone(), p.ty.concrete()?.clone())))
        .collect();
    let entries = inl.scope(
        &doc,
        &Scope::Subgraph(sg.clone()),
        path,
        &params,
        &BTreeMap::new(),
        info.inherited.as_ref(),
    );
    inl.flat.outputs = sub
        .outputs
        .iter()
        .filter_map(|o| Some((o.name.clone(), read(&entries, &params, &o.from)?)))
        .collect();
    inl.flat
}

/// What `from` reads inside an inlined scope.
fn read(
    entries: &BTreeMap<NodeId, Entry>,
    params: &BTreeMap<PortName, FIn>,
    from: &OutPortRef,
) -> Option<FIn> {
    if from.node.is_subgraph_inputs() {
        return params.get(&from.port).cloned();
    }
    match entries.get(&from.node)? {
        Entry::Node(i) => Some(FIn::Link(*i, from.port.clone())),
        Entry::Call(outs) => outs.get(&from.port).cloned(),
    }
}

impl Inliner<'_, '_> {
    /// A diagnostic held until pruning (`prune::report_needed`). `failed` is set for a node that could
    /// not be inlined: whether it counts as needed by itself.
    #[allow(clippy::too_many_arguments)]
    fn defer(
        &mut self,
        severity: Severity,
        code: &str,
        message: String,
        origin: &Origin,
        path: &NodePath,
        port: Option<&PortName>,
        failed: Option<bool>,
    ) {
        let mut one = Diags::default();
        one.at(severity, code, message, origin, path, port);
        let diag = one.0.pop().expect("just pushed");
        self.flat.deferred.push(Deferred {
            path: path.clone(),
            failed,
            diag,
        });
    }

    fn doc(&self, doc: &DocRef) -> Arc<GraphDoc> {
        match doc {
            DocRef::User => self.cx.doc.clone(),
            DocRef::Plugin(d) => d.clone(),
        }
    }

    fn resolve(&self, doc: &GraphDoc, ty: &NodeTypeRef) -> Resolved {
        match ty {
            NodeTypeRef::Subgraph(id) if doc.subgraphs.contains_key(id) => {
                Resolved::Local(id.clone())
            }
            NodeTypeRef::Subgraph(_) => Resolved::Unknown,
            NodeTypeRef::Plugin { plugin, .. } => match resolve_spec(self.cx.specs, ty) {
                Some(spec) => Resolved::Spec(plugin.clone(), spec),
                None => self
                    .cx
                    .specs
                    .subgraph_node(ty)
                    .map_or(Resolved::Unknown, Resolved::Plugin),
            },
        }
    }

    /// Inlines one scope. `params` feeds `$in:<name>` links; `overrides` replaces node inputs (the
    /// interface binds of a plugin's subgraph node); `inherited` is the calling node inside plugins.
    fn scope(
        &mut self,
        doc: &DocRef,
        scope: &Scope,
        prefix: &str,
        params: &BTreeMap<PortName, FIn>,
        overrides: &BTreeMap<InPortRef, FIn>,
        inherited: Option<&Origin>,
    ) -> BTreeMap<NodeId, Entry> {
        let owned = self.doc(doc);
        let guard = format!("{}#{scope}", owned.id);
        let mut entries = BTreeMap::new();
        if self.stack.contains(&guard) {
            if let Some(o) = inherited {
                self.defer(
                    Severity::Error,
                    "graph.cycle",
                    format!("{scope} calls itself"),
                    o,
                    &NodePath(prefix.to_owned()),
                    None,
                    Some(true),
                );
            }
            return entries;
        }
        self.stack.push(guard);
        let Some(nodes) = owned.scope_nodes(scope) else {
            self.stack.pop();
            return entries;
        };
        let (order, cyclic) = scope_order(nodes);
        // Nodes that could not be inlined, so links that read them can be traced to their readers.
        let mut failed: BTreeMap<NodeId, NodePath> = BTreeMap::new();
        for id in cyclic {
            let origin = inherited.cloned().unwrap_or_else(|| Origin {
                scope: scope.clone(),
                node: id.clone(),
                exact: true,
            });
            let path = NodePath(join(prefix, id.as_str()));
            // A cycle matters to a run when it holds an output or side-effect node, or a node a target reads.
            let target = match self.resolve(&owned, &nodes[&id].ty) {
                Resolved::Spec(_, spec) => spec.output_node || spec.effect.is_some(),
                _ => true,
            };
            self.defer(
                Severity::Error,
                "graph.cycle",
                format!("{id} is part of a cycle"),
                &origin,
                &path,
                None,
                Some(target),
            );
            failed.insert(id, path);
        }
        // A non-active frame overrides the modes of the nodes it holds.
        let framed = owned.frame_modes(scope);
        for id in order {
            let reframed;
            let node = match framed.get(&id) {
                Some(&mode) => {
                    reframed = graft_graph::Node {
                        mode,
                        ..nodes[&id].clone()
                    };
                    &reframed
                }
                None => &nodes[&id],
            };
            let origin = inherited.cloned().unwrap_or_else(|| Origin {
                scope: scope.clone(),
                node: id.clone(),
                exact: true,
            });
            let path = NodePath(join(prefix, id.as_str()));
            let mut inputs = BTreeMap::new();
            for (port, input) in &node.inputs {
                let value = match input {
                    Input::Const { value } => Some(FIn::Const(value.clone())),
                    Input::Link { from } => {
                        if let Some(source) = failed.get(&from.node) {
                            self.flat.dangling.push((path.clone(), source.clone()));
                        }
                        read(&entries, params, from)
                    }
                };
                inputs.extend(value.map(|v| (port.clone(), v)));
            }
            for (to, v) in overrides.iter().filter(|(to, _)| to.node == id) {
                inputs.insert(to.port.clone(), v.clone());
            }
            let entry = match self.resolve(&owned, &node.ty) {
                Resolved::Unknown => {
                    // Its type is unknown, so it may be an output node: needed unless nothing reads it.
                    let read = nodes.values().any(|n| {
                        n.inputs
                            .values()
                            .any(|i| matches!(i, Input::Link { from } if from.node == id))
                    });
                    self.defer(
                        Severity::Error,
                        "node.unknown",
                        format!("node type {} is not installed", node.ty),
                        &origin,
                        &path,
                        None,
                        Some(!read),
                    );
                    failed.insert(id.clone(), path);
                    continue;
                }
                Resolved::Spec(plugin, spec) => self.node(
                    doc,
                    &owned,
                    node,
                    plugin,
                    spec,
                    inputs,
                    path.clone(),
                    origin,
                    inherited,
                ),
                Resolved::Local(sg) => {
                    let sub = &owned.subgraphs[&sg];
                    self.call(doc, node, sub, &sg, inputs, path.clone(), origin, inherited)
                }
                Resolved::Plugin(pdoc) => {
                    self.plugin_call(node, pdoc, inputs, path.clone(), origin)
                }
            };
            match entry {
                Some(e) => {
                    entries.insert(id.clone(), e);
                }
                None => {
                    failed.insert(id.clone(), path);
                }
            }
        }
        self.stack.pop();
        entries
    }

    #[allow(clippy::too_many_arguments)]
    fn node(
        &mut self,
        doc: &DocRef,
        owned: &GraphDoc,
        node: &graft_graph::Node,
        plugin: PluginName,
        spec: Arc<NodeSpec>,
        inputs: BTreeMap<PortName, FIn>,
        path: NodePath,
        origin: Origin,
        inherited: Option<&Origin>,
    ) -> Option<Entry> {
        let mut spec = spec;
        let mut flow = None;
        if spec.ports_from.is_some() {
            match flow_ports(&spec, &node.props, &owned.subgraphs) {
                Ok(derived) => spec = Arc::new(derived),
                Err(why) => {
                    let target = spec.output_node || spec.effect.is_some();
                    self.defer(
                        Severity::Error,
                        "flow.interface",
                        format!("{} {why}", spec.title),
                        &origin,
                        &path,
                        None,
                        Some(target),
                    );
                    return None;
                }
            }
            flow = Some(FlowInfo {
                doc: doc.clone(),
                inherited: inherited.cloned(),
            });
        }
        let ty = graft_graph::migrate::spec_ref(&plugin, &spec);
        self.flat.nodes.push(FNode {
            path,
            ty,
            plugin,
            spec,
            inputs,
            mode: node.mode,
            props: node.props.clone(),
            origin,
            flow,
            alive: true,
        });
        Some(Entry::Node(self.flat.nodes.len() - 1))
    }

    /// A local subgraph call: `$in:x` reads the caller's input `x` (or the interface default).
    #[allow(clippy::too_many_arguments)]
    fn call(
        &mut self,
        doc: &DocRef,
        node: &graft_graph::Node,
        sub: &Subgraph,
        sg: &SubgraphId,
        inputs: BTreeMap<PortName, FIn>,
        path: NodePath,
        origin: Origin,
        inherited: Option<&Origin>,
    ) -> Option<Entry> {
        if node.mode != NodeMode::Active {
            let outs: Vec<(PortName, TypeExpr)> = sub
                .outputs
                .iter()
                .map(|o| (o.name.clone(), o.ty.clone()))
                .collect();
            return self.stand_in(node, &sub.inputs, outs, inputs, path, origin);
        }
        let params = interface_values(&sub.inputs, &inputs);
        self.warn_unknown(&inputs, &sub.inputs, &origin, &path);
        let entries = self.scope(
            doc,
            &Scope::Subgraph(sg.clone()),
            &path.0,
            &params,
            &BTreeMap::new(),
            inherited,
        );
        let outs: BTreeMap<_, _> = sub
            .outputs
            .iter()
            .filter_map(|o| Some((o.name.clone(), read(&entries, &params, &o.from)?)))
            .collect();
        self.flat.calls.insert(path.0.clone(), outs.clone());
        Some(Entry::Call(outs))
    }

    /// A plugin's subgraph node: the caller's inputs override the inner inputs its interface binds.
    fn plugin_call(
        &mut self,
        node: &graft_graph::Node,
        pdoc: Arc<GraphDoc>,
        inputs: BTreeMap<PortName, FIn>,
        path: NodePath,
        origin: Origin,
    ) -> Option<Entry> {
        let ports: Vec<InterfacePort> = pdoc
            .interface
            .inputs
            .iter()
            .map(|i| i.port.clone())
            .collect();
        if node.mode != NodeMode::Active {
            let outs = pdoc
                .interface
                .outputs
                .iter()
                .filter_map(|o| Some((o.name.clone(), self.inner_out_type(&pdoc, &o.from)?)))
                .collect();
            return self.stand_in(node, &ports, outs, inputs, path, origin);
        }
        self.warn_unknown(&inputs, &ports, &origin, &path);
        let values = interface_values(&ports, &inputs);
        let mut overrides = BTreeMap::new();
        for i in &pdoc.interface.inputs {
            if let Some(v) = values.get(&i.port.name) {
                overrides.extend(i.bind.iter().map(|b| (b.clone(), v.clone())));
            }
        }
        let call = Origin {
            exact: false,
            ..origin
        };
        let entries = self.scope(
            &DocRef::Plugin(pdoc.clone()),
            &Scope::Root,
            &path.0,
            &BTreeMap::new(),
            &overrides,
            Some(&call),
        );
        let outs: BTreeMap<_, _> = pdoc
            .interface
            .outputs
            .iter()
            .filter_map(|o| Some((o.name.clone(), read(&entries, &BTreeMap::new(), &o.from)?)))
            .collect();
        self.flat.calls.insert(path.0.clone(), outs.clone());
        Some(Entry::Call(outs))
    }

    /// The declared type of an inner node's output (the interface outputs of a plugin's graph name no type).
    fn inner_out_type(&self, pdoc: &GraphDoc, from: &OutPortRef) -> Option<TypeExpr> {
        let n = pdoc.nodes.get(&from.node)?;
        let spec = resolve_spec(self.cx.specs, &n.ty)?;
        spec.outputs
            .iter()
            .find(|o| o.name == from.port)
            .map(|o| o.ty.clone())
    }

    /// A muted or bypassed call is not inlined: a stand-in node with the call's interface as ports takes
    /// its place, so modes treat it like any other node.
    fn stand_in(
        &mut self,
        node: &graft_graph::Node,
        ins: &[InterfacePort],
        outs: Vec<(PortName, TypeExpr)>,
        inputs: BTreeMap<PortName, FIn>,
        path: NodePath,
        origin: Origin,
    ) -> Option<Entry> {
        let inputs_json: Vec<_> = ins
            .iter()
            .map(|i| graft_graph::flow::port(i, i.ty.clone()))
            .collect();
        let outputs_json: Vec<_> = outs
            .iter()
            .map(|(n, t)| json!({"name": n, "ty": t}))
            .collect();
        let spec: NodeSpec = serde_json::from_value(json!({"id": node.ty.to_string(), "version": "1.0", "title": path.0,
            "category": "subgraph", "inputs": inputs_json, "outputs": outputs_json, "implementations": []}))
        .expect("a subgraph interface is always a valid node spec");
        let plugin = match &node.ty {
            NodeTypeRef::Plugin { plugin, .. } => plugin.clone(),
            NodeTypeRef::Subgraph(_) => PluginName::new(""),
        };
        let ty = node.ty.clone();
        let flow = None;
        self.flat.nodes.push(FNode {
            path,
            ty,
            plugin,
            spec: Arc::new(spec),
            inputs,
            mode: node.mode,
            props: Default::default(),
            origin,
            flow,
            alive: true,
        });
        Some(Entry::Node(self.flat.nodes.len() - 1))
    }

    fn warn_unknown(
        &mut self,
        inputs: &BTreeMap<PortName, FIn>,
        ports: &[InterfacePort],
        origin: &Origin,
        path: &NodePath,
    ) {
        for p in inputs
            .keys()
            .filter(|p| !ports.iter().any(|i| &i.name == *p))
        {
            self.defer(
                Severity::Warning,
                "port.unknown",
                format!("{path} has no input {p}"),
                origin,
                path,
                Some(p),
                None,
            );
        }
    }
}

/// The value of each interface input: the caller's, else the declared default.
fn interface_values(
    ports: &[InterfacePort],
    inputs: &BTreeMap<PortName, FIn>,
) -> BTreeMap<PortName, FIn> {
    ports
        .iter()
        .filter_map(|p| {
            let v = inputs
                .get(&p.name)
                .cloned()
                .or_else(|| p.default.clone().map(FIn::Const))?;
            Some((p.name.clone(), v))
        })
        .collect()
}

/// A scope's node ids with every link source before its consumers (id order breaks ties), and the
/// nodes on or behind a cycle, which are left out.
fn scope_order(nodes: &graft_graph::NodeMap) -> (Vec<NodeId>, Vec<NodeId>) {
    let deps: BTreeMap<&NodeId, BTreeSet<&NodeId>> = nodes
        .iter()
        .map(|(id, n)| {
            let from = n.inputs.values().filter_map(|i| match i {
                Input::Link { from }
                    if !from.node.is_subgraph_inputs() && nodes.contains_key(&from.node) =>
                {
                    Some(&from.node)
                }
                _ => None,
            });
            (id, from.collect())
        })
        .collect();
    let mut done: BTreeSet<&NodeId> = BTreeSet::new();
    let mut order = Vec::new();
    loop {
        let ready: Vec<&NodeId> = deps
            .iter()
            .filter(|(id, d)| !done.contains(*id) && d.iter().all(|x| done.contains(x)))
            .map(|(id, _)| *id)
            .collect();
        if ready.is_empty() {
            break;
        }
        for id in ready {
            done.insert(id);
            order.push(id.clone());
        }
    }
    let cyclic = nodes
        .keys()
        .filter(|id| !done.contains(id))
        .cloned()
        .collect();
    (order, cyclic)
}
