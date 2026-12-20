//! Z-Image and Krea 2 counted CFG from 0 in the alphas: 0 was one pass a step, and every number was one lower than
//! on the other models. The loaders' next major counts as every other model does. [`raise`] moves a document over:
//! the loader gets its new major and every CFG its model is sampled with gets one more, so the pictures stay the same.
//! Where one of those numbers cannot be raised (it comes over a wire from another node, or another model is sampled with
//! it too), the loader stays as it was saved, and its model goes on reading the old numbers.

use crate::named::{self, NamedKind};
use crate::sources::NoModels;
use crate::typer::Typer;
use crate::{FlowKind, GraphDoc, Input, Migrated, Scope, SpecSource};
use graft_types::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The loaders of `graft.core` whose first major counts CFG from 0.
const LOADERS: &[&str] = &["LoadZImageModel", "LoadKrea2Model"];
/// What samples a model names its scale, and the one of a second expert, so.
const SCALES: &[&str] = &["cfg", "cfg_2"];

/// The node whose subgraph document a port is in; `None` for the document itself.
type Call = Option<(Scope, NodeId)>;

/// One port of one node, in the document or inside a plugin's subgraph node of it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct At {
    call: Call,
    scope: Scope,
    node: NodeId,
    out: bool,
    port: PortName,
}

impl At {
    fn input(&self, port: &PortName) -> Self {
        let (out, port) = (false, port.clone());
        Self {
            out,
            port,
            ..self.clone()
        }
    }
}

/// A number, or list of numbers, that is raised by one: an input of a node, or what a subgraph input is when a call
/// leaves it out.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Cell {
    Input(Scope, NodeId, PortName),
    Default(SubgraphId, PortName),
}

/// What an input had and has now, for the note about its node.
type Raised = BTreeMap<Cell, (Value, Value)>;

/// The kind of value that stays the same from an input to an output of one node.
#[derive(PartialEq, Eq)]
enum Kind<'a> {
    Arch(ArchCtor),
    Var(&'a VarName),
}

fn kind(ty: &TypeExpr) -> Option<Kind<'_>> {
    fn concrete(ty: &Type) -> Option<Kind<'static>> {
        match ty {
            Type::Model(_) => Some(Kind::Arch(ArchCtor::Model)),
            Type::Conditioning(_) => Some(Kind::Arch(ArchCtor::Conditioning)),
            Type::List(of) => concrete(of),
            _ => None,
        }
    }
    match ty {
        TypeExpr::Concrete(ty) => concrete(ty),
        TypeExpr::ArchVar { ctor, .. } => {
            matches!(ctor, ArchCtor::Model | ArchCtor::Conditioning).then_some(Kind::Arch(*ctor))
        }
        TypeExpr::Var(name) => Some(Kind::Var(name)),
        TypeExpr::List(of) => kind(of),
    }
}

fn is_model(ty: &TypeExpr) -> bool {
    kind(ty) == Some(Kind::Arch(ArchCtor::Model))
}

fn is(ty: &NodeTypeRef, plugin: &str, name: &str) -> bool {
    matches!(ty, NodeTypeRef::Plugin { plugin: p, name: n, .. } if p.as_str() == plugin && n == name)
}

/// One more, for a number, each number of a list, or a text of numbers with commas between them. `None` for anything
/// else, and for a scale above `max`.
fn one_more(value: &Value, text: bool, max: f64) -> Option<Value> {
    // 3.3 + 1 is 4.3, whatever the last bits of the sum say.
    let more = |v: f64| Some((v * 1e9 + 1e9).round() / 1e9).filter(|v| *v <= max);
    match value {
        // -1, the second expert's unless set: the scale of the first.
        Value::Number(n) if !text && n.as_f64()? < 0.0 => Some(value.clone()),
        Value::Number(n) if !text => match n.as_i64() {
            Some(n) => more(n as f64).map(|_| json!(n + 1)),
            None => more(n.as_f64()?).map(|v| json!(v)),
        },
        Value::Array(all) if !text => {
            let all = all.iter().map(|v| one_more(v, false, max));
            all.collect::<Option<Vec<_>>>().map(Value::Array)
        }
        Value::String(s) if text => {
            let all = s
                .split([',', '\n'])
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let all: Vec<String> = all
                .map(|s| Some(more(s.parse().ok()?)?.to_string()))
                .collect::<Option<_>>()?;
            (!all.is_empty()).then(|| json!(all.join(", ")))
        }
        _ => None,
    }
}

/// How the values of a document and of the subgraph nodes in it go from port to port.
struct Wires<'a> {
    doc: &'a GraphDoc,
    specs: &'a dyn SpecSource,
    /// The documents of the subgraph nodes of plugins, by the node.
    inside: BTreeMap<(Scope, NodeId), Arc<GraphDoc>>,
    spec: BTreeMap<(Call, Scope, NodeId), Option<Arc<NodeSpec>>>,
    /// Each port, and the ports its value comes from.
    from: BTreeMap<At, BTreeSet<At>>,
    to: BTreeMap<At, BTreeSet<At>>,
}

impl<'a> Wires<'a> {
    fn of(doc: &'a GraphDoc, specs: &'a dyn SpecSource) -> Self {
        let mut wires = Self {
            doc,
            specs,
            inside: BTreeMap::new(),
            spec: BTreeMap::new(),
            from: BTreeMap::new(),
            to: BTreeMap::new(),
        };
        wires.add(doc, None);
        for (call, inner) in wires.inside.clone() {
            wires.add(&inner, Some(call));
        }
        wires
    }

    fn wire(&mut self, from: At, to: At) {
        self.to.entry(from.clone()).or_default().insert(to.clone());
        self.from.entry(to).or_default().insert(from);
    }

    fn document(&self, call: &Call) -> &GraphDoc {
        match call {
            Some(call) => &self.inside[call],
            None => self.doc,
        }
    }

    fn add(&mut self, doc: &GraphDoc, call: Call) {
        let typer = Typer::new(doc, self.specs, &NoModels);
        let at = |scope: &Scope, node: &NodeId, out: bool, port: &PortName| At {
            call: call.clone(),
            scope: scope.clone(),
            node: node.clone(),
            out,
            port: port.clone(),
        };
        let (inputs, outputs) = (
            NodeId::new(NodeId::SUBGRAPH_INPUTS),
            NodeId::new(NodeId::SUBGRAPH_OUTPUTS),
        );
        for (id, sg) in &doc.subgraphs {
            let scope = Scope::Subgraph(id.clone());
            for o in &sg.outputs {
                if let Some(from) = &o.from {
                    let from = at(&scope, &from.node, true, &from.port);
                    self.wire(from, at(&scope, &outputs, false, &o.name));
                }
            }
        }
        if call.is_none() {
            for o in &doc.interface.outputs {
                let from = at(&Scope::Root, &o.from.node, true, &o.from.port);
                self.wire(from, at(&Scope::Root, &outputs, false, &o.name));
            }
        }
        for (to, from) in doc.scopes().flat_map(|s| {
            let links: Vec<_> = doc.links(&s).collect();
            links
                .into_iter()
                .map(move |(to, from)| ((s.clone(), to), from))
        }) {
            let (scope, to) = to;
            let from = at(&scope, &from.node, true, &from.port);
            self.wire(from, at(&scope, &to.node, false, &to.port));
        }
        for scope in doc.scopes() {
            let Some(nodes) = doc.scope_nodes(&scope) else {
                continue;
            };
            let names = named::ScopeWires::of(nodes);
            let value = PortName::new(named::VALUE);
            for (id, node) in nodes.iter() {
                let spec = typer.instance_spec(node);
                let key = (call.clone(), scope.clone(), id.clone());
                self.spec.insert(key, spec.clone());
                let mut bodies = Vec::new();
                match &node.ty {
                    NodeTypeRef::Subgraph(sg) => bodies.push(sg.clone()),
                    ty => {
                        let props = FlowKind::of_type(ty).map(FlowKind::body_props);
                        for prop in props.into_iter().flatten() {
                            let body = node.props.get(*prop).and_then(Value::as_str);
                            bodies.extend(body.map(SubgraphId::new));
                        }
                    }
                }
                for body in &bodies {
                    let Some(sg) = doc.subgraphs.get(body) else {
                        continue;
                    };
                    let inner = Scope::Subgraph(body.clone());
                    for p in &sg.inputs {
                        let to = at(&inner, &inputs, true, &p.name);
                        self.wire(at(&scope, id, false, &p.name), to);
                    }
                    for o in &sg.outputs {
                        let from = at(&inner, &outputs, false, &o.name);
                        self.wire(from, at(&scope, id, true, &o.name));
                        // What a Loop carries goes back in for the next round.
                        if FlowKind::of_type(&node.ty) == Some(FlowKind::Loop)
                            && sg.inputs.iter().any(|p| p.name == o.name)
                        {
                            let from = at(&inner, &outputs, false, &o.name);
                            self.wire(from, at(&inner, &inputs, true, &o.name));
                        }
                    }
                }
                if !bodies.is_empty() {
                    continue;
                }
                if named::kind(&node.ty) == Some(NamedKind::Get) {
                    if let Some(set) = names.set_of(id) {
                        let set = at(&scope, set, false, &value);
                        self.wire(set, at(&scope, id, true, &value));
                    }
                    continue;
                }
                let pdoc = self.specs.subgraph_node(&node.ty);
                if let Some(pdoc) = pdoc.filter(|_| call.is_none()) {
                    let inner = |r: &NodeId, out: bool, port: &PortName| At {
                        call: Some((scope.clone(), id.clone())),
                        ..at(&Scope::Root, r, out, port)
                    };
                    for i in &pdoc.interface.inputs {
                        for b in &i.bind {
                            let to = inner(&b.node, false, &b.port);
                            self.wire(at(&scope, id, false, &i.port.name), to);
                        }
                    }
                    for o in &pdoc.interface.outputs {
                        let from = inner(&o.from.node, true, &o.from.port);
                        self.wire(from, at(&scope, id, true, &o.name));
                    }
                    self.inside.insert((scope.clone(), id.clone()), pdoc);
                    continue;
                }
                let Some(spec) = spec else { continue };
                for port in node.inputs.keys() {
                    let Some(of) = spec.input_port(port).and_then(|p| kind(&p.ty)) else {
                        continue;
                    };
                    for o in spec
                        .outputs
                        .iter()
                        .filter(|o| kind(&o.ty).as_ref() == Some(&of))
                    {
                        let to = at(&scope, id, true, &o.name);
                        self.wire(at(&scope, id, false, port), to);
                    }
                }
            }
        }
    }

    fn ty(&self, at: &At) -> Option<&NodeTypeRef> {
        Some(&self.document(&at.call).node(&at.scope, &at.node)?.ty)
    }

    fn spec(&self, at: &At) -> Option<&NodeSpec> {
        let key = (at.call.clone(), at.scope.clone(), at.node.clone());
        self.spec.get(&key)?.as_deref()
    }

    /// Every port the model at `start` gets to, and every port of the models used together with it there.
    fn joined(&self, start: At) -> BTreeSet<At> {
        let mut seen = BTreeSet::from([start.clone()]);
        let mut next = vec![start];
        while let Some(at) = next.pop() {
            let near = [&self.from, &self.to]
                .into_iter()
                .filter_map(|w| w.get(&at));
            let mut near: Vec<At> = near.flatten().cloned().collect();
            if !at.out && !self.calls(&at) {
                let spec = self.spec(&at).map(|s| s.inputs.iter());
                let models = spec.into_iter().flatten().filter(|p| is_model(&p.ty));
                near.extend(
                    models
                        .map(|p| at.input(&p.name))
                        .filter(|i| self.from.contains_key(i)),
                );
            }
            next.extend(near.into_iter().filter(|n| seen.insert(n.clone())));
        }
        seen
    }

    /// Whether a prompt of this node went through Perp-Neg, which always used the common scale.
    fn has_perp_neg(&self, consumer: &At, spec: &NodeSpec) -> bool {
        let prompt = |p: &&PortSpec| kind(&p.ty) == Some(Kind::Arch(ArchCtor::Conditioning));
        let mut next: Vec<At> = spec
            .inputs
            .iter()
            .filter(prompt)
            .map(|p| consumer.input(&p.name))
            .collect();
        let mut seen: BTreeSet<At> = next.iter().cloned().collect();
        while let Some(at) = next.pop() {
            if self
                .ty(&at)
                .is_some_and(|ty| is(ty, "graft.core", "PerpNegGuidance"))
            {
                return true;
            }
            let from = self.from.get(&at).into_iter().flatten();
            next.extend(from.filter(|n| seen.insert((*n).clone())).cloned());
        }
        false
    }

    /// The scales the models joined with one old loader are sampled with; `None` when the old numbers have to stay.
    fn scales(&self, ports: &BTreeSet<At>) -> Option<Vec<At>> {
        let mut scales = BTreeSet::new();
        for at in ports {
            if at.node.is_subgraph_inputs() {
                continue;
            }
            if at.node.is_subgraph_outputs() {
                if at.scope.is_root() {
                    return None; // given to whoever runs this workflow
                }
                continue;
            }
            let spec = self.spec(at)?;
            let ty = self.ty(at)?;
            if is(ty, "graft.core", "MahiroGuidance") {
                return None; // it reads the number itself
            }
            if at.out
                && !self.from.contains_key(at)
                && (at.call.is_some() || !counts_cfg_from_0(ty))
            {
                return None; // another model
            }
            let model = || spec.input_port(&at.port).is_some_and(|p| is_model(&p.ty));
            if at.out || self.calls(at) || !model() {
                continue;
            }
            let own = SCALES.iter().map(|s| PortName::new(*s));
            let own: Vec<At> = own
                .filter(|s| spec.inputs.iter().any(|p| p.name == *s))
                .map(|s| at.input(&s))
                .collect();
            if !own.is_empty() && self.has_perp_neg(at, spec) {
                return None;
            }
            scales.extend(own);
        }
        Some(scales.into_iter().collect())
    }

    /// Whether the node runs a subgraph: what samples is inside.
    fn calls(&self, at: &At) -> bool {
        let of = |ty: &NodeTypeRef| {
            matches!(ty, NodeTypeRef::Subgraph(_)) || FlowKind::of_type(ty).is_some()
        };
        let call = (at.scope.clone(), at.node.clone());
        self.ty(at).is_some_and(of) || (at.call.is_none() && self.inside.contains_key(&call))
    }
}

/// Whether this is a loader whose model counts CFG from 0: the first major of those of Z-Image and Krea 2.
pub fn counts_cfg_from_0(ty: &NodeTypeRef) -> bool {
    matches!(ty, NodeTypeRef::Plugin { plugin, name, version }
        if plugin.as_str() == "graft.core" && version.major == 1 && LOADERS.contains(&name.as_str()))
}

/// Where the scales of some models come from.
#[derive(Default)]
struct Origins {
    cells: Raised,
    /// The ports followed so far.
    followed: BTreeSet<At>,
    /// Ports that give a raised number, whether or not it was followed from there.
    given: BTreeSet<At>,
}

impl Origins {
    /// Follows `at`, an input that gives a scale, to the numbers behind it; `None` when one cannot be raised.
    fn follow(
        &mut self,
        wires: &Wires<'_>,
        at: &At,
        unset: Option<&Value>,
        text: bool,
        max: f64,
    ) -> Option<()> {
        if !self.followed.insert(at.clone()) {
            return Some(());
        }
        let doc = wires.document(&at.call);
        // A field of a plugin's subgraph node: the node has the value.
        if let Some(call) = at.call.as_ref().filter(|_| at.scope.is_root()) {
            let this = InPortRef {
                node: at.node.clone(),
                port: at.port.clone(),
            };
            let field = doc.interface.inputs.iter().find(|i| i.bind.contains(&this));
            if let Some(field) = field {
                let mut outer = at.input(&field.port.name);
                (outer.call, outer.scope, outer.node) = (None, call.0.clone(), call.1.clone());
                self.given.insert(outer.clone());
                let own = doc.node(&at.scope, &at.node)?.inputs.get(&at.port);
                let own = match own {
                    Some(Input::Const { value }) => Some(value),
                    _ => unset,
                };
                let unset = field.port.default.as_ref().or(own);
                return self.follow(wires, &outer, unset, text, max);
            }
        }
        let value = match doc.node(&at.scope, &at.node)?.inputs.get(&at.port) {
            Some(Input::Link { from }) => {
                let from = At {
                    node: from.node.clone(),
                    port: from.port.clone(),
                    out: true,
                    ..at.clone()
                };
                return self.source(wires, &from, text, max);
            }
            Some(Input::Const { value }) if !value.is_null() => value,
            _ => unset?,
        };
        let now = one_more(value, text, max)?;
        if now == *value {
            return Some(());
        }
        if at.call.is_some() {
            return None; // fixed inside a plugin's subgraph node
        }
        let cell = Cell::Input(at.scope.clone(), at.node.clone(), at.port.clone());
        self.cells.insert(cell, (value.clone(), now));
        Some(())
    }

    /// Follows what an output gives.
    fn source(&mut self, wires: &Wires<'_>, from: &At, text: bool, max: f64) -> Option<()> {
        self.given.insert(from.clone());
        if !self.followed.insert(from.clone()) {
            return Some(());
        }
        if from.node.is_subgraph_inputs() {
            let Scope::Subgraph(sg) = &from.scope else {
                return None;
            };
            let doc = wires.document(&from.call);
            let ports = &doc.subgraphs.get(sg)?.inputs;
            let default = ports.iter().find(|p| p.name == from.port)?.default.as_ref();
            if let (Some(value), None) = (default, &from.call) {
                let cell = Cell::Default(sg.clone(), from.port.clone());
                let now = one_more(value, text, max)?;
                self.cells.insert(cell, (value.clone(), now));
            }
            for to in wires.from.get(from)? {
                if to.node.is_subgraph_outputs() {
                    return None; // what the last round of a Loop made
                }
                // The other body of an If reads it too.
                self.given
                    .extend(wires.to.get(to).into_iter().flatten().cloned());
                let node = doc.node(&to.scope, &to.node)?;
                let set = matches!(node.inputs.get(&to.port), Some(i) if !matches!(i, Input::Const { value } if value.is_null()));
                let bound = to.call.is_some() && to.scope.is_root();
                if set || bound || default.is_none() {
                    self.follow(wires, to, default, text, max)?;
                } // else the raised default
            }
            return Some(());
        }
        let ty = wires.ty(from)?;
        if named::kind(ty) == Some(NamedKind::Get) {
            let set = wires.from.get(from)?.iter().next()?;
            return self.follow(wires, set, None, text, max);
        }
        if is(ty, "graft.utils", "SweepValues") && matches!(from.port.as_str(), "x" | "y") {
            // The same text as whole numbers: steps or a seed, when something reads it.
            let mut whole = from.clone();
            whole.port = PortName::new(format!("{}_int", from.port));
            self.given.insert(whole);
            let list = from.input(&PortName::new(format!("{}_values", from.port)));
            let default = wires.spec(from)?.input_port(&list.port)?.default.as_ref();
            return self.follow(wires, &list, default, true, max);
        }
        None
    }

    /// Whether one of the numbers is used by something that is not among `all`, the scales that are raised.
    fn used_elsewhere(&self, wires: &Wires<'_>, all: &Self) -> bool {
        let other = |to: &At| !all.followed.contains(to) && !all.given.contains(to);
        let used = |at: &At| wires.to.get(at).into_iter().flatten().any(other);
        self.given.iter().any(used)
            || wires.doc.interface.inputs.iter().any(|field| {
                field.bind.iter().any(|b| self.has(b)) && !field.bind.iter().all(|b| all.has(b))
            })
    }

    fn has(&self, root: &InPortRef) -> bool {
        let cell = Cell::Input(Scope::Root, root.node.clone(), root.port.clone());
        self.cells.contains_key(&cell)
    }

    fn has_field(&self, wires: &Wires<'_>) -> bool {
        let mut fields = wires.doc.interface.inputs.iter();
        fields.any(|f| f.bind.iter().any(|b| self.has(b)))
    }
}

/// What [`raise`] did to one node.
pub(crate) struct Changed {
    pub scope: Scope,
    pub node: NodeId,
    /// The type it had.
    pub from: NodeTypeRef,
    pub note: String,
    /// The input whose number it raised.
    pub raised: Option<PortName>,
}

/// Moves the loaders that count CFG from 0 to the common scale, with the numbers their models are sampled with.
/// `of_node`: the document is what a plugin's subgraph node runs, and its fields are that node's inputs.
pub(crate) fn raise(doc: &mut GraphDoc, specs: &dyn SpecSource, of_node: bool) -> Vec<Changed> {
    let mut old = Vec::new();
    for scope in doc.scopes() {
        for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            let NodeTypeRef::Plugin { plugin, name, .. } = &node.ty else {
                continue;
            };
            let new = || {
                let all = specs
                    .versions(plugin, name)
                    .into_iter()
                    .filter(|s| s.version.major > 1);
                all.min_by_key(|s| (s.version.major, std::cmp::Reverse(s.version.minor)))
            };
            if counts_cfg_from_0(&node.ty)
                && let Some(new) = new()
            {
                old.push((
                    scope.clone(),
                    id.clone(),
                    crate::migrate::spec_ref(plugin, &new),
                ));
            }
        }
    }
    if old.is_empty() {
        return Vec::new();
    }
    let wires = Wires::of(doc, specs);
    let mut moving: Vec<_> = old
        .into_iter()
        .filter_map(|(scope, node, ty)| {
            let start = At {
                call: None,
                scope: scope.clone(),
                node: node.clone(),
                out: true,
                port: PortName::new("model"),
            };
            let scales = wires.scales(&wires.joined(start))?;
            Some((scope, node, ty, scales))
        })
        .collect();
    // Numbers two loaders share are raised when both can move. One that stays may keep another, until all that is left fits.
    let follow = |origins: &mut Origins, scales: &[At]| {
        scales.iter().all(|at| {
            let port = wires.spec(at).and_then(|s| s.input_port(&at.port));
            let max = port
                .and_then(|p| p.constraints.max)
                .unwrap_or(f64::INFINITY);
            let unset = port.and_then(|p| p.default.as_ref());
            origins.follow(&wires, at, unset, false, max).is_some()
        })
    };
    moving.retain(|(.., scales)| follow(&mut Origins::default(), scales));
    let all = loop {
        let mut all = Origins::default();
        for (.., scales) in &moving {
            follow(&mut all, scales);
        }
        let before = moving.len();
        moving.retain(|(.., scales)| {
            let mut own = Origins::default();
            follow(&mut own, scales)
                && !own.used_elsewhere(&wires, &all)
                && !(of_node && own.has_field(&wires)) // workflows give those numbers
        });
        if moving.len() == before {
            break all;
        }
    };
    let mut out = Vec::new();
    for (cell, (old, new)) in all.cells {
        match cell {
            Cell::Input(scope, id, port) => {
                let Some(node) = doc.node_mut(&scope, &id) else {
                    continue;
                };
                let ty = node.ty.clone();
                let note = format!(
                    "{port}: {old} is now {new}, the same on the CFG scale of every other model"
                );
                node.inputs
                    .insert(port.clone(), Input::Const { value: new });
                if scope.is_root() {
                    raise_fields(doc, &id, &port);
                }
                out.push(Changed {
                    scope,
                    node: id,
                    from: ty,
                    note,
                    raised: Some(port),
                });
            }
            Cell::Default(sg, port) => {
                let ports = doc.subgraphs.get_mut(&sg).map(|s| s.inputs.iter_mut());
                for p in ports.into_iter().flatten().filter(|p| p.name == port) {
                    p.default = Some(new.clone());
                }
            }
        }
    }
    for (scope, id, ty, _) in moving {
        if let Some(node) = doc.node_mut(&scope, &id) {
            let note =
                "its CFG counts as on every other model now, with the same pictures".to_owned();
            let from = std::mem::replace(&mut node.ty, ty);
            out.push(Changed {
                scope,
                node: id,
                from,
                note,
                raised: None,
            });
        }
    }
    out
}

/// The recipe fields of a raised input: what they are unless set, and the numbers they take.
fn raise_fields(doc: &mut GraphDoc, id: &NodeId, port: &PortName) {
    let to = InPortRef {
        node: id.clone(),
        port: port.clone(),
    };
    for field in &mut doc.interface.inputs {
        // A field with several inputs is raised with the first.
        if field.bind.first() != Some(&to) {
            continue;
        }
        let p = &mut field.port;
        p.default = p.default.take().map(raised_value);
        p.constraints.min = p.constraints.min.map(|v| v + 1.0);
        p.constraints.max = p.constraints.max.map(|v| v + 1.0);
    }
}

fn raised_value(value: Value) -> Value {
    one_more(&value, value.is_string(), f64::INFINITY).unwrap_or(value)
}

/// The values a run gives a saved document (recipe fields by name, inputs as `node:port`) were written for the numbers in
/// the file. Where [`crate::migrate_document`] raised those, these are raised too.
pub fn raise_given(
    doc: &GraphDoc,
    migrated: &[Migrated],
    inputs: &mut BTreeMap<PortName, Value>,
    set: &mut [(InPortRef, Value)],
) {
    let raised = |to: &InPortRef| {
        migrated
            .iter()
            .any(|m| m.scope.is_root() && m.node == to.node && m.raised.contains(&to.port))
    };
    for (_, value) in set.iter_mut().filter(|(to, _)| raised(to)) {
        *value = raised_value(value.take());
    }
    for field in doc
        .interface
        .inputs
        .iter()
        .filter(|f| f.bind.iter().any(raised))
    {
        let names = std::iter::once(&field.port.name).chain(&field.port.aliases);
        for name in names {
            if let Some(value) = inputs.get_mut(name) {
                *value = raised_value(value.take());
            }
        }
    }
}
