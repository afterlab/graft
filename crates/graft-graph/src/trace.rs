//! What a node reads and what reads it, all the way: through subgraphs, flow nodes, switches and named wires. Every link
//! counts as it is drawn, also of a muted or bypassed node and of a branch a switch leaves; what a run really takes is the
//! compiler's answer.

use crate::named::ScopeWires;
use crate::sockets::{SubgraphUser, subgraph_users};
use crate::{FlowKind, GraphDoc, Input, Node, Scope};
use graft_types::*;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    rc::Rc,
};

pub(crate) type Place = (Scope, NodeId);

/// A node and the port the walk comes to it by: an output on the way up, an input on the way down. None: all of them.
pub(crate) type At = (NodeId, Option<PortName>);

/// What lies on the way through one scope.
#[derive(Default)]
struct Way {
    nodes: BTreeSet<Place>,
    /// Where the way leaves the scope: inputs of the subgraph on the way up, outputs on the way down.
    ends: BTreeSet<PortName>,
}

/// The links and named wires of one scope, by the node that is read.
#[derive(Default)]
struct Readers {
    links: HashMap<NodeId, Vec<(InPortRef, PortName)>>,
    wires: ScopeWires,
}

pub(crate) struct Walk<'a> {
    doc: &'a GraphDoc,
    up: bool,
    readers: HashMap<Scope, Rc<Readers>>,
    /// The ways through a subgraph from one of its sockets.
    inside: HashMap<(SubgraphId, PortName), Rc<Way>>,
    /// The subgraphs being walked: one that calls itself goes no further.
    open: Vec<(SubgraphId, PortName)>,
}

impl<'a> Walk<'a> {
    pub fn up(doc: &'a GraphDoc) -> Self {
        Self::new(doc, true)
    }

    pub fn down(doc: &'a GraphDoc) -> Self {
        Self::new(doc, false)
    }

    fn new(doc: &'a GraphDoc, up: bool) -> Self {
        Self {
            doc,
            up,
            readers: HashMap::new(),
            inside: HashMap::new(),
            open: Vec::new(),
        }
    }

    /// Every node on the way from these, out of a subgraph into each node that runs it too.
    pub fn from(&mut self, scope: &Scope, start: Vec<At>) -> BTreeSet<Place> {
        let mut found = BTreeSet::new();
        let mut left: HashSet<(Scope, PortName)> = HashSet::new();
        let mut todo = vec![(scope.clone(), start)];
        while let Some((scope, start)) = todo.pop() {
            let way = self.through(&scope, start);
            found.extend(way.nodes);
            let Scope::Subgraph(id) = &scope else {
                continue;
            };
            for end in way.ends {
                if !left.insert((scope.clone(), end.clone())) {
                    continue;
                }
                for user in subgraph_users(self.doc, id) {
                    let (ports, again) = self.leave(&user, &end);
                    found.insert((user.scope.clone(), user.node.clone()));
                    let next = match self.up {
                        true => self.sources(&user.scope, &user.node, &ports),
                        false => self.reading(&user.scope, &user.node, &ports),
                    };
                    todo.push((user.scope, next));
                    todo.extend(again.map(|at| (scope.clone(), vec![at])));
                }
            }
        }
        found
    }

    /// The ports of a node that runs a subgraph which its socket `end` stands for (none: all of them), and where the next
    /// round of a loop goes on inside.
    fn leave(
        &self,
        user: &SubgraphUser,
        end: &PortName,
    ) -> (Option<BTreeSet<PortName>>, Option<At>) {
        let name = end.as_str();
        let again = (user.flow == Some(FlowKind::Loop) && name.starts_with("state_")).then(|| {
            let other = match self.up {
                true => NodeId::SUBGRAPH_OUTPUTS,
                false => NodeId::SUBGRAPH_INPUTS,
            };
            (NodeId::new(other), Some(end.clone()))
        });
        let ports = match (self.up, user.shows(self.up, name)) {
            (_, true) => Some(BTreeSet::from([end.clone()])),
            // Retry reads `accept` itself: it decides which try every output is of.
            (false, false) if name == "accept" => None,
            (_, false) => Some(BTreeSet::new()),
        };
        (ports, again)
    }

    fn readers(&mut self, scope: &Scope) -> Rc<Readers> {
        let doc = self.doc;
        let make = || {
            let mut all = Readers::default();
            for (to, from) in doc.links(scope) {
                let of = all.links.entry(from.node.clone()).or_default();
                of.push((to, from.port.clone()));
            }
            if let Scope::Subgraph(id) = scope
                && let Some(sub) = doc.subgraphs.get(id)
            {
                for (out, from) in sub
                    .outputs
                    .iter()
                    .filter_map(|o| Some((o, o.from.as_ref()?)))
                {
                    let to = InPortRef {
                        node: NodeId::new(NodeId::SUBGRAPH_OUTPUTS),
                        port: out.name.clone(),
                    };
                    let of = all.links.entry(from.node.clone()).or_default();
                    of.push((to, from.port.clone()));
                }
            }
            all.wires = doc
                .scope_nodes(scope)
                .map(ScopeWires::of)
                .unwrap_or_default();
            Rc::new(all)
        };
        self.readers
            .entry(scope.clone())
            .or_insert_with(make)
            .clone()
    }

    /// What these inputs of a node are linked to; none: all inputs.
    fn sources(
        &mut self,
        scope: &Scope,
        id: &NodeId,
        ports: &Option<BTreeSet<PortName>>,
    ) -> Vec<At> {
        if id.is_subgraph_outputs() {
            let ports = ports.iter().flatten();
            let from = ports.filter_map(|port| {
                let to = InPortRef {
                    node: id.clone(),
                    port: port.clone(),
                };
                self.doc.link_source(scope, &to)
            });
            return from.map(at).collect();
        }
        let Some(node) = self.doc.node(scope, id) else {
            return Vec::new();
        };
        let asked = |p: &PortName| ports.as_ref().is_none_or(|all| all.contains(p));
        let mut out: Vec<At> = (node.inputs.iter())
            .filter(|(port, _)| asked(port))
            .filter_map(|(_, input)| match input {
                Input::Link { from } => Some(at(from)),
                Input::Const { .. } => None,
            })
            .collect();
        let wires = self.readers(scope);
        if let Some(name) = wires.wires.gets.get(id) {
            let sets = wires.wires.sets.get(name).into_iter().flatten();
            out.extend(sets.map(|set| (set.clone(), None)));
        }
        out
    }

    /// The inputs that read these outputs of a node; none: all outputs.
    fn reading(
        &mut self,
        scope: &Scope,
        id: &NodeId,
        ports: &Option<BTreeSet<PortName>>,
    ) -> Vec<At> {
        let all = self.readers(scope);
        let asked = |p: &PortName| ports.as_ref().is_none_or(|all| all.contains(p));
        let mut out: Vec<At> = (all.links.get(id).into_iter().flatten())
            .filter(|(_, port)| asked(port))
            .map(|(to, _)| (to.node.clone(), Some(to.port.clone())))
            .collect();
        for (name, _) in all.wires.sets.iter().filter(|(_, sets)| sets.contains(id)) {
            out.extend(all.wires.gets_of(name).map(|get| (get.clone(), None)));
        }
        out
    }

    fn through(&mut self, scope: &Scope, start: Vec<At>) -> Way {
        let mut way = Way::default();
        let mut seen: HashSet<At> = HashSet::new();
        let mut todo = start;
        while let Some((id, port)) = todo.pop() {
            if !seen.insert((id.clone(), port.clone())) {
                continue;
            }
            let (start, end) = match self.up {
                true => (id.is_subgraph_outputs(), id.is_subgraph_inputs()),
                false => (id.is_subgraph_inputs(), id.is_subgraph_outputs()),
            };
            if end {
                way.ends.extend(port);
                continue;
            }
            let ports = match self.doc.node(scope, &id) {
                _ if start => port.map(|p| BTreeSet::from([p])),
                Some(node) => {
                    way.nodes.insert((scope.clone(), id.clone()));
                    self.across(node, port, &mut way.nodes)
                }
                None => continue,
            };
            todo.extend(match self.up {
                true => self.sources(scope, &id, &ports),
                false => self.reading(scope, &id, &ports),
            });
        }
        way
    }

    /// From one side of a node to the other: the inputs an output is made of, or the outputs an input goes into; none: all.
    /// A node that runs subgraphs says it by what is inside, and adds that to `nodes`.
    fn across(
        &mut self,
        node: &Node,
        port: Option<PortName>,
        nodes: &mut BTreeSet<Place>,
    ) -> Option<BTreeSet<PortName>> {
        let flow = FlowKind::of_type(&node.ty);
        let bodies: Vec<SubgraphId> = match (&node.ty, flow) {
            (NodeTypeRef::Subgraph(id), _) => vec![id.clone()],
            (_, Some(kind)) => (kind.body_props().iter())
                .filter_map(|prop| Some(SubgraphId::new(node.props.get(*prop)?.as_str()?)))
                .collect(),
            _ => return None,
        };
        let bodies: Vec<SubgraphId> = bodies
            .into_iter()
            .filter(|id| self.doc.subgraphs.contains_key(id))
            .collect();
        if bodies.is_empty() {
            return None;
        }
        let own = flow.map_or(&[][..], FlowKind::own_inputs);
        // What the node itself reads (a count, a condition) goes into every output.
        if !self.up && port.as_ref().is_some_and(|p| own.contains(&p.as_str())) {
            return None;
        }
        let mut out = BTreeSet::new();
        if self.up {
            out.extend(own.iter().map(|p| PortName::new(*p)));
        }
        for id in bodies {
            let sub = &self.doc.subgraphs[&id];
            let sockets = |up: bool| -> Vec<PortName> {
                match up {
                    true => sub.outputs.iter().map(|o| o.name.clone()).collect(),
                    false => sub.inputs.iter().map(|i| i.name.clone()).collect(),
                }
            };
            let mut todo = match &port {
                Some(port) => vec![port.clone()],
                None => sockets(self.up),
            };
            if self.up && flow == Some(FlowKind::Retry) {
                todo.push(PortName::new("accept"));
            }
            let mut seen = BTreeSet::new();
            while let Some(socket) = todo.pop() {
                if !seen.insert(socket.clone()) {
                    continue;
                }
                let way = self.socket(&id, &socket);
                nodes.extend(way.nodes.iter().cloned());
                for end in &way.ends {
                    if flow == Some(FlowKind::Loop) && end.as_str().starts_with("state_") {
                        todo.push(end.clone());
                    }
                    if !self.up && flow == Some(FlowKind::Retry) && end.as_str() == "accept" {
                        return None;
                    }
                    out.insert(end.clone());
                }
            }
        }
        Some(out)
    }

    /// The way through a subgraph from one of its sockets.
    fn socket(&mut self, id: &SubgraphId, socket: &PortName) -> Rc<Way> {
        let key = (id.clone(), socket.clone());
        if let Some(known) = self.inside.get(&key) {
            return known.clone();
        }
        if self.open.contains(&key) {
            return Rc::default();
        }
        self.open.push(key.clone());
        let pseudo = match self.up {
            true => NodeId::SUBGRAPH_OUTPUTS,
            false => NodeId::SUBGRAPH_INPUTS,
        };
        let start = vec![(NodeId::new(pseudo), Some(socket.clone()))];
        let way = Rc::new(self.through(&Scope::Subgraph(id.clone()), start));
        self.open.pop();
        self.inside.insert(key, way.clone());
        way
    }
}

fn at(from: &OutPortRef) -> At {
    (from.node.clone(), Some(from.port.clone()))
}

/// The subgraphs a scope uses, with how many levels down each is first used (1: right in the scope).
pub(crate) fn levels(doc: &GraphDoc, scope: &Scope) -> BTreeMap<SubgraphId, u32> {
    let mut out = BTreeMap::new();
    let mut now = vec![scope.clone()];
    let mut level = 0;
    while !now.is_empty() {
        level += 1;
        let mut next = Vec::new();
        for scope in now {
            for node in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.values()) {
                for id in crate::calls_of(node, doc) {
                    let own = matches!(scope, Scope::Subgraph(ref s) if *s == id);
                    if doc.subgraphs.contains_key(&id) && !own && !out.contains_key(&id) {
                        out.insert(id.clone(), level);
                        next.push(Scope::Subgraph(id));
                    }
                }
            }
        }
        now = next;
    }
    out
}

/// The value an output has before any run: a constant behind named wires, sockets and the nodes that only hold one. None
/// when it is worked out later. `calls`: the nodes the way went into, the last one innermost.
pub(crate) fn known_value(
    doc: &GraphDoc,
    scope: &Scope,
    from: &OutPortRef,
    calls: &mut Vec<Place>,
    steps: &mut u32,
) -> Option<Value> {
    *steps += 1;
    // A cycle, or a graph nobody would wait for.
    if *steps > 10_000 || calls.len() > 64 {
        return None;
    }
    if from.node.is_subgraph_inputs() {
        let Scope::Subgraph(id) = scope else {
            return None;
        };
        let socket = (doc.subgraphs.get(id)?.inputs.iter()).find(|i| i.name == from.port)?;
        let mut given = |(at, node): &Place, calls: &mut Vec<Place>| match doc
            .node(at, node)?
            .inputs
            .get(&from.port)
        {
            Some(Input::Const { value }) => Some(value.clone()),
            Some(Input::Link { from }) => known_value(doc, at, from, calls, steps),
            None => socket.default.clone(),
        };
        if let Some(call) = calls.pop() {
            let value = given(&call, calls);
            calls.push(call);
            return value;
        }
        // Which call is meant is not said: the value all of them give.
        let users = subgraph_users(doc, id);
        // The body of a Map gets one item of it each time.
        if users.iter().any(|u| u.flow.is_some()) {
            return None;
        }
        let mut values = users.into_iter().map(|u| given(&(u.scope, u.node), calls));
        let first = values.next()??;
        return values.all(|v| v.as_ref() == Some(&first)).then_some(first);
    }
    let node = doc.node(scope, &from.node)?;
    if !doc.effective_mode(scope, &from.node)?.is_active() {
        return None;
    }
    let behind = |node: &Node, port: &str, calls: &mut Vec<Place>, steps: &mut u32| match node
        .inputs
        .get(&PortName::new(port))?
    {
        Input::Const { value } => Some(value.clone()),
        Input::Link { from } => known_value(doc, scope, from, calls, steps),
    };
    match &node.ty {
        NodeTypeRef::Subgraph(id) => {
            let out = (doc.subgraphs.get(id)?.outputs.iter()).find(|o| o.name == from.port)?;
            calls.push((scope.clone(), from.node.clone()));
            let inner = Scope::Subgraph(id.clone());
            let value = known_value(doc, &inner, out.from.as_ref()?, calls, steps);
            calls.pop();
            value
        }
        NodeTypeRef::Plugin { plugin, name, .. } if plugin.as_str() == crate::named::PLUGIN => {
            match name.as_str() {
                "Get" => {
                    let wires = ScopeWires::of(doc.scope_nodes(scope)?);
                    let set = doc.node(scope, wires.set_of(&from.node)?)?;
                    behind(set, crate::named::VALUE, calls, steps)
                }
                "Int" | "Float" | "String" | "Bool" => behind(node, "value", calls, steps),
                _ => None,
            }
        }
        NodeTypeRef::Plugin { .. } => None,
    }
}
