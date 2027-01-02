//! The edits that give a workflow what made one of its results: the values its run was given, and its seeds.

use super::LocalEngine;
use graft_graph::{
    EditOp, GraphDoc, Input, NodeMode, Scope, node_at, node_spec, seed_port, value_place,
};
use graft_types::{InPortRef, NodeId, NodeTypeRef, PortName, SubgraphId, Type};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// An input of the workflow or of one of its subgraphs.
type Place = (Scope, InPortRef);

/// What an input is set to, in the order it is told.
#[derive(Default)]
struct Edits(Vec<(Scope, InPortRef, Value)>);

impl Edits {
    fn set(&mut self, scope: Scope, to: InPortRef, value: Value) {
        match self.0.iter_mut().find(|(s, t, _)| *s == scope && *t == to) {
            Some((_, _, old)) => *old = value,
            None => self.0.push((scope, to, value)),
        }
    }
}

impl LocalEngine {
    /// The edits, and what no edit can give. `graph`: the workflow as it ran; `part`: what is behind the result; `seeds`:
    /// those of that part. Inside a subgraph an edit holds for every call of it, as a value did in the run.
    pub(super) fn taking_over(
        &self,
        graph: &GraphDoc,
        part: &GraphDoc,
        values: &BTreeMap<String, Value>,
        seeds: &BTreeMap<String, u64>,
    ) -> (Vec<EditOp>, Vec<String>) {
        let (mut edits, mut not) = (Edits::default(), Vec::new());
        for (name, value) in values {
            match self.input_named(graph, name) {
                Some((scope, to)) => edits.set(scope, to, value.clone()),
                None => not.push(format!(
                    "{name}: the workflow of this run has no such input"
                )),
            }
        }
        // One input can be the seed of several nodes, each with a draw of its own.
        let mut places: Vec<(Place, Vec<(&str, u64)>)> = Vec::new();
        for (name, seed) in seeds {
            let (path, port) = match name.rsplit_once(':') {
                Some((path, port)) => (path, Some(PortName::new(port))),
                None => (name.as_str(), seed_port(graph, &*self.nodes, name)),
            };
            let place = port.and_then(|p| value_place(graph, &*self.nodes, path, &p));
            let Some(place) = place else {
                not.push(format!(
                    "the seed {seed} of {path}: no input of it holds one"
                ));
                continue;
            };
            match places.iter_mut().find(|(p, _)| *p == place) {
                Some((_, drawn)) => drawn.push((path, *seed)),
                None => places.push((place, vec![(path, *seed)])),
            }
        }
        for ((scope, to), drawn) in places {
            let seed = drawn[0].1;
            if drawn.iter().any(|(_, s)| *s != seed) {
                let each: Vec<String> = drawn.iter().map(|(p, s)| format!("{p} {s}")).collect();
                not.push(format!(
                    "the seeds {}: each was drawn on its own, and {to} holds one for all",
                    each.join(", ")
                ));
                continue;
            }
            let value = match self.takes_seed(graph, &scope, &to) {
                true => json!({"mode": "fixed", "value": seed}),
                false => seed.into(),
            };
            edits.set(scope, to, value);
        }
        not.extend(self.linked_seeds(part, seeds));
        let op = |(scope, to, value)| EditOp::SetInput { scope, to, value };
        (edits.0.into_iter().map(op).collect(), not)
    }

    /// An input as a run's values name it: `node:port`, `sg_1/node:port` in a subgraph, or by the path of a call.
    fn input_named(&self, graph: &GraphDoc, name: &str) -> Option<(Scope, InPortRef)> {
        let (path, port) = name.rsplit_once(':')?;
        let of_subgraph = path.split_once('/').and_then(|(sub, node)| {
            let (sub, node) = (SubgraphId::new(sub), NodeId::new(node));
            let there = graph.subgraphs.get(&sub)?.nodes.contains_key(&node);
            there.then_some((Scope::Subgraph(sub), node))
        });
        let (scope, node) = of_subgraph.or_else(|| node_at(graph, &*self.nodes, path))?;
        let port = PortName::new(port);
        Some((scope, InPortRef { node, port }))
    }

    /// Whether it is a seed with its mode; an `Int` that a subgraph passes on as one is a number.
    fn takes_seed(&self, graph: &GraphDoc, scope: &Scope, to: &InPortRef) -> bool {
        let spec = node_spec(graph, &*self.nodes, scope, &to.node).ok();
        let port = spec.as_ref().and_then(|s| s.input_port(&to.port));
        port.and_then(|p| p.ty.concrete())
            .is_none_or(|ty| *ty == Type::Seed)
    }

    /// The seeds that come over a wire from something that has none itself.
    fn linked_seeds(&self, part: &GraphDoc, seeds: &BTreeMap<String, u64>) -> Vec<String> {
        let drawn: BTreeSet<&str> = (seeds.keys())
            .flat_map(|name| name.split(['/', ':']))
            .collect();
        let mut out = Vec::new();
        let (mut todo, mut seen) = (vec![Scope::Root], BTreeSet::new());
        while let Some(scope) = todo.pop() {
            let Some(nodes) = part.scope_nodes(&scope) else {
                continue;
            };
            if !seen.insert(scope.to_string()) {
                continue;
            }
            for (id, node) in nodes.iter().filter(|(_, n)| n.mode == NodeMode::Active) {
                if let NodeTypeRef::Subgraph(sub) = &node.ty {
                    todo.push(Scope::Subgraph(sub.clone()));
                }
                let bodies = node.props.values().filter_map(Value::as_str);
                let bodies = bodies.map(SubgraphId::new);
                todo.extend(
                    bodies
                        .filter(|b| part.subgraphs.contains_key(b))
                        .map(Scope::Subgraph),
                );
                let Ok(spec) = node_spec(part, &*self.nodes, &scope, id) else {
                    continue;
                };
                for (port, input) in &node.inputs {
                    let ty = spec.input_port(port).and_then(|p| p.ty.concrete());
                    let Input::Link { from } = input else {
                        continue;
                    };
                    // What a subgraph is given is looked at where it is called.
                    if ty != Some(&Type::Seed) || from.node.is_subgraph_inputs() {
                        continue;
                    }
                    let mut behind = BTreeSet::new();
                    let mut next = vec![&from.node];
                    while let Some(id) = next.pop() {
                        if behind.insert(id.as_str()) {
                            let inputs = nodes.get(id).into_iter().flat_map(|n| n.inputs.values());
                            next.extend(inputs.filter_map(|i| match i {
                                Input::Link { from } => Some(&from.node),
                                Input::Const { .. } => None,
                            }));
                        }
                    }
                    if behind.is_disjoint(&drawn) {
                        out.push(format!("the seed of {id}: {from} decides it"));
                    }
                }
            }
        }
        out
    }
}
