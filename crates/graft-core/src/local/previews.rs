//! `node:port` targets of a run: a node that previews the value is added to the run's own copy of the graph, also inside a
//! subgraph, and what it makes is recorded for the node and port that were asked for. Nothing is saved for it.

use super::{
    LocalEngine,
    iface::{node_type, sink_for},
    run::CompileInput,
};
use crate::{MOST_PORT_TARGETS, Result, RunTargets, util::other};
use graft_compile::{NodePath, Plan, PlanInput, Targets};
use graft_graph::{GraphDoc, Input, Node, NodeMode, Scope, node_spec};
use graft_registry::NodeRegistry;
use graft_types::{ConstValue, NodeId, NodeTypeRef, OutPortRef, PortName, Type};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

/// An added node, and what it stands for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Preview {
    pub scope: Scope,
    pub id: NodeId,
    /// Its path in the run.
    pub path: String,
    /// The path of the node that was asked for, and its port.
    pub node: String,
    pub port: String,
}

/// What a run of `node:port` targets is made of.
#[derive(Clone, Default)]
pub(super) struct Previews {
    added: Vec<(Preview, Node)>,
    targets: Vec<NodePath>,
}

/// The `node:port` targets of a request.
pub(super) fn ports(targets: &RunTargets) -> Result<Vec<&str>> {
    let RunTargets::Nodes(all) = targets else {
        return Ok(Vec::new());
    };
    let mut ports: Vec<&str> = Vec::new();
    for target in all.iter().filter(|t| t.contains(':')) {
        if !ports.contains(&target.as_str()) {
            ports.push(target);
        }
    }
    match ports.len() > MOST_PORT_TARGETS {
        true => Err(other(format!(
            "{} ports are targets, and a run previews {MOST_PORT_TARGETS} at most",
            ports.len()
        ))),
        false => Ok(ports),
    }
}

/// Where a target is.
struct Place {
    scope: Scope,
    node: NodeId,
    /// The path of the calls it is in, with the last `/`.
    calls: String,
}

fn place(graph: &GraphDoc, target: &str, path: &str) -> Result<Place> {
    let mut scope = Scope::Root;
    let (calls, node) = match path.rsplit_once('/') {
        Some((calls, node)) => (Some(calls), node),
        None => (None, path),
    };
    for call in calls.into_iter().flat_map(|c| c.split('/')) {
        let at = graph.node(&scope, &NodeId::new(call));
        scope = match at.map(|n| &n.ty) {
            Some(NodeTypeRef::Subgraph(id)) => Scope::Subgraph(id.clone()),
            Some(_) => {
                return Err(other(format!(
                    "target {target}: {call} is no call of a subgraph of this workflow, so nothing inside it can be previewed. Name one of its own outputs"
                )));
            }
            None => {
                return Err(other(format!(
                    "target {target}: there is no node {call}. Inside a subgraph a target goes by its call: call_1/node:port"
                )));
            }
        };
    }
    Ok(Place {
        scope,
        node: NodeId::new(node),
        calls: calls.map(|c| format!("{c}/")).unwrap_or_default(),
    })
}

fn free_id(graph: &GraphDoc, scope: &Scope, node: &NodeId) -> NodeId {
    let name: String = format!("preview_{node}").chars().take(28).collect();
    let free = |id: &NodeId| graph.node(scope, id).is_none();
    let all = std::iter::once(name.clone()).chain((2..).map(|n| format!("{name}_{n}")));
    all.map(NodeId::new)
        .find(free)
        .expect("there is always another number")
}

fn link(from: &OutPortRef, ty: NodeTypeRef, port: &str) -> Node {
    Node {
        ty,
        inputs: BTreeMap::from([(PortName::new(port), Input::Link { from: from.clone() })]),
        title: None,
        mode: NodeMode::Active,
        props: BTreeMap::new(),
        extra: BTreeMap::new(),
    }
}

/// The type of what the added node reads.
fn read_type(plan: &Plan, path: &str) -> Option<Type> {
    let node = plan.nodes.iter().find(|n| n.path.0 == path)?;
    let mut input = node.inputs.values().next()?;
    while let PlanInput::Lazy(inner) = input {
        input = inner;
    }
    match input {
        PlanInput::Link { node, port } => plan.nodes[*node].output_types.get(port).cloned(),
        PlanInput::Const(value) => const_type(value),
        _ => None,
    }
}

/// The type of a value that was known without a run. Of the kinds that have a preview only text is ever one.
fn const_type(value: &ConstValue) -> Option<Type> {
    match value {
        ConstValue::String(_) => Some(Type::String),
        ConstValue::List(all) => {
            let text = |v: &ConstValue| matches!(v, ConstValue::String(_));
            (!all.is_empty() && all.iter().all(text)).then(|| Type::List(Box::new(Type::String)))
        }
        _ => None,
    }
}

/// The node that shows a value of this type, and its input. One that takes a single value runs once per element of a list.
pub(super) fn shows(reg: &NodeRegistry, ty: Option<&Type>) -> Result<(NodeTypeRef, &'static str)> {
    let any = || Some((node_type(reg, "PreviewAny")?, "value"));
    let one = match ty {
        Some(Type::List(one)) => Some(&**one),
        ty => ty,
    };
    let (id, port) = match one {
        Some(Type::Video) => ("PreviewVideoClip", "video"),
        one => {
            let (id, port, _) = sink_for(one, true);
            (id, port)
        }
    };
    let found = node_type(reg, id).map(|ty| (ty, port)).or_else(any);
    found.ok_or_else(|| other("no Preview Any node is installed"))
}

fn is_file(ty: Option<&Type>) -> bool {
    match ty {
        Some(Type::File(_)) => true,
        Some(Type::List(one)) => is_file(Some(one)),
        _ => false,
    }
}

impl Previews {
    /// The graph of `input` with the added nodes, and the targets beside those it has.
    pub fn add_to(&self, input: &mut CompileInput) {
        for (preview, node) in &self.added {
            let nodes = match &preview.scope {
                Scope::Root => Some(&mut input.graph.nodes),
                Scope::Subgraph(id) => input.graph.subgraphs.get_mut(id).map(|s| &mut s.nodes),
            };
            if let Some(nodes) = nodes {
                nodes.insert(preview.id.clone(), node.clone());
            }
        }
        if let Targets::Nodes(all) = &mut input.targets {
            all.extend(self.targets.iter().cloned());
        }
    }

    #[cfg(test)]
    pub fn types(&self) -> Vec<String> {
        let name = |ty: &NodeTypeRef| match ty {
            NodeTypeRef::Plugin { name, .. } => name.clone(),
            NodeTypeRef::Subgraph(id) => id.to_string(),
        };
        self.added.iter().map(|(_, n)| name(&n.ty)).collect()
    }

    pub fn list(&self) -> Vec<Preview> {
        self.added.iter().map(|(p, _)| p.clone()).collect()
    }
}

impl LocalEngine {
    /// What shows the values of these ports. `input` is a run of the same workflow, with its values.
    pub(super) async fn previews(&self, input: &CompileInput, ports: &[&str]) -> Result<Previews> {
        let reg = self.nodes.get();
        let any = node_type(&reg, "PreviewAny")
            .ok_or_else(|| other("no Preview Any node is installed"))?;
        // First with a node that takes everything: the plan then says what there is to show.
        let mut look = input.clone();
        let mut wanted: Vec<(Preview, OutPortRef)> = Vec::new();
        for target in ports {
            let (path, port) = target.rsplit_once(':').unwrap_or((target, ""));
            let at = place(&look.graph, target, path)?;
            let spec = node_spec(&look.graph, &*self.nodes, &at.scope, &at.node)
                .map_err(|e| other(format!("target {target}: {e}")))?;
            let port = PortName::new(port);
            let port = spec.renamed_output(&port).unwrap_or(port);
            if !spec.outputs.iter().any(|o| o.name == port) {
                let all: Vec<&str> = spec.outputs.iter().map(|o| o.name.as_str()).collect();
                return Err(other(format!(
                    "target {target}: {} has no output {port}. It gives: {}",
                    at.node,
                    all.join(", ")
                )));
            }
            let id = free_id(&look.graph, &at.scope, &at.node);
            let from = OutPortRef {
                node: at.node.clone(),
                port: port.clone(),
            };
            let preview = Preview {
                path: format!("{}{id}", at.calls),
                scope: at.scope,
                id,
                node: path.to_owned(),
                port: port.to_string(),
            };
            let one = Previews {
                added: vec![(preview.clone(), link(&from, any.clone(), "value"))],
                targets: Vec::new(),
            };
            one.add_to(&mut look);
            wanted.push((preview, from));
        }
        let targets = wanted.iter().map(|(p, _)| NodePath(p.path.clone()));
        look.targets = Targets::Nodes(targets.collect());
        let plan = self.compile_blocking(Arc::new(look), None).await?;
        let mut kept = Previews::default();
        for (preview, from) in wanted {
            let ty = read_type(&plan, &preview.path);
            // A file an output node made is that node's own result.
            let spec = node_spec(&input.graph, &*self.nodes, &preview.scope, &from.node);
            if is_file(ty.as_ref()) && spec.is_ok_and(|s| s.output_node) {
                kept.targets.push(NodePath(preview.node));
                continue;
            }
            let (ty, port) = shows(&reg, ty.as_ref())?;
            kept.targets.push(NodePath(preview.path.clone()));
            kept.added.push((preview, link(&from, ty, port)));
        }
        Ok(kept)
    }
}

/// The graph as the run's record shows it: the workflow, without what was added to look at it.
pub(super) fn take_out(graph: &mut GraphDoc, previews: &[Preview]) {
    for p in previews {
        let nodes = match &p.scope {
            Scope::Root => Some(&mut graph.nodes),
            Scope::Subgraph(id) => graph.subgraphs.get_mut(id).map(|s| &mut s.nodes),
        };
        if let Some(nodes) = nodes {
            nodes.remove(&p.id);
        }
    }
}
