//! The flat graph the compiler works on: subgraph calls inlined, nodes addressed by index and named
//! by path (`n_call/n_inner`). Flow nodes stay single nodes; their bodies compile into regions.

use crate::NodePath;
use graft_graph::{GraphDoc, NodeMode, Scope};
use graft_types::*;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub(crate) type Idx = usize;

/// One input of a flat node.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum FIn {
    Const(Value),
    Link(Idx, PortName),
    /// A parameter of the region body being compiled.
    Param(PortName),
}

/// Where a flat node came from in the user document. `exact` is false for nodes of a plugin's
/// subgraph node: they report against the calling node.
#[derive(Clone, Debug)]
pub(crate) struct Origin {
    pub scope: Scope,
    pub node: NodeId,
    pub exact: bool,
}

/// The document a node (and its flow bodies) comes from.
#[derive(Clone)]
pub(crate) enum DocRef {
    User,
    Plugin(Arc<GraphDoc>),
}

/// What the type check knows about a value that enters a body as a parameter.
#[derive(Clone, Debug, Default)]
pub(crate) struct Facts {
    /// Capabilities it carries (`None`: unknown).
    pub caps: Option<BTreeSet<String>>,
    /// Model files behind it (a model handle).
    pub models: BTreeSet<Sha256>,
    /// Size of each of those files.
    pub sizes: BTreeMap<Sha256, u64>,
    /// The outer node it comes from, for messages.
    pub from: String,
    /// The exact size behind a latent, when it is sampled larger (`sizes`).
    pub asked: Option<Asked>,
}

/// The size a picture was asked for, where its family samples the next valid one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Asked {
    pub width: u32,
    pub height: u32,
    /// The node that was asked (`None` when it is outside the body being compiled).
    pub by: Option<Idx>,
}

#[derive(Clone)]
pub(crate) struct FlowInfo {
    pub doc: DocRef,
    /// Set inside a plugin subgraph node: body nodes report against the calling node.
    pub inherited: Option<Origin>,
}

#[derive(Clone)]
pub(crate) struct FNode {
    pub path: NodePath,
    /// The installed version the document's reference resolved to.
    pub ty: NodeTypeRef,
    pub plugin: PluginName,
    /// For flow nodes the per-instance spec with the ports their bodies imply.
    pub spec: Arc<NodeSpec>,
    pub inputs: BTreeMap<PortName, FIn>,
    pub mode: NodeMode,
    pub props: BTreeMap<String, Value>,
    pub origin: Origin,
    pub flow: Option<FlowInfo>,
    /// Outputs the type declares and the node does not give with its settings, and the setting each one needs
    /// (`check::hide_outputs`). `spec` no longer has them.
    pub hidden: BTreeMap<PortName, String>,
    pub alive: bool,
}

impl FNode {
    /// The node in a sentence: its id, which is the same in every call of its subgraph; a node inside a plugin's subgraph
    /// has none the document knows.
    pub fn name(&self) -> &str {
        match self.origin.exact {
            true => self.origin.node.as_str(),
            false => &self.path.0,
        }
    }
}

#[derive(Default)]
pub(crate) struct Flat {
    pub nodes: Vec<FNode>,
    /// Region body parameters and their types (empty at the root).
    pub params: BTreeMap<PortName, Type>,
    /// What the caller knows about the value bound to each body parameter.
    pub param_facts: BTreeMap<PortName, Facts>,
    /// Named outputs: the root interface outputs, or a body's outputs.
    pub outputs: Vec<(PortName, FIn)>,
    /// A region body: the types its interface gives the outputs. `None` at the root.
    pub gives: Option<BTreeMap<PortName, Type>>,
    /// Inlined calls by path: what each call output reads.
    pub calls: BTreeMap<String, BTreeMap<PortName, FIn>>,
    /// Outputs replaced by another value: bypassed nodes (their passed-through input) and folded
    /// nodes (a constant).
    pub alias: BTreeMap<(Idx, PortName), FIn>,
    /// Diagnostics found while inlining, held until pruning knows which nodes a target needs
    /// (`prune::report_needed`): a branch no output uses reports nothing.
    pub deferred: Vec<Deferred>,
    /// Links that read a node that could not be inlined.
    pub dangling: Vec<Dangling>,
    /// The nodes that could not be inlined and that a target needs.
    pub failed: Vec<Failed>,
    /// The calls of subgraphs that were inlined.
    pub sites: Vec<(NodePath, Origin)>,
    /// The muted, bypassed or removed node an input was linked to (`settle`): the input is empty now, or reads past it.
    pub past: BTreeMap<(Idx, PortName), Idx>,
    /// What the inputs held that a constant leaves unread (`choices`).
    pub unread: BTreeMap<(Idx, PortName), FIn>,
    /// Nodes that read only some of their inputs, because a constant chooses.
    pub choices: BTreeMap<Idx, Choice>,
    /// Nodes whose value is drawn anew in each run although it is a constant in this one.
    pub varying: BTreeSet<Idx>,
    /// Nodes that do not run, and why.
    pub off: BTreeMap<Idx, String>,
}

/// A node that could not be inlined (unknown type, cycle, flow interface).
pub(crate) struct Failed {
    pub path: NodePath,
    /// It is needed by itself, not because another node reads it.
    pub own: bool,
    pub place: Option<(Scope, NodeId)>,
}

/// A link from a node that could not be inlined.
pub(crate) struct Dangling {
    pub by: NodePath,
    /// `None`: the whole node reads it.
    pub port: Option<PortName>,
    pub of: NodePath,
}

/// What a constant leaves of a node's inputs.
pub(crate) struct Choice {
    /// The inputs it chooses among, by their base names; `None`: all but the one that chooses.
    pub among: Option<BTreeSet<String>>,
    pub keep: BTreeSet<PortName>,
    /// "n_switch takes values.0".
    pub what: String,
    /// The constant is another one in the next run.
    pub drawn: bool,
}

impl Choice {
    /// Whether this input is not read.
    pub fn leaves(&self, port: &PortName) -> bool {
        let among = match &self.among {
            Some(bases) => bases.contains(port.base()),
            None => port.as_str() != "cond",
        };
        among && !self.keep.contains(port)
    }
}

/// An inlining diagnostic on the node (or call) at `path`.
pub(crate) struct Deferred {
    pub path: NodePath,
    /// Set for a node that could not be inlined (unknown type, cycle, flow interface): whether it is
    /// needed by itself (an output or side-effect node, an unknown node nothing reads). Otherwise it
    /// is needed when a needed node reads it.
    pub failed: Option<bool>,
    pub diag: graft_graph::Diagnostic,
}

impl Flat {
    /// The value an input really reads, following bypass and folding aliases.
    pub(crate) fn chase(&self, fin: &FIn) -> FIn {
        let mut cur = fin.clone();
        // Aliases always point upstream, so the chain is at most as long as the graph.
        for _ in 0..=self.nodes.len() {
            let FIn::Link(i, p) = &cur else { break };
            match self.alias.get(&(*i, p.clone())) {
                Some(next) => cur = next.clone(),
                None => break,
            }
        }
        cur
    }

    /// Rewrites a node's inputs through [`Self::chase`] and drops links to removed nodes.
    pub fn settle(&mut self, i: Idx) {
        let inputs = std::mem::take(&mut self.nodes[i].inputs);
        let mut settled = BTreeMap::new();
        for (p, was) in inputs {
            let v = self.chase(&was);
            let gone = matches!(&v, FIn::Link(j, _) if !self.nodes[*j].alive);
            if let FIn::Link(j, _) = was
                && (gone || self.nodes[j].mode == NodeMode::Bypass)
            {
                self.past.entry((i, p.clone())).or_insert(j);
            }
            if !gone {
                settled.insert(p, v);
            }
        }
        self.nodes[i].inputs = settled;
    }

    /// Whether a constant keeps the node from reading this input.
    pub fn leaves(&self, i: Idx, port: &PortName) -> bool {
        self.choices.get(&i).is_some_and(|c| c.leaves(port))
    }

    /// Link sources of a node (after aliases), alive ones only.
    pub fn sources(&self, i: Idx) -> Vec<Idx> {
        let mut out: Vec<Idx> = self.nodes[i]
            .inputs
            .values()
            .filter_map(|v| match self.chase(v) {
                FIn::Link(j, _) if self.nodes[j].alive => Some(j),
                _ => None,
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Alive nodes in topological order (sources first, ties by index); `Err` lists the nodes on or
    /// behind a cycle.
    pub(crate) fn topo(&self) -> Result<Vec<Idx>, Vec<Idx>> {
        let n = self.nodes.len();
        let mut indegree = vec![0usize; n];
        let mut next: Vec<Vec<Idx>> = vec![Vec::new(); n];
        for i in (0..n).filter(|&i| self.nodes[i].alive) {
            for j in self.sources(i) {
                indegree[i] += 1;
                next[j].push(i);
            }
        }
        let mut ready: BTreeSet<Idx> = (0..n)
            .filter(|&i| self.nodes[i].alive && indegree[i] == 0)
            .collect();
        let mut order = Vec::new();
        while let Some(i) = ready.pop_first() {
            order.push(i);
            for &c in &next[i] {
                indegree[c] -= 1;
                if indegree[c] == 0 {
                    ready.insert(c);
                }
            }
        }
        let alive = (0..n).filter(|&i| self.nodes[i].alive).count();
        if order.len() == alive {
            Ok(order)
        } else {
            let done: BTreeSet<Idx> = order.into_iter().collect();
            Err((0..n)
                .filter(|i| self.nodes[*i].alive && !done.contains(i))
                .collect())
        }
    }

    /// For every node: `(consumer, consumer input, own output)` over alive consumers.
    pub fn consumers(&self) -> Vec<Vec<(Idx, PortName, PortName)>> {
        let mut out = vec![Vec::new(); self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate().filter(|(_, n)| n.alive) {
            for (port, v) in &n.inputs {
                if let FIn::Link(j, p) = self.chase(v) {
                    out[j].push((i, port.clone(), p));
                }
            }
        }
        out
    }

    /// The constant an input reads: its own value, else the spec default (`None` for links).
    pub fn constant<'a>(&'a self, i: Idx, port: &PortName) -> Option<&'a Value> {
        let n = &self.nodes[i];
        match n.inputs.get(port) {
            Some(FIn::Const(v)) => Some(v),
            Some(_) => None,
            None => n.spec.input_port(port).and_then(|p| p.default.as_ref()),
        }
    }
}

/// `prefix/id`, or `id` at the root.
pub(crate) fn join(prefix: &str, id: &str) -> String {
    if prefix.is_empty() {
        id.to_owned()
    } else {
        format!("{prefix}/{id}")
    }
}
