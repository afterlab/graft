//! Step 7: constant folding through the `Folder` hook (`graft-std`): a `pure` Rust node whose
//! inputs are all constant runs now and its outputs become constants. Lazy inputs (`Switch`) whose
//! selector is constant keep only the selected input (`Folder::want`), so the rest can be pruned.

use crate::check::Typed;
use crate::flat::{Choice, DocRef, FIn, Flat, Idx};
use crate::interp::interpret;
use crate::prune::Tgt;
use crate::{CacheKey, Ctx, ExecTarget, PlanInput, PlanNode, ResolvedResources, State};
use graft_graph::{FlowKind, Input, NodeMode, flow_body};
use graft_types::*;
use std::collections::{BTreeMap, BTreeSet};

/// A node the folder could not run: reported by [`report`] only if something still reads it.
pub(crate) struct Failure {
    pub node: Idx,
    why: String,
    /// An error that is reported already made it: one is enough.
    caused: bool,
}

/// A folded node and the nodes that read it, in fold (topological) order.
pub(crate) type Folded = (Idx, Vec<Idx>);

pub(crate) fn run(
    cx: &Ctx<'_>,
    st: &State,
    flat: &mut Flat,
    t: &Typed,
    tgts: &[Tgt],
) -> (Vec<Failure>, Vec<Folded>) {
    let (mut failures, mut folded) = (Vec::new(), Vec::new());
    let mut faulty = Faulty::of(st, flat);
    let targets: BTreeSet<Idx> = tgts
        .iter()
        .filter_map(|g| if let Tgt::Node(i) = g { Some(*i) } else { None })
        .collect();
    let consumers = flat.consumers();
    for &i in &t.order {
        let read: Vec<(PortName, Idx)> = (flat.nodes[i].inputs.iter())
            .filter_map(|(p, v)| match v {
                FIn::Link(j, _) => Some((p.clone(), *j)),
                _ => None,
            })
            .collect();
        let drawn = |flat: &Flat, chooses: &dyn Fn(&PortName) -> bool| {
            (read.iter()).any(|(p, j)| chooses(p) && flat.varying.contains(j))
        };
        flat.settle(i);
        if flat.nodes[i].alive {
            let by = drawn(flat, &|p| p.as_str() == "cond");
            if_branch(cx, flat, i, by);
        }
        let node = &flat.nodes[i];
        if !node.alive || rust_entry(&node.spec).is_none() {
            continue;
        }
        let lazy: BTreeSet<String> = node
            .spec
            .inputs
            .iter()
            .filter(|p| p.lazy)
            .map(|p| p.name.to_string())
            .collect();
        if !lazy.is_empty()
            && let Some(eager) = constants(flat, t, i, |p| !lazy.contains(p.base()))
            && let Some(keep) = cx.opts.folder.want(&probe(flat, t, i, &eager), &eager)
        {
            let by = drawn(flat, &|p| !lazy.contains(p.base()));
            choose(flat, i, Some(lazy), keep.into_iter().collect(), by);
        }
        let own = flat.varying.contains(&i);
        if own || drawn(flat, &|p| !flat.leaves(i, p)) {
            flat.varying.insert(i);
        }
        faulty.pass(flat, i, &read);
        let node = &flat.nodes[i];
        if !node.spec.pure {
            continue;
        }
        let Some(inputs) = constants(flat, t, i, |_| true) else {
            continue;
        };
        let outs = match cx.opts.folder.fold(&probe(flat, t, i, &inputs), &inputs) {
            Ok(Some(outs)) => outs,
            Ok(None) => continue,
            Err(why) => {
                failures.push(Failure {
                    node: i,
                    why,
                    caused: faulty.nodes.contains(&i),
                });
                continue;
            }
        };
        // What the run is asked for stays in it.
        if targets.contains(&i) {
            continue;
        }
        if consumers[i]
            .iter()
            .any(|(_, _, out)| !outs.contains_key(out))
        {
            continue;
        }
        for (port, v) in outs {
            let json = serde_json::to_value(&v).expect("constants always serialise");
            flat.alias.insert((i, port), FIn::Const(json));
        }
        flat.nodes[i].alive = false;
        folded.push((i, consumers[i].iter().map(|(c, _, _)| *c).collect()));
    }
    (failures, folded)
}

/// The folded nodes something alive still reads, directly or through other folded nodes, and those a region body gives out.
pub(crate) fn needed(flat: &Flat, folded: &[Folded], tgts: &[Tgt]) -> BTreeSet<Idx> {
    let mut need: BTreeSet<Idx> = BTreeSet::new();
    for t in tgts.iter().filter(|_| flat.gives.is_some()) {
        let Tgt::Out { src, .. } = t else { continue };
        // Aliases always point upstream.
        let mut next = Some(src);
        while let Some(FIn::Link(j, p)) = next {
            next = flat.alias.get(&(*j, p.clone()));
            if folded.iter().any(|(i, _)| i == j) {
                need.insert(*j);
            }
        }
    }
    for (i, readers) in folded.iter().rev() {
        if readers
            .iter()
            .any(|r| flat.nodes[*r].alive || need.contains(r))
        {
            need.insert(*i);
        }
    }
    need
}

/// Reports the failures of nodes that survived pruning: a `Switch` that does not select a node's
/// output never reads it, so that node's failure is no error of the graph.
///
/// A failure that an error reported before made is left out (a node with a missing input fails to run for that reason),
/// any other is told whatever else is wrong, with the muted or bypassed node its empty inputs were linked to.
pub(crate) fn report(st: &mut State, flat: &Flat, failures: &[Failure]) {
    let told = |f: &&Failure| !f.caused && flat.nodes[f.node].alive;
    for f in failures.iter().filter(told) {
        let node = &flat.nodes[f.node];
        let empty = flat.past.iter().filter(|((i, p), _)| {
            *i == f.node && !node.inputs.contains_key(p) && !flat.leaves(*i, p)
        });
        let causes: BTreeSet<String> = empty.map(|(_, j)| why_empty(flat, *j)).collect();
        let why = match causes.is_empty() {
            true => f.why.clone(),
            false => {
                let causes: Vec<String> = causes.into_iter().collect();
                format!("{} ({})", f.why, causes.join("; "))
            }
        };
        st.diags
            .error("fold.failed", why, &node.origin, &node.path, None);
    }
}

/// Why nothing comes from a node that is not in the run.
pub(crate) fn why_empty(flat: &Flat, j: Idx) -> String {
    let n = &flat.nodes[j];
    match n.mode {
        NodeMode::Muted => format!("{} is muted", n.name()),
        NodeMode::Bypass => format!("{} is bypassed and has no input that fits", n.name()),
        NodeMode::Active => format!("{} is off because what it needs is muted", n.name()),
    }
}

/// The nodes that an error reported before keeps from making their value.
struct Faulty {
    nodes: BTreeSet<Idx>,
    /// The places of those errors.
    at: BTreeMap<String, Vec<Option<PortName>>>,
}

impl Faulty {
    fn of(st: &State, flat: &Flat) -> Self {
        let mut at: BTreeMap<String, Vec<Option<PortName>>> = BTreeMap::new();
        for f in st.diags.errors() {
            if let Some(path) = &f.path {
                let ports = at.entry(path.0.clone()).or_default();
                ports.push(f.port.clone());
            }
        }
        // A bypassed node only hands on: what reads it is told with it as the cause.
        let gone = (flat.nodes.iter().enumerate())
            .filter(|(_, n)| !n.alive && n.mode == NodeMode::Active && at.contains_key(&n.path.0));
        Self {
            nodes: gone.map(|(i, _)| i).collect(),
            at,
        }
    }

    /// The next node in order, which `read` these before its inputs were settled.
    fn pass(&mut self, flat: &Flat, i: Idx, read: &[(PortName, Idx)]) {
        let counts = |p: &PortName| !flat.leaves(i, p);
        let path = &flat.nodes[i].path;
        let own = (self.at.get(&path.0))
            .is_some_and(|ports| ports.iter().any(|p| p.as_ref().is_none_or(counts)));
        let mut lost = flat.past.iter().filter(|((n, _), _)| *n == i);
        let faulty = own
            || (read.iter()).any(|(p, j)| counts(p) && self.nodes.contains(j))
            || lost.any(|((_, p), j)| counts(p) && self.nodes.contains(j))
            || (flat.dangling.iter()).any(|d| d.by == *path && d.port.as_ref().is_none_or(counts));
        if faulty {
            self.nodes.insert(i);
        }
    }
}

/// A constant chose: the node reads `keep`, and of the other inputs in `among` none.
fn choose(
    flat: &mut Flat,
    i: Idx,
    among: Option<BTreeSet<String>>,
    keep: BTreeSet<PortName>,
    drawn: bool,
) {
    let name = flat.nodes[i].name();
    let names: Vec<&str> = keep.iter().map(PortName::as_str).collect();
    let what = match names.is_empty() {
        true => format!("{name} takes none of its inputs"),
        false => format!("{name} takes {}", names.join(", ")),
    };
    let choice = Choice {
        among,
        keep,
        what,
        drawn,
    };
    let inputs = std::mem::take(&mut flat.nodes[i].inputs);
    let (left, kept) = inputs.into_iter().partition(|(p, _)| choice.leaves(p));
    flat.nodes[i].inputs = kept;
    let left: BTreeMap<PortName, FIn> = left;
    flat.unread
        .extend(left.into_iter().map(|(p, v)| ((i, p), v)));
    flat.choices.insert(i, choice);
}

/// An `If` with a constant `cond` reads only what the chosen body reads, so the other branch's
/// exclusive upstream is pruned.
fn if_branch(cx: &Ctx<'_>, flat: &mut Flat, i: Idx, drawn: bool) {
    let n = &flat.nodes[i];
    let (Some(info), Some(FlowKind::If)) = (&n.flow, FlowKind::of(&n.spec)) else {
        return;
    };
    let Some(cond) = flat
        .constant(i, &PortName::new("cond"))
        .and_then(serde_json::Value::as_bool)
    else {
        return;
    };
    let doc = match &info.doc {
        DocRef::User => cx.doc.clone(),
        DocRef::Plugin(d) => d.clone(),
    };
    let Ok((_, body)) = flow_body(&n.props, if cond { "then" } else { "else" }, &doc.subgraphs)
    else {
        return;
    };
    let from_inputs = body
        .nodes
        .values()
        .flat_map(|n| n.inputs.values())
        .filter_map(|i| match i {
            Input::Link { from } if from.node.is_subgraph_inputs() => Some(from.port.clone()),
            _ => None,
        });
    let passed = body
        .outputs
        .iter()
        .filter_map(|o| o.from.as_ref())
        .filter(|from| from.node.is_subgraph_inputs())
        .map(|from| from.port.clone());
    let used: BTreeSet<PortName> = from_inputs.chain(passed).collect();
    let what = format!(
        "{} takes its {} branch",
        n.name(),
        if cond { "then" } else { "else" }
    );
    choose(flat, i, None, used, drawn);
    if let Some(choice) = flat.choices.get_mut(&i) {
        choice.what = what;
    }
}

/// The Rust entry of a node that runs in-process.
pub(crate) fn rust_entry(spec: &NodeSpec) -> Option<&str> {
    spec.implementations
        .iter()
        .find(|s| s.worker == WorkerKind::Rust)
        .map(|s| s.entry.as_str())
}

/// Every selected input as a typed constant (spec defaults included); `None` if one is a link, or a list the node runs
/// over item by item.
fn constants(
    flat: &Flat,
    t: &Typed,
    i: Idx,
    select: impl Fn(&PortName) -> bool,
) -> Option<BTreeMap<PortName, ConstValue>> {
    let node = &flat.nodes[i];
    let mut out = BTreeMap::new();
    for (port, v) in node.inputs.iter().filter(|(p, _)| select(p)) {
        let FIn::Const(value) = v else { return None };
        if t.runs_over(i, port) {
            return None;
        }
        out.insert(port.clone(), interpret(t.input_type(i, port), value));
    }
    for p in
        node.spec.inputs.iter().filter(|p| {
            p.variadic.is_none() && select(&p.name) && !node.inputs.contains_key(&p.name)
        })
    {
        if let Some(d) = &p.default {
            out.insert(p.name.clone(), interpret(t.input_type(i, &p.name), d));
        }
    }
    Some(out)
}

/// The plan node a folder sees: the node as it would run, with constant inputs.
fn probe(flat: &Flat, t: &Typed, i: Idx, inputs: &BTreeMap<PortName, ConstValue>) -> PlanNode {
    let node = &flat.nodes[i];
    PlanNode {
        path: node.path.clone(),
        ty: node.ty.clone(),
        spec: node.spec.clone(),
        inputs: inputs
            .iter()
            .map(|(p, v)| (p.clone(), PlanInput::Const(v.clone())))
            .collect(),
        coercions: BTreeMap::new(),
        output_types: t.outs[i].clone(),
        key: None,
        hash: CacheKey([0; 32]),
        exec: ExecTarget::Rust {
            entry: rust_entry(&node.spec).unwrap_or_default().to_owned(),
        },
        resources: ResolvedResources::default(),
        effect: None,
    }
}
