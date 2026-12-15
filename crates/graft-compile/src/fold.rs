//! Step 7: constant folding through the `Folder` hook (`graft-std`): a `pure` Rust node whose
//! inputs are all constant runs now and its outputs become constants. Lazy inputs (`Switch`) whose
//! selector is constant keep only the selected input (`Folder::want`), so the rest can be pruned.

use crate::check::Typed;
use crate::flat::{DocRef, FIn, Flat, Idx};
use crate::interp::interpret;
use crate::prune::Tgt;
use crate::{Ctx, ExecTarget, PlanInput, PlanNode, ResolvedResources, State};
use graft_graph::{FlowKind, Input, flow_body};
use graft_types::*;
use std::collections::{BTreeMap, BTreeSet};

/// A node the folder could not run: reported by [`report`] only if something still reads it.
pub(crate) type Failure = (Idx, String);

/// A folded node and the nodes that read it, in fold (topological) order.
pub(crate) type Folded = (Idx, Vec<Idx>);

pub(crate) fn run(
    cx: &Ctx<'_>,
    flat: &mut Flat,
    t: &Typed,
    tgts: &[Tgt],
) -> (Vec<Failure>, Vec<Folded>) {
    let (mut failures, mut folded) = (Vec::new(), Vec::new());
    let targets: BTreeSet<Idx> = tgts
        .iter()
        .filter_map(|g| if let Tgt::Node(i) = g { Some(*i) } else { None })
        .collect();
    let consumers = flat.consumers();
    for &i in &t.order {
        flat.settle(i);
        if flat.nodes[i].alive {
            if_branch(cx, flat, i);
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
            flat.nodes[i]
                .inputs
                .retain(|p, _| !lazy.contains(p.base()) || keep.contains(p));
        }
        let node = &flat.nodes[i];
        if !node.spec.pure || targets.contains(&i) {
            continue;
        }
        let Some(inputs) = constants(flat, t, i, |_| true) else {
            continue;
        };
        let outs = match cx.opts.folder.fold(&probe(flat, t, i, &inputs), &inputs) {
            Ok(Some(outs)) => outs,
            Ok(None) => continue,
            Err(why) => {
                failures.push((i, why));
                continue;
            }
        };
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

/// The paths of the folded nodes something alive still reads, directly or through other folded nodes.
pub(crate) fn needed(flat: &Flat, folded: &[Folded]) -> Vec<crate::NodePath> {
    let mut need: BTreeSet<Idx> = BTreeSet::new();
    for (i, readers) in folded.iter().rev() {
        if readers
            .iter()
            .any(|r| flat.nodes[*r].alive || need.contains(r))
        {
            need.insert(*i);
        }
    }
    need.into_iter()
        .map(|i| flat.nodes[i].path.clone())
        .collect()
}

/// Reports the failures of nodes that survived pruning: a `Switch` that does not select a node's
/// output never reads it, so that node's failure is no error of the graph.
pub(crate) fn report(st: &mut State, flat: &Flat, failures: Vec<Failure>) {
    if st.diags.has_errors() {
        return; // a node with a missing input fails to run for that reason; one error is enough
    }
    for (i, why) in failures.into_iter().filter(|(i, _)| flat.nodes[*i].alive) {
        let node = &flat.nodes[i];
        st.diags
            .error("fold.failed", why, &node.origin, &node.path, None);
    }
}

/// An `If` with a constant `cond` reads only what the chosen body reads, so the other branch's
/// exclusive upstream is pruned.
fn if_branch(cx: &Ctx<'_>, flat: &mut Flat, i: Idx) {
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
    flat.nodes[i]
        .inputs
        .retain(|p, _| p.as_str() == "cond" || used.contains(p));
}

/// The Rust entry of a node that runs in-process.
pub(crate) fn rust_entry(spec: &NodeSpec) -> Option<&str> {
    spec.implementations
        .iter()
        .find(|s| s.worker == WorkerKind::Rust)
        .map(|s| s.entry.as_str())
}

/// Every selected input as a typed constant (spec defaults included); `None` if one is a link.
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
        exec: ExecTarget::Rust {
            entry: rust_entry(&node.spec).unwrap_or_default().to_owned(),
        },
        resources: ResolvedResources::default(),
        effect: None,
    }
}
