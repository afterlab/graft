//! The steps of `docs/contracts/core-api.md` §5 over one scope (the root, or a flow body).

use crate::assemble::{self, Built};
use crate::flat::{FNode, Facts, Flat, FlowInfo, Idx};
use crate::prune::{self, Tgt};
use crate::{Ctx, State, assets, check, fold, inline, maps, modes, seeds, sizes, unproven, unused};
use graft_graph::NodeMode;
use graft_types::{PortName, SubgraphId};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn run(cx: &Ctx<'_>, st: &mut State, mut flat: Flat, tgts: &[Tgt]) -> Built {
    modes::drop_muted(&mut flat);
    unused::off_so_far(&mut flat, unused::muted);
    prune::keep_reachable(&mut flat, tgts);
    unused::off_so_far(&mut flat, |_, _| "no output of this run needs it".into());
    prune::report_needed(&mut flat, &mut st.diags);
    let mut tgts = tgts.to_vec();
    let asked: Vec<Idx> = (0..flat.nodes.len())
        .filter(|&i| flat.nodes[i].alive)
        .collect();
    assets::nodes(cx, st, &mut flat, &mut tgts);
    let mut typed = check::run(cx, st, &mut flat);
    // A node that is gone by now stands on a cycle or became the files of its asset, unless it only hands on.
    let on = |n: &FNode| n.alive || n.mode == NodeMode::Bypass;
    let (before, gone): (BTreeSet<Idx>, BTreeSet<Idx>) =
        asked.into_iter().partition(|&i| on(&flat.nodes[i]));
    for i in gone {
        let o = &flat.nodes[i].origin;
        let place = (o.scope.clone(), o.node.clone());
        st.parts.used.insert((place, None));
    }
    check::hidden_targets(&mut st.diags, &flat, &tgts);
    let written = assets::written(cx, &flat);
    seeds::resolve(cx, st, &mut flat, &typed);
    let (failed, folded) = fold::run(cx, st, &mut flat, &typed, &tgts);
    prune::keep_reachable(&mut flat, &tgts);
    let worked_out = fold::needed(&flat, &folded, &tgts);
    unused::settle(st, &mut flat, &tgts, &before, &worked_out);
    fold::report(st, &flat, &failed);
    let failed = failed.iter().map(|f| f.node).collect();
    unproven::find(cx, st, &flat, &typed, &failed);
    assets::prompts(cx, st, &mut flat, &mut typed, &mut tgts, &written);
    check::left_empty(&mut st.diags, &flat, &typed);
    sizes::exact(cx, &mut flat, &mut typed);
    let groups = maps::group(&flat, &typed);
    let mut built = assemble::build(cx, st, &flat, &typed, &groups, &tgts);
    built.folded = (worked_out.iter())
        .map(|i| flat.nodes[*i].path.clone())
        .collect();
    built
}

/// A flow node's body: inlined with its inputs as region parameters, compiled for its outputs (and
/// the output nodes inside it). `facts` is what the caller knows about the values bound to the
/// parameters, so capabilities and model sets flow into the body as they do through links.
pub(crate) fn body(
    cx: &Ctx<'_>,
    st: &mut State,
    info: &FlowInfo,
    sg: &SubgraphId,
    path: &str,
    facts: BTreeMap<PortName, Facts>,
) -> Built {
    let mut flat = inline::body(cx, info, sg, path);
    flat.param_facts = facts;
    let tgts = prune::body_targets(&flat);
    run(cx, st, flat, &tgts)
}
