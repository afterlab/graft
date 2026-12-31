//! The steps of `docs/contracts/core-api.md` §5 over one scope (the root, or a flow body).

use crate::assemble::{self, Built};
use crate::flat::{Facts, Flat, FlowInfo};
use crate::prune::{self, Tgt};
use crate::{Ctx, State, assets, check, fold, inline, maps, modes, seeds, sizes};
use graft_types::{PortName, SubgraphId};
use std::collections::BTreeMap;

pub(crate) fn run(cx: &Ctx<'_>, st: &mut State, mut flat: Flat, tgts: &[Tgt]) -> Built {
    modes::drop_muted(&mut flat);
    prune::keep_reachable(&mut flat, tgts);
    prune::report_needed(&mut flat, &mut st.diags);
    let mut tgts = tgts.to_vec();
    assets::nodes(cx, st, &mut flat, &mut tgts);
    let mut typed = check::run(cx, st, &mut flat);
    check::hidden_targets(&mut st.diags, &flat, &tgts);
    let written = assets::written(cx, &flat);
    seeds::resolve(cx, st, &mut flat, &typed);
    let (failed, folded) = fold::run(cx, &mut flat, &typed, &tgts);
    prune::keep_reachable(&mut flat, &tgts);
    fold::report(st, &flat, failed);
    assets::prompts(cx, st, &mut flat, &mut typed, &mut tgts, &written);
    check::left_empty(&mut st.diags, &flat, &typed);
    sizes::exact(cx, &mut flat, &mut typed);
    let groups = maps::group(&flat, &typed);
    let mut built = assemble::build(cx, st, &flat, &typed, &groups, &tgts);
    built.folded = fold::needed(&flat, &folded);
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
