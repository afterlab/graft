//! The steps of `docs/contracts/core-api.md` §5 over one scope (the root, or a flow body).

use crate::assemble::{self, Built};
use crate::flat::{Flat, FlowInfo};
use crate::prune::{self, Tgt};
use crate::{check, fold, inline, maps, modes, seeds, Ctx, State};
use leaxer_types::SubgraphId;

pub(crate) fn run(cx: &Ctx<'_>, st: &mut State, mut flat: Flat, tgts: &[Tgt]) -> Built {
    modes::drop_muted(&mut flat);
    prune::keep_reachable(&mut flat, tgts);
    let typed = check::run(cx, st, &mut flat);
    seeds::resolve(cx, st, &mut flat, &typed);
    fold::run(cx, &mut flat, &typed, tgts);
    prune::keep_reachable(&mut flat, tgts);
    let groups = maps::group(&flat, &typed);
    assemble::build(cx, st, &flat, &typed, &groups, tgts)
}

/// A flow node's body: inlined with its inputs as region parameters, compiled for its outputs (and
/// the output nodes inside it).
pub(crate) fn body(cx: &Ctx<'_>, st: &mut State, info: &FlowInfo, sg: &SubgraphId, path: &str) -> Built {
    let flat = inline::body(cx, &mut st.diags, info, sg, path);
    let tgts = prune::body_targets(&flat);
    run(cx, st, flat, &tgts)
}
