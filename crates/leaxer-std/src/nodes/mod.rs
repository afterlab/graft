//! The Rust node implementations and the table that finds them by manifest entry id.

mod choice;
mod list;
mod math;
mod preview;
mod prim;
mod text;

use crate::args::Args;
use crate::manifest::std_manifest;
use crate::value::{NodeError, Outputs, RValue, RustCtx, RustNode};
use leaxer_types::*;
use std::{collections::BTreeMap, sync::LazyLock};

type RunFn = fn(&RustCtx<'_>, &Args<'_>) -> Result<Outputs, NodeError>;
type WantFn = fn(&Args<'_>) -> Vec<PortName>;

struct Prim {
    spec: NodeSpec,
    run: RunFn,
    want: Option<WantFn>,
}

impl RustNode for Prim {
    fn spec(&self) -> &NodeSpec {
        &self.spec
    }

    fn run(&self, ctx: &RustCtx<'_>, inputs: BTreeMap<PortName, RValue>) -> Result<Outputs, NodeError> {
        if (ctx.cancelled)() {
            return Err(NodeError::Cancelled);
        }
        (self.run)(ctx, &Args(&inputs))
    }

    fn want(&self, eager: &BTreeMap<PortName, RValue>) -> Vec<PortName> {
        self.want.map_or_else(Vec::new, |w| w(&Args(eager)))
    }
}

/// Every implemented entry of `leaxer.std`.
const IMPLS: &[(&str, RunFn, Option<WantFn>)] = &[
    ("std.int", prim::identity, None),
    ("std.float", prim::identity, None),
    ("std.string", prim::identity, None),
    ("std.bool", prim::identity, None),
    ("std.seed", prim::seed, None),
    ("std.string_template", text::template, None),
    ("std.string_concat", text::concat, None),
    ("std.wildcard", text::wildcard, None),
    ("std.random_choice", choice::random_choice, None),
    ("std.switch", list::switch, Some(list::switch_want)),
    ("std.math", math::math, None),
    ("std.compare", math::compare, None),
    ("std.make_list", list::make_list, None),
    ("std.list_index", list::list_index, None),
    ("std.list_length", list::list_length, None),
    ("std.preview_text", preview::preview_text, None),
    ("std.preview_any", preview::preview_any, None),
];

static TABLE: LazyLock<BTreeMap<&'static str, Prim>> = LazyLock::new(|| {
    let manifest = std_manifest();
    IMPLS
        .iter()
        .map(|&(entry, run, want)| {
            let spec = manifest
                .nodes
                .iter()
                .find(|n| n.implementations.iter().any(|i| i.worker == WorkerKind::Rust && i.entry == entry))
                .unwrap_or_else(|| panic!("the std manifest has no node for entry {entry}"));
            (entry, Prim { spec: spec.clone(), run, want })
        })
        .collect()
});

/// Look up the implementation for a Rust entry id from a manifest `ImplSpec`. `flow.*` entries are
/// executed by the engine's regions and have none here.
pub fn node(entry: &str) -> Option<&'static dyn RustNode> {
    TABLE.get(entry).map(|p| p as &dyn RustNode)
}
