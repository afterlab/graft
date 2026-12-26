//! The Rust node implementations and the table that finds them by manifest entry id.

mod choice;
mod json;
mod list;
mod logic;
mod math;
mod preview;
mod prim;
mod strings;
mod svg;
mod text;

use crate::args::Args;
use crate::manifest::std_manifest;
use crate::value::{NodeError, Outputs, RValue, RunFn, RustCtx, RustNode, WantFn};
use graft_types::*;
use std::{collections::BTreeMap, sync::LazyLock};

/// Every implemented entry of `graft.std`.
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
    ("std.clamp", logic::clamp, None),
    ("std.and", logic::and, None),
    ("std.or", logic::or, None),
    ("std.not", logic::not, None),
    ("std.xor", logic::xor, None),
    ("std.string_replace", strings::replace, None),
    ("std.regex_match", strings::regex_match, None),
    ("std.regex_extract", strings::regex_extract, None),
    ("std.trim", strings::trim, None),
    ("std.split", strings::split, None),
    ("std.join", strings::join, None),
    ("std.case", strings::case, None),
    ("std.path_join", strings::path_join, None),
    ("std.path_stem", strings::path_stem, None),
    ("std.path_parent", strings::path_parent, None),
    ("std.path_extension", strings::path_extension, None),
    ("std.path_name", strings::path_name, None),
    ("std.make_list", list::make_list, None),
    ("std.list_index", list::list_index, None),
    ("std.list_length", list::list_length, None),
    ("std.preview_text", preview::preview_text, None),
    ("std.preview_any", preview::preview_any, None),
    ("std.json_value", json::json_value, None),
    ("std.svg_to_png", svg::svg_to_png, None),
];

static TABLE: LazyLock<BTreeMap<&'static str, RustNode>> = LazyLock::new(|| {
    let manifest = std_manifest();
    IMPLS
        .iter()
        .map(|&(entry, run, want)| {
            let spec = manifest
                .nodes
                .iter()
                .find(|n| {
                    n.implementations
                        .iter()
                        .any(|i| i.worker == WorkerKind::Rust && i.entry == entry)
                })
                .unwrap_or_else(|| panic!("the std manifest has no node for entry {entry}"));
            (
                entry,
                RustNode {
                    spec: spec.clone(),
                    run,
                    want,
                },
            )
        })
        .collect()
});

/// Look up the implementation for a Rust entry id from a manifest `ImplSpec`. `flow.*` entries are
/// executed by the engine's regions and have none here.
pub fn node(entry: &str) -> Option<&'static RustNode> {
    TABLE.get(entry)
}
