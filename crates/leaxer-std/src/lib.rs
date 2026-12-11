//! Rust primitive and control-flow nodes, run in-process so graphs of primitives never start
//! Python and the compiler can fold constants. Plugins `leaxer.std` and `leaxer.flow`.
//! Catalog: `docs/contracts/std-nodes.md`.

use leaxer_types::*;
use std::collections::BTreeMap;

pub const STD_PLUGIN: &str = "leaxer.std";
pub const FLOW_PLUGIN: &str = "leaxer.flow";

/// Opaque handle to a value that lives in a worker; Rust nodes may route it (Switch, ListIndex,
/// MakeList) without its bytes ever reaching the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HandleId(pub u64);

#[derive(Clone, Debug, PartialEq)]
pub enum RValue {
    Const(ConstValue),
    Handle { id: HandleId, ty: Type },
    List(Vec<RValue>),
}

/// Context for one Rust node execution.
pub struct RustCtx<'a> {
    pub node_path: &'a str,
    /// Configured wildcard bank folders.
    pub wildcard_dirs: &'a [std::path::PathBuf],
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
}

#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error("{0}")]
    Invalid(String),
    #[error("cancelled")]
    Cancelled,
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub trait RustNode: Send + Sync {
    fn spec(&self) -> &NodeSpec;
    /// Lazy inputs are absent from `inputs` until requested through `want`.
    fn run(&self, ctx: &RustCtx<'_>, inputs: BTreeMap<PortName, RValue>) -> Result<BTreeMap<PortName, RValue>, NodeError>;
    /// For lazy-input nodes: which lazy inputs to evaluate given the eager ones.
    fn want(&self, eager: &BTreeMap<PortName, RValue>) -> Vec<PortName> {
        let _ = eager;
        Vec::new()
    }
}

/// The `leaxer.std` manifest (Int, Float, String, Bool, Seed, StringTemplate, StringConcat,
/// Wildcard, RandomChoice, Switch, Math, Compare, MakeList, ListIndex, ListLength,
/// BatchToList/ListToBatch routing helpers are Python).
pub fn std_manifest() -> PluginManifest {
    todo!("core lane: std node specs")
}

/// The `leaxer.flow` manifest (Map, Loop, If, Retry) with `ports_from` bodies.
pub fn flow_manifest() -> PluginManifest {
    todo!("core lane: flow node specs")
}

/// Look up the implementation for a Rust entry id from a manifest `ImplSpec`.
pub fn node(entry: &str) -> Option<&'static dyn RustNode> {
    let _ = entry;
    todo!("core lane: Rust node table")
}

/// Wildcard expansion: `{a|b|c}` alternatives and `__bank__` references, ChaCha8 seeded from
/// (seed, node path, occurrence), recursion depth ≤ 8. Banks: one entry per line, `#` comments,
/// multi-line entries separated by a line `---`.
pub fn expand_wildcards(text: &str, seed: u64, node_path: &str, banks: &dyn Fn(&str) -> Option<Vec<String>>) -> Result<String, NodeError> {
    let _ = (text, seed, node_path, banks);
    todo!("core lane: wildcard engine")
}
