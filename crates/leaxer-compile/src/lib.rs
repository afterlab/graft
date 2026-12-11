//! Compiler: document → executable [`Plan`]. Steps (each its own module when implemented):
//! resolve → inline subgraphs → modes → type check → lift implicit maps → seeds → constant folding
//! → prune → cache keys → placement. See `docs/contracts/core-api.md` §Compile.

mod key;
mod plan;

pub use key::*;
pub use plan::*;

use leaxer_graph::{Diagnostics, GraphDoc, SpecSource};
use leaxer_types::*;
use std::collections::BTreeMap;

/// Persisted increment state per (graph id, node path). The CLI shares the app's store.
pub trait SeedState: Send + Sync {
    fn next(&self, graph: &str, path: &NodePath, start: u64) -> u64;
    fn commit(&self, graph: &str, seeds: &BTreeMap<NodePath, u64>);
}

/// Resolves a model reference to its hash, size and detected architecture.
pub trait ModelResolver: Send + Sync {
    fn resolve(&self, model: &ModelRef) -> Option<ResolvedModel>;
}

#[derive(Clone, Debug)]
pub struct ResolvedModel {
    pub sha256: Sha256,
    pub size: u64,
    pub arch: Option<ArchId>,
    /// Host path; never written into manifests.
    pub path: std::path::PathBuf,
    /// Registry capabilities (`encoder`, `decoder`, …); see `PortSpec.requires`.
    pub capabilities: Vec<String>,
}

/// Pure Rust nodes the compiler may fold (implemented by `leaxer-std`).
pub trait Folder: Send + Sync {
    fn fold(&self, node: &PlanNode, inputs: &BTreeMap<PortName, ConstValue>) -> Option<BTreeMap<PortName, ConstValue>>;
}

pub struct CompileOptions<'a> {
    pub targets: Targets,
    /// Interface overrides by interface input name.
    pub inputs: BTreeMap<PortName, serde_json::Value>,
    pub seeds: &'a dyn SeedState,
    /// For "run N times": increments advance per run.
    pub run_index: u32,
    pub models: &'a dyn ModelResolver,
    pub folder: &'a dyn Folder,
    /// Implementation hash per plugin (plugin version + code hash + environment lock hash).
    pub impl_hashes: &'a BTreeMap<PluginName, String>,
}

#[derive(Clone, Debug, Default)]
pub enum Targets {
    /// Every `output_node` node.
    #[default]
    AllOutputs,
    Nodes(Vec<NodePath>),
    /// The interface outputs.
    Interface,
}

pub fn compile(doc: &GraphDoc, specs: &dyn SpecSource, opts: &CompileOptions<'_>) -> Result<Plan, Diagnostics> {
    let _ = (doc, specs, opts);
    todo!("core lane: compiler")
}
