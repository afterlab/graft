//! Compiler: document → executable [`Plan`] (`docs/contracts/core-api.md` §5–§6). Steps, each its
//! own module: resolve and override (`prepare`, `inline`) → inline subgraphs (`inline`) → modes
//! (`modes`) → type and capability check (`check`) → seeds and `auto` constants (`seeds`) → constant
//! folding (`fold`) → pruning (`prune`) → implicit-map lifting (`maps`) → plan assembly with cache
//! keys and placement (`assemble`, `hash`, `place`). Flow bodies run the same steps (`pipeline`).

mod assemble;
mod check;
mod diags;
mod files;
mod flat;
mod fold;
mod hash;
mod inline;
mod interp;
mod key;
mod maps;
mod modes;
mod pipeline;
mod place;
mod plan;
mod prepare;
mod print;
mod prune;
mod resolved;
mod seed_state;
mod seeds;

pub use files::{hash as sha256_file, InputDir, InputFiles};
pub use hash::element_key;
pub use key::*;
pub use plan::*;
pub use print::short_key;
pub use seed_state::JsonSeedState;
pub use seeds::SEED_LIMIT;

use graft_graph::{Diagnostics, GraphDoc, Scope, SpecSource};
use graft_types::*;
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

/// Persisted increment state per (graph id, node path). The CLI shares the app's store
/// ([`JsonSeedState`] over `<data>/seed-state.json`).
pub trait SeedState: Send + Sync {
    /// The value an `increment` seed takes next: `start` the first time (or after `start` changed),
    /// then one past the last committed value.
    fn next(&self, graph: &str, path: &NodePath, start: u64) -> u64;
    /// Records the seeds a job ran with (the engine calls it when the job starts).
    fn commit(&self, graph: &str, seeds: &BTreeMap<NodePath, u64>);
}

/// Resolves a model reference to its hash, size and detected architecture.
pub trait ModelResolver: Send + Sync {
    fn resolve(&self, model: &ModelRef) -> Option<ResolvedModel>;
    /// For a missing model a plugin declares: how to download it (`graft models download <plugin> <id>`).
    fn download_hint(&self, model: &ModelRef) -> Option<String> {
        let _ = model;
        None
    }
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

/// Pure Rust nodes the compiler may fold (implemented by `graft-std`).
pub trait Folder: Send + Sync {
    /// The node's outputs for these constant inputs, `Ok(None)` to leave it to run time, or why the
    /// node cannot run with these inputs (reported as `fold.failed` on the node).
    fn fold(&self, node: &PlanNode, inputs: &BTreeMap<PortName, ConstValue>) -> Result<Option<BTreeMap<PortName, ConstValue>>, String>;
    /// For nodes with lazy inputs: given the constant eager inputs, the lazy inputs that will be read
    /// (the rest are pruned). `None` keeps them all.
    fn want(&self, node: &PlanNode, eager: &BTreeMap<PortName, ConstValue>) -> Option<Vec<PortName>> {
        let _ = (node, eager);
        None
    }
}

/// Folds nothing (a compile without `graft-std`).
pub struct NoFolding;

impl Folder for NoFolding {
    fn fold(&self, _: &PlanNode, _: &BTreeMap<PortName, ConstValue>) -> Result<Option<BTreeMap<PortName, ConstValue>>, String> {
        Ok(None)
    }
}

pub struct CompileOptions<'a> {
    pub targets: Targets,
    /// Interface overrides by interface input name (`RunRequest.inputs`).
    pub inputs: BTreeMap<PortName, serde_json::Value>,
    /// Constant overrides on root nodes (`RunRequest.set`, CLI `--set node:port=value`).
    pub set: Vec<(InPortRef, serde_json::Value)>,
    pub seeds: &'a dyn SeedState,
    /// For "run N times": increments advance per run.
    pub run_index: u32,
    pub models: &'a dyn ModelResolver,
    /// Content hashes of input files: every `File` constant is hashed, and the hash enters its key.
    pub files: &'a dyn InputFiles,
    pub folder: &'a dyn Folder,
    /// Implementation hash per plugin (plugin version + code hash + environment lock hash).
    pub impl_hashes: &'a BTreeMap<PluginName, String>,
    /// The worker environment of each Python plugin (from the supervisor's plan). A Python node whose
    /// plugin has none cannot be placed.
    pub environments: &'a BTreeMap<PluginName, String>,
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

/// Shared by every step of one compile.
pub(crate) struct Ctx<'a> {
    /// The working copy (migrated, overrides applied).
    pub doc: Arc<GraphDoc>,
    pub specs: &'a dyn SpecSource,
    pub opts: &'a CompileOptions<'a>,
    models: RefCell<HashMap<ModelRef, Option<ResolvedModel>>>,
}

impl Ctx<'_> {
    /// A model reference resolved once per compile.
    pub fn model(&self, m: &ModelRef) -> Option<ResolvedModel> {
        if let Some(hit) = self.models.borrow().get(m) {
            return hit.clone();
        }
        let r = self.opts.models.resolve(m);
        self.models.borrow_mut().insert(m.clone(), r.clone());
        r
    }
}

/// A constant the compiler fixed in a user-document node (a seed, an `auto` value).
pub(crate) struct Edit {
    pub scope: Scope,
    pub node: NodeId,
    pub port: PortName,
    pub value: serde_json::Value,
}

#[derive(Default)]
pub(crate) struct State {
    pub diags: diags::Diags,
    pub seeds: BTreeMap<NodePath, u64>,
    pub edits: Vec<Edit>,
}

/// Compiles a document into a plan. Errors come back as diagnostics (the warnings with them); a plan
/// carries its warnings.
pub fn compile(doc: &GraphDoc, specs: &dyn SpecSource, opts: &CompileOptions<'_>) -> Result<Plan, Diagnostics> {
    let mut st = State::default();
    let mut work = doc.clone();
    prepare::prepare(&mut work, specs, opts, &mut st.diags);
    let cx = Ctx { doc: Arc::new(work), specs, opts, models: RefCell::default() };
    let flat = inline::root(&cx);
    let tgts = prune::root_targets(&flat, &opts.targets, &mut st.diags);
    let built = pipeline::run(&cx, &mut st, flat, &tgts);
    if st.diags.has_errors() {
        let mut errors = st.diags.take();
        errors.label_ports(doc, specs);
        return Err(errors);
    }
    let resolved = resolved::apply((*cx.doc).clone(), &st.edits, &mut st.diags);
    let Body { nodes, regions, outputs } = built.body;
    let mut diagnostics = st.diags.take();
    diagnostics.label_ports(doc, specs);
    Ok(Plan { graph_id: doc.id.clone(), nodes, regions, outputs, resolved, seeds: st.seeds, diagnostics, folded: built.folded })
}
