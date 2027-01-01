//! Compiler: document → executable [`Plan`] (`docs/contracts/core-api.md` §5–§6). Steps, each its
//! own module: resolve and override (`prepare`, `inline`) → inline subgraphs and resolve named wires
//! (Set/Get become direct links, `inline`) → modes
//! (`modes`) → type and capability check (`check`) → seeds and `auto` constants (`seeds`) → constant
//! folding (`fold`) → pruning (`prune`) → names of assets (`assets`; its nodes are put in before the type check) → exact output sizes (`sizes`) → implicit-map lifting (`maps`) →
//! plan assembly with cache keys and placement (`assemble`, `hash`, `place`). Flow bodies run the same steps (`pipeline`).

mod assemble;
mod assets;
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
mod sizes;

pub use assets::{AssetSource, NoAssets};
pub use files::{InputDir, KnownHashes};
pub use hash::element_key;
pub use key::*;
pub use plan::*;
pub use print::short_key;
pub use seed_state::JsonSeedState;

use graft_graph::{Diagnostics, GraphDoc, Loader, Scope, SpecSource};
use graft_types::*;
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

/// Resolves a model reference to its hash, size and detected architecture.
pub trait ModelResolver: Send + Sync {
    fn resolve(&self, model: &ModelRef) -> Option<ResolvedModel>;
    /// Whether the installed file is of an architecture (`graft_graph::ModelTypes::fits`).
    fn fits(&self, model: &ModelRef, arch: &ArchId) -> Option<bool> {
        let _ = (model, arch);
        None
    }
    /// The architecture of the file for this loader (see [`graft_graph::ModelTypes::arch_for`]).
    fn arch_for(&self, model: &ModelRef, loader: &Loader) -> Option<ArchId> {
        let _ = loader;
        self.resolve(model)
            .and_then(|r| r.arch)
            .or_else(|| model.arch.clone())
    }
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
    fn fold(
        &self,
        node: &PlanNode,
        inputs: &BTreeMap<PortName, ConstValue>,
    ) -> Result<Option<BTreeMap<PortName, ConstValue>>, String>;
    /// For nodes with lazy inputs: given the constant eager inputs, the lazy inputs that will be read
    /// (the rest are pruned). `None` keeps them all.
    fn want(
        &self,
        node: &PlanNode,
        eager: &BTreeMap<PortName, ConstValue>,
    ) -> Option<Vec<PortName>> {
        let _ = (node, eager);
        None
    }
}

pub struct CompileOptions<'a> {
    pub targets: Targets,
    /// Interface overrides by interface input name (`RunRequest.inputs`).
    pub inputs: BTreeMap<PortName, serde_json::Value>,
    /// Constant overrides on root nodes (`RunRequest.set`, CLI `--set node:port=value`).
    pub set: Vec<(InPortRef, serde_json::Value)>,
    pub seeds: &'a JsonSeedState,
    /// For "run N times": increments advance per run.
    pub run_index: u32,
    pub models: &'a dyn ModelResolver,
    /// Content hashes of input files: every `File` constant is hashed, and the hash enters its key.
    pub files: &'a InputDir,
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
    pub assets: &'a dyn AssetSource,
    /// The assets of the document's table that were looked up.
    pub found: RefCell<BTreeMap<String, Arc<assets::Found>>>,
}

/// The resolver as the graph crate reads models.
pub(crate) struct Types<'a>(pub &'a dyn ModelResolver);

impl graft_graph::ModelTypes for Types<'_> {
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId> {
        let found = self.0.resolve(model).and_then(|r| r.arch);
        found.or_else(|| model.arch.clone())
    }
    fn fits(&self, model: &ModelRef, arch: &ArchId) -> Option<bool> {
        self.0.fits(model, arch)
    }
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
    pub assets: graft_graph::AssetReport,
}

/// Compiles a document into a plan. Errors come back as diagnostics (the warnings with them); a plan
/// carries its warnings.
pub fn compile(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    opts: &CompileOptions<'_>,
) -> Result<Plan, Diagnostics> {
    compile_with(doc, specs, opts, &NoAssets).0
}

/// [`compile`] with a library of assets. The report says what each name of the workflow's table became, also when there is
/// no plan.
pub fn compile_with(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    opts: &CompileOptions<'_>,
    assets: &dyn AssetSource,
) -> (Result<Plan, Diagnostics>, graft_graph::AssetReport) {
    let mut st = State::default();
    let mut work = doc.clone();
    prepare::prepare(&mut work, specs, opts, &mut st.diags);
    let cx = Ctx {
        doc: Arc::new(work),
        specs,
        opts,
        models: RefCell::default(),
        assets,
        found: RefCell::default(),
    };
    let flat = inline::root(&cx);
    let tgts = prune::root_targets(&flat, &opts.targets, &mut st.diags);
    let built = pipeline::run(&cx, &mut st, flat, &tgts);
    if st.diags.has_errors() {
        let mut errors = st.diags.take();
        errors.label_ports(doc, specs);
        return (Err(errors), st.assets);
    }
    let resolved = resolved::apply((*cx.doc).clone(), &st.edits, &mut st.diags);
    let Body {
        nodes,
        regions,
        outputs,
    } = built.body;
    let mut diagnostics = st.diags.take();
    diagnostics.label_ports(doc, specs);
    let plan = Plan {
        graph_id: doc.id.clone(),
        nodes,
        regions,
        outputs,
        resolved,
        seeds: st.seeds,
        seeds_given: !cx.opts.seeds.given().is_empty(),
        diagnostics,
        folded: built.folded,
        assets: st.assets.clone(),
    };
    (Ok(plan), st.assets)
}
