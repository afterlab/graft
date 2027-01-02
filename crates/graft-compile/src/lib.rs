//! Compiler: document → executable [`Plan`] (`docs/contracts/core-api.md` §5–§6). Steps, each its
//! own module: resolve and override (`prepare`, `inline`) → inline subgraphs and resolve named wires
//! (Set/Get become direct links, `inline`) → modes
//! (`modes`) → type and capability check (`check`) → seeds and `auto` constants (`seeds`) → constant
//! folding (`fold`) → pruning (`prune`) → what the constants leave out of the run (`unused`) and what only the run decides (`unproven`) → names of assets (`assets`; its nodes are put in before the type check) → exact output sizes (`sizes`) → implicit-map lifting (`maps`) →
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
mod unproven;
mod unused;

pub use assets::{AssetSource, NoAssets};
pub use files::{InputDir, KnownHashes};
pub use hash::element_key;
pub use key::*;
pub use plan::*;
pub use print::short_key;
pub use seed_state::{JsonSeedState, TakenSeeds};

use graft_graph::{Diagnostics, GraphDoc, Loader, NotRun, Scope, SpecSource, Unproven};
use graft_types::*;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, HashMap},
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
    /// The input of a call around it that holds the value, when it is not its own.
    pub place: Option<(Scope, InPortRef)>,
}

#[derive(Default)]
pub(crate) struct State {
    pub diags: diags::Diags,
    pub seeds: BTreeMap<NodePath, u64>,
    pub edits: Vec<Edit>,
    pub assets: graft_graph::AssetReport,
    pub parts: unused::Parts,
    pub unproven: Vec<Unproven>,
}

/// What a compile found out about a run, also when there is no plan.
pub struct Examined {
    pub plan: Result<Plan, Diagnostics>,
    pub assets: graft_graph::AssetReport,
    /// The paths of the nodes that would run, in order; those worked out beforehand first.
    pub runs: Vec<String>,
    /// How many of `runs` were worked out beforehand: they are in no plan.
    pub worked_out: usize,
    /// What there is of the nodes when there is no plan.
    pub stopped: Body,
    pub not_run: Vec<NotRun>,
    /// What only the run can show.
    pub unproven: Vec<Unproven>,
    /// The environments its Python nodes run in.
    pub environments: BTreeSet<String>,
    parts: unused::Parts,
}

impl Examined {
    /// Whether the run takes this node of the document, in one of its calls at least.
    pub fn takes(&self, scope: &Scope, node: &NodeId) -> bool {
        (self.parts.used).contains(&((scope.clone(), node.clone()), None))
    }

    /// Who leaves this node, or this input of it, out of the run although a target is linked to it ("n_switch takes
    /// values.0"). `None` too where one call of a subgraph takes it.
    pub fn left(&self, scope: &Scope, node: &NodeId, port: Option<&PortName>) -> Option<&str> {
        let place = (scope.clone(), node.clone());
        let of = |port: Option<PortName>| {
            let spot = (place.clone(), port);
            (self.parts.left.get(&spot)).filter(|_| !self.parts.used.contains(&spot))
        };
        let whole = of(None);
        let found = whole.or_else(|| of(Some(port?.clone())));
        found.map(String::as_str)
    }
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
    let found = examine(doc, specs, opts, assets);
    (found.plan, found.assets)
}

/// [`compile_with`], and what it found out about the run on the way.
pub fn examine(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    opts: &CompileOptions<'_>,
    assets: &dyn AssetSource,
) -> Examined {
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
    let mut found = Examined {
        plan: Err(Diagnostics::default()),
        assets: st.assets.clone(),
        runs: built.folded.iter().map(|p| p.0.clone()).collect(),
        worked_out: built.folded.len(),
        stopped: Body::default(),
        not_run: std::mem::take(&mut st.parts.off),
        unproven: std::mem::take(&mut st.unproven),
        environments: BTreeSet::new(),
        parts: unused::Parts::default(),
    };
    built
        .body
        .in_order(&mut found.runs, &mut found.environments);
    if st.diags.has_errors() {
        let mut errors = st.diags.take(&st.parts.placed);
        errors.label_ports(doc, specs);
        errors.give_ids(doc);
        found.plan = Err(errors);
        found.stopped = built.body;
        found.parts = st.parts;
        return found;
    }
    let resolved = resolved::apply((*cx.doc).clone(), &st.edits, &mut st.diags);
    let Body {
        nodes,
        regions,
        outputs,
        given: _,
    } = built.body;
    let mut diagnostics = st.diags.take(&st.parts.placed);
    diagnostics.label_ports(doc, specs);
    diagnostics.give_ids(doc);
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
        assets: st.assets,
        reads: cx.opts.files.reads(),
    };
    found.plan = Ok(plan);
    found.parts = st.parts;
    found
}
