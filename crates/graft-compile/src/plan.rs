//! The executable plan handed to the engine (`docs/contracts/core-api.md` §5).

use crate::CacheKey;
use graft_graph::{Diagnostics, GraphDoc};
use graft_types::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

/// `n_samp`, or `n_call/n_inner` for an inlined subgraph node, `n_map[3]/n_x` inside a region.
#[derive(
    Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(transparent)]
pub struct NodePath(pub String);

impl fmt::Display for NodePath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

pub(crate) type PlanNodeIdx = usize;
pub(crate) type RegionIdx = usize;

#[derive(Clone, Debug)]
pub struct Plan {
    pub graph_id: String,
    /// Topologically ordered.
    pub nodes: Vec<PlanNode>,
    pub regions: Vec<Region>,
    pub outputs: Vec<PlanOutput>,
    /// The user graph with overrides applied, every seed fixed and every `auto` constant resolved
    /// (written into manifests).
    pub resolved: GraphDoc,
    /// Resolved seeds by node path (`path:port` when a node has several seed inputs).
    pub seeds: BTreeMap<NodePath, u64>,
    /// The seeds are those of an earlier run (`JsonSeedState::of_run`): increments do not move on with them.
    pub seeds_given: bool,
    /// Warnings and infos only (errors fail the compile).
    pub diagnostics: Diagnostics,
    /// Root nodes the compiler evaluated (constant folding) whose values the plan reads: they never
    /// run, and the engine reports them finished.
    pub folded: Vec<NodePath>,
    /// The assets the run uses, and what each became.
    pub assets: graft_graph::AssetReport,
    /// The files and folders the run may read, for a workflow that came from elsewhere.
    pub reads: Option<std::sync::Arc<graft_types::Reach>>,
}

/// The nodes of one region body (or of a whole plan): topologically ordered, with the regions their
/// `ExecTarget::Region` indices point at and the outputs the body hands back.
#[derive(Clone, Debug, Default)]
pub struct Body {
    pub nodes: Vec<PlanNode>,
    pub regions: Vec<Region>,
    /// Region bodies: every output carries its name (a body interface output, or `out<k>` of a lifted
    /// implicit map).
    pub outputs: Vec<PlanOutput>,
    /// The outputs of a region body that no node makes: a constant, or a parameter that is handed on.
    pub given: Vec<(PortName, PlanInput)>,
}

impl Body {
    /// The paths of its nodes in the order they run, a flow node before its body, and the environments they need.
    pub(crate) fn in_order(&self, runs: &mut Vec<String>, environments: &mut BTreeSet<String>) {
        for n in &self.nodes {
            // A lifted map is no node of the workflow: its members are.
            if !n.path.0.ends_with("[map]") {
                runs.push(n.path.0.clone());
            }
            match &n.exec {
                ExecTarget::Rust { .. } => {}
                ExecTarget::Worker { env, .. } => drop(environments.insert(env.clone())),
                ExecTarget::Region(r) => {
                    let region = &self.regions[*r];
                    region.body.in_order(runs, environments);
                    if let RegionKind::If { otherwise, .. } = &region.kind {
                        otherwise.in_order(runs, environments);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct PlanNode {
    pub path: NodePath,
    /// The installed version the node resolved to (`graft.core@1.2/Sampler` for a document written
    /// against 1.0).
    pub ty: NodeTypeRef,
    pub spec: Arc<NodeSpec>,
    /// Every input the node reads, spec defaults included, constants interpreted against the port type.
    pub inputs: BTreeMap<PortName, PlanInput>,
    /// Links that need a conversion on the way in (`IntToFloat`, `SeedToInt`, `IntToSeed`).
    pub coercions: BTreeMap<PortName, Coercion>,
    pub output_types: BTreeMap<PortName, Type>,
    /// `None` for side-effect nodes, `cache: none` and everything that reads from them.
    pub key: Option<CacheKey>,
    /// What the key is made of (its code, its settings, the model files, everything before it), also where the result may not
    /// be cached. Inside a region it knows the region's parameters by name only: see [`Region::sources`].
    pub hash: CacheKey,
    pub exec: ExecTarget,
    pub resources: ResolvedResources,
    pub effect: Option<IdempotencyKey>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PlanInput {
    Const(ConstValue),
    Link {
        node: PlanNodeIdx,
        port: PortName,
    },
    /// Evaluated only when the node asks (Switch, If).
    Lazy(Box<PlanInput>),
    /// A region parameter (`$in:name` inside a body).
    RegionParam(PortName),
}

#[derive(Clone, Debug)]
pub enum ExecTarget {
    Rust {
        entry: String,
    },
    Worker {
        env: String,
        kind: WorkerKind,
        entry: String,
    },
    Region(RegionIdx),
}

#[derive(Clone, Debug, Default)]
pub struct ResolvedResources {
    pub device: Device,
    /// Model files this node needs resident (sha256), for swap-minimising order.
    pub models: Vec<Sha256>,
    pub model_bytes: u64,
    pub vram_hint_mb: Option<u32>,
    pub chain: bool,
}

#[derive(Clone, Debug)]
pub struct Region {
    pub kind: RegionKind,
    pub body: Body,
    /// Body parameter → outer value. A `Map` zips the parameters named in `over` (length 1
    /// broadcasts) and passes the others whole to every element.
    pub bindings: BTreeMap<PortName, PlanInput>,
    /// For each binding the hash of what gives its value.
    pub sources: BTreeMap<PortName, CacheKey>,
}

#[derive(Clone, Debug)]
pub enum RegionKind {
    Map {
        over: Vec<PortName>,
    },
    /// `count` is an input of the region node; `state_*` parameters are carried between iterations.
    Loop,
    /// `body` is the `then` branch. A constant `cond` leaves only the chosen branch: the other is
    /// empty and `chosen` says which one runs.
    If {
        otherwise: Box<Body>,
        chosen: Option<bool>,
    },
    /// The body's `attempt` and `seed` parameters are supplied per attempt (`seed + k`).
    Retry {
        on_exhausted: Exhausted,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exhausted {
    Fail,
    Last,
}

#[derive(Clone, Debug)]
pub struct PlanOutput {
    pub node: PlanNodeIdx,
    pub port: PortName,
    /// Interface output name when compiled for `Targets::Interface`, the output name in region bodies.
    pub name: Option<PortName>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IdempotencyKey(pub String);
