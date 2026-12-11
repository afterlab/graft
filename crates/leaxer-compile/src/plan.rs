//! The executable plan handed to the engine.

use crate::CacheKey;
use leaxer_graph::{Diagnostics, GraphDoc};
use leaxer_types::*;
use std::{collections::BTreeMap, sync::Arc};

/// `n_samp`, or `n_call/n_inner` for an inlined subgraph node, `n_map[3]/n_x` inside a region.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct NodePath(pub String);

pub type PlanNodeIdx = usize;
pub type RegionIdx = usize;

#[derive(Clone, Debug)]
pub struct Plan {
    pub graph_id: String,
    /// Topologically ordered.
    pub nodes: Vec<PlanNode>,
    pub regions: Vec<Region>,
    pub outputs: Vec<PlanOutput>,
    /// The user graph with overrides applied and every seed fixed (written into manifests).
    pub resolved: GraphDoc,
    pub seeds: BTreeMap<NodePath, u64>,
    /// Warnings only.
    pub diagnostics: Diagnostics,
}

#[derive(Clone, Debug)]
pub struct PlanNode {
    pub path: NodePath,
    pub ty: NodeTypeRef,
    pub spec: Arc<NodeSpec>,
    pub inputs: BTreeMap<PortName, PlanInput>,
    pub output_types: BTreeMap<PortName, Type>,
    /// `None` for side-effect nodes and `cache: none`.
    pub key: Option<CacheKey>,
    pub exec: ExecTarget,
    pub resources: ResolvedResources,
    pub effect: Option<IdempotencyKey>,
}

#[derive(Clone, Debug)]
pub enum PlanInput {
    Const(ConstValue),
    Link { node: PlanNodeIdx, port: PortName },
    /// Evaluated only when the node asks (Switch, If).
    Lazy(Box<PlanInput>),
    /// A region parameter (`$in:name` inside a body).
    RegionParam(PortName),
}

#[derive(Clone, Debug)]
pub enum ExecTarget {
    Rust { entry: String },
    Worker { env: String, kind: WorkerKind, entry: String },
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
    pub body: Plan,
    /// Outer value → body parameter.
    pub bindings: BTreeMap<PortName, PlanInput>,
}

#[derive(Clone, Debug)]
pub enum RegionKind {
    Map { over: Vec<PortName> },
    Loop,
    If,
    Retry { on_exhausted: Exhausted },
}

#[derive(Clone, Copy, Debug)]
pub enum Exhausted {
    Fail,
    Last,
}

#[derive(Clone, Debug)]
pub struct PlanOutput {
    pub node: PlanNodeIdx,
    pub port: PortName,
    /// Interface output name when compiled for `Targets::Interface`.
    pub name: Option<PortName>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IdempotencyKey(pub String);
