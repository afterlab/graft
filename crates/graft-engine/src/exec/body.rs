//! Body instances and on-demand evaluation. A node runs the first time something reads it (its own
//! task, shared by every reader); lazy inputs are read only when the node asks for them. An instance
//! runs in two phases: first its outputs and output nodes that do not involve a side effect, then the
//! side-effect nodes and whatever reads them, so an effect runs only once the rest of its element (or
//! the accepted retry attempt) exists.

use super::{Fail, JobCtx, Outs, node};
use crate::{
    cache::Pins,
    value::{Ident, Value, coerce},
};
use futures::future::{BoxFuture, FutureExt, Shared};
use graft_compile::{
    Body, CacheKey, Exhausted, PlanInput, PlanNode, PlanOutput, Region, RegionKind, element_key,
};
use graft_types::{Coercion, PortName};
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex},
};

pub(crate) type NodeFut = Shared<BoxFuture<'static, Result<Arc<Outs>, Fail>>>;

/// Resolves when the previous element of a `Map` has ended (see `Instance::after`).
pub(crate) type Turn = Shared<BoxFuture<'static, ()>>;

#[derive(Clone, Debug)]
pub(crate) enum RKind {
    Map { over: Vec<PortName> },
    Loop,
    If { chosen: Option<bool> },
    Retry { on_exhausted: Exhausted },
}

pub(crate) struct RegionData {
    pub kind: RKind,
    pub body: Arc<BodyData>,
    /// The `else` body of an `If`.
    pub otherwise: Option<Arc<BodyData>>,
    pub bindings: BTreeMap<PortName, PlanInput>,
    /// For each binding the hash of what gives its value.
    pub sources: BTreeMap<PortName, CacheKey>,
}

pub(crate) struct BodyData {
    pub nodes: Vec<PlanNode>,
    pub regions: Vec<Arc<RegionData>>,
    pub outputs: Vec<PlanOutput>,
    /// Outputs no node makes.
    pub given: Vec<(PortName, PlanInput)>,
    /// A side-effect node or a node reading one.
    pub effectful: Vec<bool>,
    /// Output nodes and side-effect nodes: they run even when no output reads them.
    pub targets: Vec<usize>,
}

pub(super) fn link_of(pi: &PlanInput) -> Option<usize> {
    match pi {
        PlanInput::Link { node, .. } => Some(*node),
        PlanInput::Lazy(inner) => link_of(inner),
        _ => None,
    }
}

fn read(o: &PlanOutput) -> PlanInput {
    PlanInput::Link {
        node: o.node,
        port: o.port.clone(),
    }
}

impl BodyData {
    pub fn new(body: Body) -> Arc<Self> {
        let Body {
            nodes,
            regions,
            outputs,
            given,
        } = body;
        let regions = regions.into_iter().map(RegionData::new).collect();
        let mut effectful = vec![false; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            effectful[i] = n.spec.effect.is_some()
                || n.inputs.values().filter_map(link_of).any(|j| effectful[j]);
        }
        let targets = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.spec.output_node || n.spec.effect.is_some())
            .map(|(i, _)| i)
            .collect();
        Arc::new(Self {
            nodes,
            regions,
            outputs,
            given,
            effectful,
            targets,
        })
    }

    /// Where the body output `name` comes from.
    pub fn output(&self, name: &str) -> Option<PlanInput> {
        let made =
            (self.outputs.iter()).find(|o| o.name.as_ref().is_some_and(|n| n.as_str() == name));
        let given = || self.given.iter().find(|(n, _)| n.as_str() == name);
        made.map(read).or_else(|| given().map(|(_, v)| v.clone()))
    }

    /// The names of its outputs.
    pub fn names(&self) -> impl Iterator<Item = &PortName> {
        let made = self.outputs.iter().filter_map(|o| o.name.as_ref());
        made.chain(self.given.iter().map(|(n, _)| n))
    }
}

impl RegionData {
    fn new(r: Region) -> Arc<Self> {
        let Region {
            kind,
            body,
            bindings,
            sources,
        } = r;
        let (kind, otherwise) = match kind {
            RegionKind::Map { over } => (RKind::Map { over }, None),
            RegionKind::Loop => (RKind::Loop, None),
            RegionKind::If { otherwise, chosen } => {
                (RKind::If { chosen }, Some(BodyData::new(*otherwise)))
            }
            RegionKind::Retry { on_exhausted } => (RKind::Retry { on_exhausted }, None),
        };
        Arc::new(Self {
            kind,
            body: BodyData::new(body),
            otherwise,
            bindings,
            sources,
        })
    }
}

/// What the nodes of a region instance are told apart by, besides their own hashes.
#[derive(Clone, Copy)]
pub(crate) struct RegionKeys {
    /// The region node's run-time key.
    pub key: Option<CacheKey>,
    /// What made the values given to the region: code, settings and model files, down from the root.
    pub behind: Ident,
}

/// What an instance holds while it runs.
#[derive(Default)]
struct Slots {
    nodes: HashMap<usize, NodeFut>,
    /// Keeps the cached results of its nodes.
    pins: Option<Pins>,
    /// Node tasks that have not ended.
    running: usize,
    ended: bool,
}

/// One evaluation of a body: the root, a map element, a loop iteration, a branch or a retry attempt.
pub(crate) struct Instance {
    pub job: Arc<JobCtx>,
    pub body: Arc<BodyData>,
    pub params: BTreeMap<PortName, Value>,
    /// Region instances: the region node's run-time key and the element index (body node keys are
    /// `element_key(region key, index, node key)`).
    region: Option<(Option<CacheKey>, u64)>,
    /// [`RegionKeys::behind`]; the same for every root.
    pub behind: Ident,
    /// Body node paths start with `from`; shown with `to` (`n_map/` → `n_map[2]/`).
    from: String,
    to: String,
    slots: Mutex<Slots>,
    /// A `Map` element after the first: the end of the previous element. Its output nodes wait for it
    /// once their inputs are ready, so files they number (Save image's `_00001`, ...) follow the list
    /// order while the rest of the elements still runs concurrently.
    after: Mutex<Option<Turn>>,
}

/// A node task of an instance; counted out when it ends, also by a panic.
struct Running(Arc<Instance>);

impl Drop for Running {
    fn drop(&mut self) {
        crate::lock(&self.0.slots).running -= 1;
        self.0.forget();
    }
}

impl Instance {
    pub fn root(job: Arc<JobCtx>, body: Arc<BodyData>) -> Arc<Self> {
        Self {
            job,
            body,
            params: BTreeMap::new(),
            region: None,
            behind: Ident::default(),
            from: String::new(),
            to: String::new(),
            slots: Mutex::default(),
            after: Mutex::default(),
        }
        .pinned()
    }

    /// The instance, its nodes' cached results kept for as long as it runs.
    fn pinned(self) -> Arc<Self> {
        let keys: Vec<CacheKey> = self
            .body
            .nodes
            .iter()
            .filter_map(|n| self.key_of(n))
            .collect();
        if !keys.is_empty() {
            crate::lock(&self.slots).pins = Some(self.job.rt.memory.pin(keys));
        }
        Arc::new(self)
    }

    /// An instance of a region body. `raw` is the region node's plan path, `shown` its display path,
    /// `tag` the bracketed part (`[2]`) or empty for an `If` branch.
    pub fn child(
        &self,
        body: Arc<BodyData>,
        params: BTreeMap<PortName, Value>,
        keys: RegionKeys,
        index: u64,
        raw: &str,
        shown: &str,
        tag: &str,
    ) -> Arc<Self> {
        Self {
            job: self.job.clone(),
            body,
            params,
            region: Some((keys.key, index)),
            behind: keys.behind,
            from: format!("{raw}/"),
            to: format!("{shown}{tag}/"),
            slots: Mutex::default(),
            after: Mutex::default(),
        }
        .pinned()
    }

    /// Orders this instance's output nodes after `turn` (the previous `Map` element's end).
    pub fn order_after(&self, turn: Turn) {
        *crate::lock(&self.after) = Some(turn);
    }

    /// Waits for the previous `Map` element to end, when this instance is a later element.
    pub async fn wait_turn(&self) {
        let turn = crate::lock(&self.after).clone();
        if let Some(turn) = turn {
            turn.await;
        }
    }

    /// The index of the element this instance evaluates (map element, loop iteration), `None` at the root.
    pub fn element(&self) -> Option<u64> {
        self.region.as_ref().map(|(_, index)| *index)
    }

    /// The end of the instance (the job, a map element, a loop iteration, a branch, a retry attempt): forgets
    /// what its nodes made once the last of them has ended, so a value that no cache keeps and that did not
    /// leave through the outputs is released now, not when a long job ends.
    pub fn finish(&self) {
        crate::lock(&self.slots).ended = true;
        self.forget();
    }

    fn forget(&self) {
        let (nodes, pins) = {
            let mut s = crate::lock(&self.slots);
            // A node still running (its reader gave up on another input) may yet ask for the others.
            if !s.ended || s.running > 0 {
                return;
            }
            (std::mem::take(&mut s.nodes), s.pins.take())
        };
        drop(nodes);
        drop(pins); // the cache comes back within its limits here
    }

    /// The path a body node is shown with (node states, events, timings).
    pub fn display(&self, raw: &str) -> String {
        match raw.strip_prefix(self.from.as_str()) {
            Some(rest) if !self.from.is_empty() => format!("{}{rest}", self.to),
            _ => raw.to_owned(),
        }
    }

    /// What an answer calls a node of this instance: itself, or the members of a lifted region.
    pub fn names(&self, n: &PlanNode) -> Vec<String> {
        let body = &self.body;
        let names = crate::holding::shown(n, |r| Some(&body.regions.get(r)?.body.nodes));
        names.iter().map(|name| self.display(name)).collect()
    }

    /// The run-time cache key of a node of this instance.
    pub fn key_of(&self, n: &PlanNode) -> Option<CacheKey> {
        match self.region {
            None => n.key,
            Some((Some(region), index)) => n.key.map(|k| element_key(&region, index, &k)),
            Some((None, _)) => None,
        }
    }

    pub fn node(self: &Arc<Self>, i: usize) -> NodeFut {
        let mut slots = crate::lock(&self.slots);
        if let Some(f) = slots.nodes.get(&i) {
            return f.clone();
        }
        slots.running += 1;
        let running = Running(self.clone());
        let task = tokio::spawn(async move {
            let result = node::run(running.0.clone(), i).await;
            drop(running);
            result
        });
        let fut = async move {
            task.await.unwrap_or_else(|e| {
                Err(Fail::Error {
                    node: None,
                    kind: "internal".into(),
                    message: format!("node task panicked: {e}"),
                    detail: None,
                })
            })
        }
        .boxed()
        .shared();
        slots.nodes.insert(i, fut.clone());
        fut
    }

    /// The value of one input (a constant, an upstream output, a region parameter).
    pub fn input<'a>(self: &'a Arc<Self>, pi: &'a PlanInput) -> BoxFuture<'a, Result<Value, Fail>> {
        async move {
            match pi {
                PlanInput::Const(c) => Ok(Value::constant(c.clone())),
                PlanInput::Link { node, port } => {
                    let outs = self.node(*node).await?;
                    let producer = &self.body.nodes[*node];
                    outs.get(port).cloned().ok_or_else(|| {
                        let from = self.display(&producer.path.0);
                        match producer.exec {
                            // A region output fed by a skipped side effect.
                            graft_compile::ExecTarget::Region(_) => match self
                                .job
                                .held_in(&self.names(producer))
                            {
                                Some(node) => Fail::Held { node },
                                None => Fail::Skipped,
                            },
                            _ => match producer.spec.outputs.iter().find(|o| o.name == *port) {
                                // Its setting came over a link, so only the run could know.
                                Some(o) if !o.when.is_empty() => {
                                    let settings: Vec<String> = o
                                        .when
                                        .iter()
                                        .map(|w| graft_types::NodeSpec::setting_words((w.0, w.1)))
                                        .collect();
                                    let needs = settings.join(" and ");
                                    Fail::error(
                                        &from,
                                        "invalid_input",
                                        format!("{from} gives its output {port} only when {needs}, and a link brought another value"),
                                    )
                                }
                                _ => Fail::error(
                                    &from,
                                    "internal",
                                    format!("{from} produced no output {}", port.as_str()),
                                ),
                            },
                        }
                    })
                }
                PlanInput::RegionParam(name) => {
                    self.params.get(name).cloned().ok_or_else(|| {
                        // The round before it held what gives this value.
                        let region = self.to.rsplit_once('[').map_or("", |(region, _)| region);
                        match self.job.held_in(&[region.to_owned()]) {
                            Some(node) => Fail::Held { node },
                            None => Fail::Error {
                                node: None,
                                kind: "internal".into(),
                                message: format!("region parameter {} is not bound", name.as_str()),
                                detail: None,
                            },
                        }
                    })
                }
                PlanInput::Lazy(inner) => self.input(inner).await,
            }
        }
        .boxed()
    }

    /// Starts every node this node reads eagerly, so independent producers run concurrently (and
    /// their worker tasks meet in the run queue) instead of one after another.
    pub(crate) fn prime(self: &Arc<Self>, n: &PlanNode) {
        for pi in n.inputs.values() {
            if let PlanInput::Link { node, .. } = pi {
                drop(self.node(*node));
            }
        }
    }

    /// An input with its link coercion applied.
    pub(crate) async fn coerced(
        self: &Arc<Self>,
        n: &PlanNode,
        port: &PortName,
        pi: &PlanInput,
    ) -> Result<Value, Fail> {
        let v = self.input(pi).await?;
        let v = match n.coercions.get(port) {
            Some(c) if *c != Coercion::None => coerce(v, *c),
            _ => v,
        };
        if !matches!(pi, PlanInput::Const(_)) {
            self.job.written_names(n, port, &v);
        }
        Ok(v)
    }

    /// Waits for these nodes; the first error (else cancel) wins, skipped nodes are not failures.
    pub async fn settle(
        self: &Arc<Self>,
        nodes: impl IntoIterator<Item = usize>,
    ) -> Result<(), Fail> {
        let results = futures::future::join_all(nodes.into_iter().map(|i| self.node(i))).await;
        let mut cancelled = false;
        for r in results {
            match r {
                Err(e @ Fail::Error { .. }) => return Err(e),
                Err(Fail::Cancelled) => cancelled = true,
                _ => {}
            }
        }
        if cancelled {
            Err(Fail::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Runs the instance in its two phases and returns its outputs by name.
    pub(crate) async fn run_body(self: &Arc<Self>) -> Result<BTreeMap<PortName, Value>, Fail> {
        let b = self.body.clone();
        let all: Vec<usize> = b
            .outputs
            .iter()
            .map(|o| o.node)
            .chain(b.targets.iter().copied())
            .collect();
        let (second, first): (Vec<usize>, Vec<usize>) =
            all.into_iter().partition(|i| b.effectful[*i]);
        self.settle(first).await?;
        self.settle(second).await?;
        self.collect().await
    }

    /// The named outputs (every output node has finished); outputs of skipped side effects and of held nodes are left out.
    pub async fn collect(self: &Arc<Self>) -> Result<BTreeMap<PortName, Value>, Fail> {
        let mut out = BTreeMap::new();
        let made = self.body.outputs.iter();
        let made = made.filter_map(|o| Some((o.name.as_ref()?, read(o))));
        // A parameter nobody gave a value has none to hand on.
        let given = (self.body.given.iter()).filter(|(_, v)| match v {
            PlanInput::RegionParam(p) => self.params.contains_key(p),
            _ => true,
        });
        for (name, from) in made.chain(given.map(|(n, v)| (n, v.clone()))) {
            match self.input(&from).await {
                Ok(v) => {
                    out.insert(name.clone(), v);
                }
                Err(Fail::Skipped | Fail::Held { .. }) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }
}
