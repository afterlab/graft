//! Body instances and on-demand evaluation. A node runs the first time something reads it (its own
//! task, shared by every reader); lazy inputs are read only when the node asks for them. An instance
//! runs in two phases: first its outputs and output nodes that do not involve a side effect, then the
//! side-effect nodes and whatever reads them, so an effect runs only once the rest of its element (or
//! the accepted retry attempt) exists.

use super::{
    Fail, JobCtx, Outs,
    job::{Resident, residents},
    node,
};
use crate::value::{Value, coerce};
use futures::future::{BoxFuture, FutureExt, Shared};
use graft_compile::{
    Body, CacheKey, Exhausted, PlanInput, PlanNode, PlanOutput, Region, RegionKind, element_key,
};
use graft_types::{Coercion, PortName};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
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
}

pub(crate) struct BodyData {
    pub nodes: Vec<PlanNode>,
    pub regions: Vec<Arc<RegionData>>,
    pub outputs: Vec<PlanOutput>,
    /// A side-effect node or a node reading one.
    pub effectful: Vec<bool>,
    /// Output nodes and side-effect nodes: they run even when no output reads them.
    pub targets: Vec<usize>,
}

fn link_of(pi: &PlanInput) -> Option<usize> {
    match pi {
        PlanInput::Link { node, .. } => Some(*node),
        PlanInput::Lazy(inner) => link_of(inner),
        _ => None,
    }
}

impl BodyData {
    pub fn new(body: Body) -> Arc<Self> {
        let Body {
            nodes,
            regions,
            outputs,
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
            effectful,
            targets,
        })
    }

    /// The node that produces the body output `name`.
    pub fn output(&self, name: &str) -> Option<&PlanOutput> {
        self.outputs
            .iter()
            .find(|o| o.name.as_ref().is_some_and(|n| n.as_str() == name))
    }
}

impl RegionData {
    fn new(r: Region) -> Arc<Self> {
        let Region {
            kind,
            body,
            bindings,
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
        })
    }
}

/// One evaluation of a body: the root, a map element, a loop iteration, a branch or a retry attempt.
pub(crate) struct Instance {
    pub job: Arc<JobCtx>,
    pub body: Arc<BodyData>,
    pub params: BTreeMap<PortName, Value>,
    /// Region instances: the region node's run-time key and the element index (body node keys are
    /// `element_key(region key, index, node key)`).
    region: Option<(Option<CacheKey>, u64)>,
    /// Body node paths start with `from`; shown with `to` (`n_map/` → `n_map[2]/`).
    from: String,
    to: String,
    slots: Mutex<HashMap<usize, NodeFut>>,
    /// Resident values this region instance's nodes made that no cache keeps (see `finish`).
    unkept: Mutex<Vec<Resident>>,
    /// A `Map` element after the first: the end of the previous element. Its output nodes wait for it
    /// once their inputs are ready, so files they number (Save image's `_00001`, ...) follow the list
    /// order while the rest of the elements still runs concurrently.
    after: Mutex<Option<Turn>>,
}

impl Instance {
    pub fn root(job: Arc<JobCtx>, body: Arc<BodyData>) -> Arc<Self> {
        Arc::new(Self {
            job,
            body,
            params: BTreeMap::new(),
            region: None,
            from: String::new(),
            to: String::new(),
            slots: Mutex::default(),
            unkept: Mutex::default(),
            after: Mutex::default(),
        })
    }

    /// An instance of a region body. `raw` is the region node's plan path, `shown` its display path,
    /// `tag` the bracketed part (`[2]`) or empty for an `If` branch.
    pub fn child(
        &self,
        body: Arc<BodyData>,
        params: BTreeMap<PortName, Value>,
        key: Option<CacheKey>,
        index: u64,
        raw: &str,
        shown: &str,
        tag: &str,
    ) -> Arc<Self> {
        Arc::new(Self {
            job: self.job.clone(),
            body,
            params,
            region: Some((key, index)),
            from: format!("{raw}/"),
            to: format!("{shown}{tag}/"),
            slots: Mutex::default(),
            unkept: Mutex::default(),
            after: Mutex::default(),
        })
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

    /// Remembers the resident values of outputs no cache keeps: the root's are released when the job
    /// ends, a region instance's when it ends (`finish`).
    pub(crate) fn unkept(&self, outs: &Outs) {
        let res = residents(outs.values());
        match self.region {
            None => crate::lock(&self.job.unkept).extend(res),
            Some(_) => crate::lock(&self.unkept).extend(res),
        }
    }

    /// The end of a region instance (a map element, a loop iteration, a branch, a retry attempt; every
    /// node it evaluated has finished): releases the values its nodes made that no cache keeps, except
    /// those that leave through `outputs` or came in through its parameters, which the job releases when
    /// it ends. Without outputs (the instance failed or was cancelled) everything goes to the job.
    pub async fn finish(&self, outputs: Option<&BTreeMap<PortName, Value>>) {
        let mine = std::mem::take(&mut *crate::lock(&self.unkept));
        let Some(outputs) = outputs else {
            crate::lock(&self.job.unkept).extend(mine);
            return;
        };
        let passed: HashSet<(String, u64)> =
            residents(outputs.values().chain(self.params.values()))
                .into_iter()
                .map(|(_, w, id)| (w, id))
                .collect();
        let (out, done): (Vec<Resident>, Vec<Resident>) = mine
            .into_iter()
            .partition(|(_, w, id)| passed.contains(&(w.clone(), *id)));
        crate::lock(&self.job.unkept).extend(out);
        if !done.is_empty() {
            self.job
                .release(done, &format!("{} ended", self.to.trim_end_matches('/')))
                .await;
        }
    }

    /// The path a body node is shown with (node states, events, timings).
    pub fn display(&self, raw: &str) -> String {
        match raw.strip_prefix(self.from.as_str()) {
            Some(rest) if !self.from.is_empty() => format!("{}{rest}", self.to),
            _ => raw.to_owned(),
        }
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
        if let Some(f) = slots.get(&i) {
            return f.clone();
        }
        let me = self.clone();
        let task = tokio::spawn(node::run(me, i));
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
        slots.insert(i, fut.clone());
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
                            graft_compile::ExecTarget::Region(_) => Fail::Skipped,
                            _ => Fail::error(
                                &from,
                                "internal",
                                format!("{from} produced no output {}", port.as_str()),
                            ),
                        }
                    })
                }
                PlanInput::RegionParam(name) => self.params.get(name).cloned().ok_or(Fail::Error {
                    node: None,
                    kind: "internal".into(),
                    message: format!("region parameter {} is not bound", name.as_str()),
                    detail: None,
                }),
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
        Ok(match n.coercions.get(port) {
            Some(c) if *c != Coercion::None => coerce(v, *c),
            _ => v,
        })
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

    /// The named outputs (every output node has finished); outputs of skipped side effects are left out.
    pub async fn collect(self: &Arc<Self>) -> Result<BTreeMap<PortName, Value>, Fail> {
        let mut out = BTreeMap::new();
        for o in &self.body.outputs {
            let Some(name) = &o.name else { continue };
            match self
                .input(&PlanInput::Link {
                    node: o.node,
                    port: o.port.clone(),
                })
                .await
            {
                Ok(v) => {
                    out.insert(name.clone(), v);
                }
                Err(Fail::Skipped) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }
}
