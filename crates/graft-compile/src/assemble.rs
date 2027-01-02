//! Building the plan: plain nodes, lifted implicit maps (`Map` regions with the fused chain as body)
//! and flow regions (bodies compiled recursively), in topological order; cache keys (step 9) and
//! placement (step 10) as each node is placed.

use crate::check::Typed;
use crate::flat::{FIn, Facts, Flat, Idx};
use crate::hash::{KeyIn, body_digest, idempotency, node_key, region_key, sources};
use crate::interp::interpret;
use crate::maps::Groups;
use crate::prune::Tgt;
use crate::{
    Body, CacheKey, Ctx, ExecTarget, Exhausted, NodePath, PlanInput, PlanNode, PlanNodeIdx,
    PlanOutput, Region, RegionKind, ResolvedResources, State, canonical, canonical_const, pipeline,
    place, unproven,
};
use graft_graph::{FlowKind, Severity, flow::map_over, flow_body};
use graft_types::{reach::OUTSIDE, *};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

/// A built body with the hash of every node (keys are `None` for uncacheable nodes, hashes never are).
#[derive(Default)]
pub(crate) struct Built {
    pub body: Body,
    pub hashes: Vec<CacheKey>,
    /// Whether each node has a key.
    pub cacheable: Vec<bool>,
    /// A side-effect node runs in this body (or in a region nested in it).
    pub effects: bool,
    /// What the outputs of `Body::given` are, for the digest.
    pub given: BTreeMap<PortName, KeyIn>,
    /// Folded nodes the body reads (`Plan::folded`; used at the root).
    pub folded: Vec<crate::NodePath>,
}

impl Built {
    /// Whether a region over this body may have a key: no side effect runs inside and every output it
    /// hands back has a key (a cache hit must neither skip an effect nor replay a `cache: none` value).
    fn keyable(&self) -> bool {
        !self.effects && self.body.outputs.iter().all(|o| self.cacheable[o.node])
    }
}

/// Values a group body reads from outside.
struct Ext {
    params: Vec<Outer>,
}

/// One of them, under the name of its parameter.
struct Outer {
    name: PortName,
    value: FIn,
    /// Element by element.
    mapped: bool,
    ty: Option<Type>,
}

impl Ext {
    fn param(&mut self, value: &FIn, mapped: bool, ty: Option<Type>) -> (PlanInput, KeyIn, bool) {
        let same = |o: &&Outer| o.value == *value && o.mapped == mapped && o.ty == ty;
        let name = match self.params.iter().find(same) {
            Some(o) => o.name.clone(),
            None => {
                let name = PortName::new(format!("in{}", self.params.len()));
                self.params.push(Outer {
                    name: name.clone(),
                    value: value.clone(),
                    mapped,
                    ty,
                });
                name
            }
        };
        (
            PlanInput::RegionParam(name.clone()),
            KeyIn::Param(name),
            true,
        )
    }
}

struct Level<'b, 'a> {
    cx: &'b Ctx<'a>,
    flat: &'b Flat,
    t: &'b Typed,
    built: Built,
    /// Where each flat output lives in this body.
    loc: BTreeMap<(Idx, PortName), (PlanNodeIdx, PortName)>,
    ext: Option<Ext>,
}

pub(crate) fn build(
    cx: &Ctx<'_>,
    st: &mut State,
    flat: &Flat,
    t: &Typed,
    g: &Groups,
    tgts: &[Tgt],
) -> Built {
    let mut exported = BTreeSet::new();
    for (i, n) in flat.nodes.iter().enumerate().filter(|(_, n)| n.alive) {
        for v in n.inputs.values() {
            if let FIn::Link(j, p) = flat.chase(v)
                && g.of[j].is_some()
                && g.of[j] != g.of[i]
            {
                exported.insert((j, p));
            }
        }
    }
    for tg in tgts {
        match tg {
            Tgt::Node(i) => exported.extend(t.outs[*i].keys().map(|p| (*i, p.clone()))),
            Tgt::Out { src, .. } => {
                if let FIn::Link(j, p) = flat.chase(src) {
                    exported.insert((j, p));
                }
            }
        }
    }
    let mut level = Level::new(cx, flat, t, None);
    for unit in units(flat, t, g) {
        match unit {
            Unit::Node(i) => level.node(st, i),
            Unit::Group(k) => level.group(st, &g.members[k], &exported),
        }
    }
    level.outputs(st, tgts);
    level.chain_split(st);
    level.built
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Unit {
    Node(Idx),
    Group(usize),
}

/// Plain nodes and groups in a topological order of the graph they form (groups are convex).
fn units(flat: &Flat, t: &Typed, g: &Groups) -> Vec<Unit> {
    let unit = |i: Idx| g.of[i].map_or(Unit::Node(i), Unit::Group);
    let pos: BTreeMap<Idx, usize> = t.order.iter().enumerate().map(|(p, &i)| (i, p)).collect();
    let alive: Vec<Idx> = t
        .order
        .iter()
        .copied()
        .filter(|&i| flat.nodes[i].alive)
        .collect();
    let mut first: BTreeMap<Unit, usize> = BTreeMap::new();
    let mut deps: BTreeMap<Unit, BTreeSet<Unit>> = BTreeMap::new();
    for &i in &alive {
        let u = unit(i);
        first.entry(u).or_insert(pos[&i]);
        let d = deps.entry(u).or_default();
        d.extend(flat.sources(i).into_iter().map(unit).filter(|s| *s != u));
    }
    let mut done = BTreeSet::new();
    let mut order = Vec::new();
    while order.len() < deps.len() {
        let next = deps
            .iter()
            .filter(|(u, d)| !done.contains(*u) && d.iter().all(|x| done.contains(x)))
            .min_by_key(|(u, _)| first[*u])
            .map(|(u, _)| *u);
        let Some(u) = next else { break };
        done.insert(u);
        order.push(u);
    }
    order
}

impl<'b, 'a> Level<'b, 'a> {
    fn new(cx: &'b Ctx<'a>, flat: &'b Flat, t: &'b Typed, ext: Option<Ext>) -> Self {
        Self {
            cx,
            flat,
            t,
            built: Built::default(),
            loc: BTreeMap::new(),
            ext,
        }
    }

    fn push(
        &mut self,
        node: PlanNode,
        hash: CacheKey,
        cacheable: bool,
        outs: impl IntoIterator<Item = ((Idx, PortName), PortName)>,
    ) -> PlanNodeIdx {
        let idx = self.built.body.nodes.len();
        self.built.body.nodes.push(node);
        self.built.hashes.push(hash);
        self.built.cacheable.push(cacheable);
        for (from, port) in outs {
            self.loc.insert(from, (idx, port));
        }
        idx
    }

    /// A link or parameter as this body reads it (a group body turns outside values into parameters).
    fn translate(&mut self, v: &FIn, mapped: bool) -> (PlanInput, KeyIn, bool) {
        if let FIn::Link(j, p) = v
            && let Some((n, port)) = self.loc.get(&(*j, p.clone()))
        {
            return (
                PlanInput::Link {
                    node: *n,
                    port: port.clone(),
                },
                KeyIn::Link(self.built.hashes[*n], port.clone()),
                self.built.cacheable[*n],
            );
        }
        if let Some(ext) = &mut self.ext {
            return ext.param(v, mapped, self.t.src_type(self.flat, v));
        }
        match v {
            FIn::Param(n) => (
                PlanInput::RegionParam(n.clone()),
                KeyIn::Param(n.clone()),
                true,
            ),
            // Unreachable: every link source is placed before its consumers.
            _ => (
                PlanInput::Const(ConstValue::Null),
                KeyIn::Const(canonical(&Value::Null)),
                false,
            ),
        }
    }

    /// A constant for the plan (typed) and for the key (model files by content hash only, so a renamed
    /// file keeps the cache warm).
    fn constant(
        &self,
        ty: Option<&Type>,
        v: &Value,
        models: &mut Vec<Sha256>,
    ) -> (PlanInput, KeyIn) {
        let typed = interpret(ty, v);
        let bytes = match &typed {
            ConstValue::ModelFile(m) => {
                let sha = self
                    .cx
                    .model(m)
                    .map(|r| r.sha256)
                    .or_else(|| m.sha256.clone());
                models.extend(sha.clone());
                canonical(
                    &json!({"kind": m.kind, "sha256": sha.map_or_else(|| format!("name:{}", m.name), |s| s.to_string())}),
                )
            }
            other => {
                let hashed = with_file_hashes(self.cx, other.clone());
                let bytes = canonical_const(&hashed);
                return (PlanInput::Const(hashed), KeyIn::Const(bytes));
            }
        };
        (PlanInput::Const(typed), KeyIn::Const(bytes))
    }

    /// Every input the node reads (spec defaults included) for the plan and for the key.
    #[allow(clippy::type_complexity)]
    fn inputs(
        &mut self,
        i: Idx,
    ) -> (
        BTreeMap<PortName, PlanInput>,
        BTreeMap<PortName, KeyIn>,
        BTreeMap<PortName, Coercion>,
        Vec<Sha256>,
        bool,
    ) {
        let (flat, t) = (self.flat, self.t);
        let n = &flat.nodes[i];
        let typing = t.typing[i].as_ref();
        let mut all: Vec<(PortName, FIn)> = n
            .inputs
            .iter()
            .map(|(p, v)| (p.clone(), v.clone()))
            .collect();
        for p in n
            .spec
            .inputs
            .iter()
            .filter(|p| p.variadic.is_none() && !n.inputs.contains_key(&p.name))
        {
            all.extend(p.default.clone().map(|d| (p.name.clone(), FIn::Const(d))));
        }
        let (mut ins, mut keys, mut coercions, mut models, mut ok) = (
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            Vec::new(),
            true,
        );
        for (port, v) in all {
            let link = typing.and_then(|ty| ty.links.get(&port));
            let mapped = t.runs_over(i, &port);
            let (pi, ki) = match (&v, &mut self.ext) {
                // A list that is known already: its items are rounds like those of one the run makes.
                (FIn::Const(_), Some(ext)) if mapped => {
                    let item = t.input_type(i, &port).cloned();
                    let (pi, ki, _) = ext.param(&v, true, item.map(|t| Type::List(Box::new(t))));
                    (pi, ki)
                }
                (FIn::Const(value), _) => {
                    let value = read_folder(self.cx, &n.spec, &port, value);
                    self.constant(t.input_type(i, &port), value.as_ref(), &mut models)
                }
                (other, _) => {
                    let (pi, ki, c) = self.translate(other, mapped);
                    ok &= c;
                    (pi, ki)
                }
            };
            if let Some(Ok(c)) = link
                && !matches!(c, Coercion::None | Coercion::ImplicitMap)
            {
                coercions.insert(port.clone(), *c);
            }
            let lazy = n.spec.input_port(&port).is_some_and(|p| p.lazy);
            ins.insert(
                port.clone(),
                if lazy {
                    PlanInput::Lazy(Box::new(pi))
                } else {
                    pi
                },
            );
            keys.insert(port, ki);
        }
        (ins, keys, coercions, models, ok)
    }

    fn impl_hash(&self, st: &mut State, i: Idx) -> String {
        let n = &self.flat.nodes[i];
        match self.cx.opts.impl_hashes.get(&n.plugin) {
            Some(h) => h.clone(),
            None => {
                st.diags.error(
                    "node.unknown",
                    format!("plugin {} is not loaded (no implementation hash)", n.plugin),
                    &n.origin,
                    &n.path,
                    None,
                );
                String::new()
            }
        }
    }

    /// The hashes of the plugins whose code a choice of this node runs (`Constraints::plugin_choices`): that of the
    /// sampler it names, or of every one offered when only the run knows the choice. Empty for any other node.
    fn chosen_code(&self, i: Idx) -> String {
        let n = &self.flat.nodes[i];
        let mut code = String::new();
        for p in &n.spec.inputs {
            let of = |choice: &str| p.constraints.plugin_of(choice).map(PluginName::new);
            let plugins: BTreeSet<PluginName> = match n.inputs.get(&p.name) {
                Some(FIn::Link(..) | FIn::Param(_)) => {
                    p.constraints.choices.iter().filter_map(|c| of(c)).collect()
                }
                Some(FIn::Const(v)) => {
                    let each = v.as_array().map_or(std::slice::from_ref(v), Vec::as_slice);
                    each.iter().filter_map(|v| of(v.as_str()?)).collect()
                }
                None => continue,
            };
            for plugin in plugins {
                let hash = self.cx.opts.impl_hashes.get(&plugin);
                code += &format!("+{plugin}:{}", hash.map_or("", String::as_str));
            }
        }
        code
    }

    /// Output types as this body sees them: one element of a mapped node inside a group.
    fn out_types(&self, i: Idx) -> BTreeMap<PortName, Type> {
        let element = self.ext.is_some();
        self.t.outs[i]
            .iter()
            .map(|(p, ty)| {
                let ty = match ty {
                    Type::List(e) if element => (**e).clone(),
                    other => other.clone(),
                };
                (p.clone(), ty)
            })
            .collect()
    }

    fn node(&mut self, st: &mut State, i: Idx) {
        let n = &self.flat.nodes[i];
        if n.flow.is_some() {
            return self.flow(st, i);
        }
        for (port, v) in &n.inputs {
            if let FIn::Const(Value::String(text)) = self.flat.chase(v)
                && self.cx.opts.files.refuses(&n.spec, port, &text)
            {
                let why = format!("{port}: {} {OUTSIDE}", text.trim());
                let at = Some(port);
                st.diags.error("file.missing", why, &n.origin, &n.path, at);
            }
        }
        let (inputs, keys, coercions, models, ok) = self.inputs(i);
        let code = self.impl_hash(st, i) + &self.chosen_code(i);
        let hash = node_key(&n.ty.to_string(), &code, &keys, &models);
        let cacheable = ok && n.spec.cache != CachePolicy::None && n.spec.effect.is_none();
        let exec = place::target(self.cx, n).unwrap_or_else(|why| {
            st.diags
                .error("node.unavailable", why, &n.origin, &n.path, None);
            ExecTarget::Rust {
                entry: String::new(),
            }
        });
        let effect = n
            .spec
            .effect
            .as_ref()
            .map(|_| idempotency(&self.cx.doc.id, &n.path, &hash));
        self.built.effects |= effect.is_some();
        let output_types = self.out_types(i);
        let outs: Vec<_> = output_types
            .keys()
            .map(|p| ((i, p.clone()), p.clone()))
            .collect();
        let node = PlanNode {
            path: n.path.clone(),
            ty: n.ty.clone(),
            spec: n.spec.clone(),
            inputs,
            coercions,
            output_types,
            // A passthrough node (Free VRAM) runs every time, but its keys stay valid downstream.
            key: (cacheable && n.spec.cache != CachePolicy::Passthrough).then_some(hash),
            hash,
            exec,
            resources: place::resources(self.cx, self.flat, self.t, i),
            effect,
        };
        self.push(node, hash, cacheable, outs);
    }

    /// An implicit-map group: a `Map` region over the outside lists its members read element-wise.
    fn group(&mut self, st: &mut State, members: &[Idx], exported: &BTreeSet<(Idx, PortName)>) {
        let mut inner = Level::new(self.cx, self.flat, self.t, Some(Ext { params: Vec::new() }));
        for &m in members {
            inner.node(st, m);
        }
        let mut outputs = Vec::new();
        let mut out_types = BTreeMap::new();
        let mut loc = Vec::new();
        for &m in members {
            for (p, ty) in &self.t.outs[m] {
                if !exported.contains(&(m, p.clone())) {
                    continue;
                }
                let name = PortName::new(format!("out{}", outputs.len()));
                let (bn, bp) = inner.loc[&(m, p.clone())].clone();
                outputs.push(PlanOutput {
                    node: bn,
                    port: bp,
                    name: Some(name.clone()),
                });
                out_types.insert(name.clone(), ty.clone());
                loc.push(((m, p.clone()), name));
            }
        }
        let params = inner.ext.take().map(|e| e.params).unwrap_or_default();
        inner.built.body.outputs = outputs;
        let safe = inner.built.keyable();
        self.built.effects |= inner.built.effects;
        let Built { body, hashes, .. } = inner.built;
        let (mut bindings, mut keys, mut over, mut ok) =
            (BTreeMap::new(), BTreeMap::new(), Vec::new(), safe);
        for p in &params {
            let (pi, ki, c) = match &p.value {
                FIn::Const(v) => {
                    let (pi, ki) = self.constant(p.ty.as_ref(), v, &mut Vec::new());
                    (pi, ki, true)
                }
                v => self.translate(v, false),
            };
            ok &= c;
            bindings.insert(p.name.clone(), pi);
            keys.insert(p.name.clone(), ki);
            if p.mapped {
                over.push(p.name.clone());
            }
        }
        let digest = body_digest(&hashes, &outs_of(&body), &BTreeMap::new());
        let hash = region_key(
            "graft.flow/implicit-map",
            "",
            &json!({ "over": over }),
            &[digest],
            &keys,
        );
        let first = &self.flat.nodes[members[0]];
        let path = NodePath(format!("{}[map]", first.path));
        let spec = map_spec(&params, &out_types);
        let r = self.built.body.regions.len();
        self.built.body.regions.push(Region {
            kind: RegionKind::Map { over },
            body,
            sources: sources(&keys),
            bindings: bindings.clone(),
        });
        let node = PlanNode {
            path,
            ty: NodeTypeRef::Plugin {
                plugin: PluginName::new("graft.flow"),
                version: NodeVersion { major: 1, minor: 0 },
                name: "Map".into(),
            },
            spec: Arc::new(spec),
            inputs: bindings,
            coercions: BTreeMap::new(),
            output_types: out_types,
            key: ok.then_some(hash),
            hash,
            exec: ExecTarget::Region(r),
            resources: ResolvedResources::default(),
            effect: None,
        };
        self.push(node, hash, ok, loc);
    }

    /// A flow node: its body (or both `If` bodies) compiled into a region.
    fn flow(&mut self, st: &mut State, i: Idx) {
        let (cx, flat) = (self.cx, self.flat);
        let n = &flat.nodes[i];
        let info = n.flow.clone().expect("flow nodes carry their body source");
        let kind = FlowKind::of(&n.spec).expect("flow nodes have a known kind");
        let doc = match &info.doc {
            crate::flat::DocRef::User => cx.doc.clone(),
            crate::flat::DocRef::Plugin(d) => d.clone(),
        };
        let chosen = (kind == FlowKind::If)
            .then(|| {
                flat.constant(i, &PortName::new("cond"))
                    .and_then(Value::as_bool)
            })
            .flatten();
        // What the outer graph knows about each bound value (capabilities, model files), per parameter.
        let facts: BTreeMap<PortName, Facts> = n
            .inputs
            .iter()
            .filter_map(|(p, v)| Some((p.clone(), self.t.facts(cx, flat, v)?)))
            .collect();
        let mut compiled = Vec::new();
        let mut broken = Vec::new();
        for prop in kind.body_props() {
            let wanted = match (chosen, *prop) {
                (Some(c), "then") => c,
                (Some(c), "else") => !c,
                _ => true,
            };
            let Ok((sg, sub)) = flow_body(&n.props, prop, &doc.subgraphs) else {
                continue;
            };
            let path = if kind == FlowKind::If {
                format!("{}/{prop}", n.path)
            } else {
                n.path.0.clone()
            };
            let built = if wanted {
                let before = st.diags.errors().count();
                let built = pipeline::body(cx, st, &info, &sg, &path, facts.clone());
                if st.diags.errors().count() > before {
                    broken.push((*prop).to_owned());
                }
                built
            } else {
                let what = flat.choices.get(&i).map_or("", |c| c.what.as_str());
                unproven::left_body(st, path, what);
                st.parts.leave_body(&doc, &info, &sg, what);
                Built::default()
            };
            let params: Vec<PortName> = sub.inputs.iter().map(|p| p.name.clone()).collect();
            compiled.push((built, params));
        }
        unproven::flow(st, flat, i, kind, broken);
        let (inputs, keys, coercions, _, ok) = self.inputs(i);
        let carried =
            |p: &PortName| !(kind == FlowKind::Retry && matches!(p.as_str(), "attempt" | "seed"));
        let params = compiled.first().map(|(_, p)| p.clone()).unwrap_or_default();
        let bindings: BTreeMap<PortName, PlanInput> = inputs
            .iter()
            .filter(|(p, _)| params.contains(p) && carried(p))
            .map(|(p, v)| (p.clone(), v.clone()))
            .collect();
        let digests: Vec<CacheKey> = compiled
            .iter()
            .map(|(b, _)| body_digest(&b.hashes, &outs_of(&b.body), &b.given))
            .collect();
        let safe = compiled.iter().all(|(b, _)| b.keyable());
        self.built.effects |= compiled.iter().any(|(b, _)| b.effects);
        let mut bodies = compiled.into_iter().map(|(b, _)| b.body);
        let then = bodies.next().unwrap_or_default();
        let (region_kind, settings) = match kind {
            FlowKind::Map => {
                let over = map_over(&n.props);
                (
                    RegionKind::Map { over: over.clone() },
                    json!({ "over": over }),
                )
            }
            FlowKind::Loop => (RegionKind::Loop, json!({})),
            FlowKind::If => (
                RegionKind::If {
                    otherwise: Box::new(bodies.next().unwrap_or_default()),
                    chosen,
                },
                json!({ "chosen": chosen }),
            ),
            FlowKind::Retry => {
                let last = n.props.get("on_exhausted").and_then(Value::as_str) == Some("last");
                let on_exhausted = if last {
                    Exhausted::Last
                } else {
                    Exhausted::Fail
                };
                (
                    RegionKind::Retry { on_exhausted },
                    json!({ "on_exhausted": if last { "last" } else { "fail" } }),
                )
            }
        };
        let hash = region_key(
            &n.ty.to_string(),
            &self.impl_hash(st, i),
            &settings,
            &digests,
            &keys,
        );
        let cacheable = ok && safe && n.spec.cache != CachePolicy::None;
        let r = self.built.body.regions.len();
        self.built.body.regions.push(Region {
            kind: region_kind,
            body: then,
            sources: sources(keys.iter().filter(|(p, _)| bindings.contains_key(*p))),
            bindings,
        });
        let output_types = self.out_types(i);
        let outs: Vec<_> = output_types
            .keys()
            .map(|p| ((i, p.clone()), p.clone()))
            .collect();
        let node = PlanNode {
            path: n.path.clone(),
            ty: n.ty.clone(),
            spec: n.spec.clone(),
            inputs,
            coercions,
            output_types,
            key: cacheable.then_some(hash),
            hash,
            exec: ExecTarget::Region(r),
            resources: ResolvedResources::default(),
            effect: None,
        };
        self.push(node, hash, cacheable, outs);
    }

    fn outputs(&mut self, st: &mut State, tgts: &[Tgt]) {
        for tg in tgts {
            match tg {
                Tgt::Node(i) if self.flat.nodes[*i].alive => {
                    for p in self.t.outs[*i].keys() {
                        if let Some((node, port)) = self.loc.get(&(*i, p.clone())) {
                            self.built.body.outputs.push(PlanOutput {
                                node: *node,
                                port: port.clone(),
                                name: None,
                            });
                        }
                    }
                }
                Tgt::Node(_) => {}
                Tgt::Out { name, src } => match self.flat.chase(src) {
                    FIn::Link(j, p) if self.loc.contains_key(&(j, p.clone())) => {
                        let (node, port) = self.loc[&(j, p)].clone();
                        self.built.body.outputs.push(PlanOutput {
                            node,
                            port,
                            name: name.clone(),
                        });
                    }
                    v @ (FIn::Const(_) | FIn::Param(_)) if self.gives(name.as_ref(), src, &v) => {}
                    _ => {
                        let what = name.as_ref().map_or("an output", |n| n.as_str());
                        let msg = format!(
                            "{what} is not produced by a node (it is a constant or a parameter passed through)"
                        );
                        st.diags
                            .root(Severity::Info, "interface.bind", msg, name.as_ref());
                    }
                },
            }
        }
    }

    /// An output of a region body that is a constant or a parameter: nothing makes it, and the body gives it all the same.
    fn gives(&mut self, name: Option<&PortName>, src: &FIn, v: &FIn) -> bool {
        let (Some(name), Some(types)) = (name, &self.flat.gives) else {
            return false;
        };
        let (pi, ki) = match v {
            FIn::Const(Value::Null) => return false,
            FIn::Const(value) => {
                let own = self.t.src_type(self.flat, src);
                let ty = types.get(name).or(own.as_ref());
                self.constant(ty, value, &mut Vec::new())
            }
            _ => {
                let (pi, ki, _) = self.translate(v, false);
                (pi, ki)
            }
        };
        self.built.body.given.push((name.clone(), pi));
        self.built.given.insert(name.clone(), ki);
        true
    }

    /// A GPU chain member fed by a worker in another environment: the value crosses processes.
    fn chain_split(&self, st: &mut State) {
        let nodes = &self.built.body.nodes;
        for n in nodes.iter().filter(|n| n.resources.chain) {
            let ExecTarget::Worker { env, .. } = &n.exec else {
                continue;
            };
            for v in n.inputs.values() {
                let PlanInput::Link { node, .. } = v else {
                    continue;
                };
                if let ExecTarget::Worker { env: other, .. } = &nodes[*node].exec
                    && other != env
                {
                    let msg = format!(
                        "{} runs in {env} but reads {} from {other}: the value is copied through shared memory",
                        n.path, nodes[*node].path
                    );
                    st.diags.root(Severity::Warning, "chain.split", msg, None);
                }
            }
        }
    }
}

/// A folder a node reads (a `folder` widget on a node that saves nothing): a relative one is inside the
/// document's input folder, as relative input files are, never the worker's current directory. The plan
/// and the key carry the full path, so one workflow in two folders reads (and caches) two folders. An
/// output node's folder is where it saves; the engine resolves that one against the outputs folder.
fn read_folder<'v>(
    cx: &Ctx<'_>,
    spec: &NodeSpec,
    port: &PortName,
    v: &'v Value,
) -> std::borrow::Cow<'v, Value> {
    let reads = !spec.output_node
        && spec
            .input_port(port)
            .is_some_and(|p| matches!(p.widget, Some(WidgetHint::Folder {})));
    match v
        .as_str()
        .filter(|_| reads)
        .and_then(|text| cx.opts.files.folder_of(text))
    {
        Some(dir) => std::borrow::Cow::Owned(Value::String(dir.to_string_lossy().into_owned())),
        None => std::borrow::Cow::Borrowed(v),
    }
}

/// Input files carry the content hash read now (`InputDir::hash_of`), so the key changes when the file does.
fn with_file_hashes(cx: &Ctx<'_>, v: ConstValue) -> ConstValue {
    match v {
        ConstValue::File(mut f) => {
            if let Ok(sha) = cx.opts.files.hash_of(&f) {
                f.sha256 = Some(sha);
            }
            ConstValue::File(f)
        }
        ConstValue::List(items) => {
            ConstValue::List(items.into_iter().map(|i| with_file_hashes(cx, i)).collect())
        }
        other => other,
    }
}

fn outs_of(body: &Body) -> Vec<(Option<PortName>, usize, PortName)> {
    body.outputs
        .iter()
        .map(|o| (o.name.clone(), o.node, o.port.clone()))
        .collect()
}

/// The spec shown for a lifted implicit map: its parameters and outputs.
fn map_spec(params: &[Outer], outs: &BTreeMap<PortName, Type>) -> NodeSpec {
    let inputs: Vec<Value> = params
        .iter()
        .filter_map(|p| Some(json!({"name": p.name, "ty": p.ty.as_ref()?})))
        .collect();
    let outputs: Vec<Value> = outs
        .iter()
        .map(|(n, t)| json!({"name": n, "ty": t}))
        .collect();
    serde_json::from_value(
        json!({"id": "Map", "version": "1.0", "title": "Implicit map", "category": "flow",
        "inputs": inputs, "outputs": outputs, "implementations": []}),
    )
    .expect("a lifted map is always a valid node spec")
}
