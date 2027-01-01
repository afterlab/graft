//! Step 4: type check with arch binding over the flat graph, in topological order. One typing rule
//! (`graft_types::type_node`) as in the editor; constants and required inputs as in validation;
//! capabilities (`PortSpec.requires`) checked against what model files carry (`OutPortSpec.caps_from`).

use crate::diags::Diags;
use crate::flat::{Asked, FIn, FNode, Facts, Flat, Idx};
use crate::prune::Tgt;
use crate::{Ctx, State, modes};
use graft_graph::{ConstProblem, Loader, NodeMode, Parts, check_const, loaders};
use graft_types::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// What the type check learned, per flat node index.
#[derive(Default)]
pub(crate) struct Typed {
    pub typing: Vec<Option<NodeTyping>>,
    /// Concrete output types (unresolved outputs are absent).
    pub outs: Vec<BTreeMap<PortName, Type>>,
    /// Capabilities an output is known to carry (absent: unknown).
    pub caps: Vec<BTreeMap<PortName, BTreeSet<String>>>,
    /// Model files behind a model-handle output (loader files plus patches such as LoRAs).
    pub models: Vec<BTreeMap<PortName, BTreeSet<Sha256>>>,
    /// Size of every resolved model file.
    pub sizes: BTreeMap<Sha256, u64>,
    /// Alive nodes in topological order.
    pub order: Vec<Idx>,
    /// The exact size behind each node's latents, where it is sampled larger (`sizes`).
    pub asked: Vec<Option<Asked>>,
    /// Empty sockets a name of an asset can still fill, with what to say when none does (`left_empty`).
    pub held: Vec<(Idx, PortName, String)>,
    /// Nodes that are untyped because of an error before them.
    caused: BTreeSet<Idx>,
}

impl Typed {
    pub(crate) fn src_type(&self, flat: &Flat, v: &FIn) -> Option<Type> {
        match v {
            FIn::Link(j, p) => self.outs[*j].get(p).cloned(),
            FIn::Param(n) => flat.params.get(n).cloned(),
            FIn::Const(_) => None,
        }
    }
    /// Capabilities of the value an input reads: a link's, or what the caller knows of a parameter.
    pub(crate) fn caps_in<'s>(&'s self, flat: &'s Flat, v: &FIn) -> Option<&'s BTreeSet<String>> {
        match v {
            FIn::Link(j, p) => self.caps[*j].get(p),
            FIn::Param(n) => flat.param_facts.get(n)?.caps.as_ref(),
            FIn::Const(_) => None,
        }
    }
    /// Model files behind the value an input reads (links and parameters).
    pub(crate) fn models_in<'s>(&'s self, flat: &'s Flat, v: &FIn) -> Option<&'s BTreeSet<Sha256>> {
        match v {
            FIn::Link(j, p) => self.models[*j].get(p),
            FIn::Param(n) => flat.param_facts.get(n).map(|f| &f.models),
            FIn::Const(_) => None,
        }
    }
    /// The exact size behind the latent an input reads (links and parameters).
    pub(crate) fn asked_in(&self, flat: &Flat, v: &FIn) -> Option<Asked> {
        match v {
            FIn::Link(j, _) => *self.asked.get(*j)?,
            FIn::Param(n) => flat.param_facts.get(n)?.asked,
            FIn::Const(_) => None,
        }
    }
    /// What a flow body learns about the value bound to one of its parameters.
    pub fn facts(&self, cx: &Ctx<'_>, flat: &Flat, v: &FIn) -> Option<Facts> {
        let (caps, models, from) = match v {
            FIn::Param(n) => return flat.param_facts.get(n).cloned(),
            FIn::Link(j, p) => (
                self.caps[*j].get(p).cloned(),
                self.models[*j].get(p).cloned().unwrap_or_default(),
                flat.nodes[*j].path.to_string(),
            ),
            FIn::Const(_) => {
                let r = resolved_model(cx, Some(v))?;
                (
                    Some(r.capabilities.into_iter().collect()),
                    BTreeSet::from([r.sha256.clone()]),
                    "a constant".to_owned(),
                )
            }
        };
        let sizes = models
            .iter()
            .filter_map(|m| Some((m.clone(), *self.sizes.get(m)?)))
            .collect();
        Some(Facts {
            caps,
            models,
            sizes,
            from,
            asked: self.asked_in(flat, v).map(|a| Asked { by: None, ..a }),
        })
    }
    /// Whether the node runs once for each item of the list on this input (an implicit map).
    pub(crate) fn runs_over(&self, i: Idx, port: &PortName) -> bool {
        let link = self.typing[i].as_ref().and_then(|t| t.links.get(port));
        matches!(link, Some(Ok(Coercion::ImplicitMap)))
    }
    /// The bound type of an input port (variadic instances by their base port).
    pub(crate) fn input_type(&self, i: Idx, port: &PortName) -> Option<&Type> {
        let t = self.typing[i].as_ref()?;
        t.inputs
            .iter()
            .find(|(n, _)| n.as_str() == port.base())
            .and_then(|(_, t)| t.as_ref())
    }
}

pub(crate) fn run(cx: &Ctx<'_>, st: &mut State, flat: &mut Flat) -> Typed {
    name_architectures(cx, flat);
    let n = flat.nodes.len();
    let mut t = Typed {
        typing: vec![None; n],
        outs: vec![BTreeMap::new(); n],
        caps: vec![BTreeMap::new(); n],
        models: vec![BTreeMap::new(); n],
        sizes: flat
            .param_facts
            .values()
            .flat_map(|f| f.sizes.clone())
            .collect(),
        ..Typed::default()
    };
    let order = flat.topo().unwrap_or_else(|cyclic| {
        for &i in &cyclic {
            let node = &flat.nodes[i];
            st.diags.error(
                "graph.cycle",
                format!("{} is part of a cycle", node.path),
                &node.origin,
                &node.path,
                None,
            );
            flat.nodes[i].alive = false;
        }
        flat.topo().unwrap_or_default()
    });
    let consumers = flat.consumers();
    for &i in &order {
        flat.settle(i);
        if !flat.nodes[i].alive {
            continue;
        }
        drop_unknown_ports(&mut st.diags, flat, i);
        current_choices(flat, i);
        hide_outputs(flat, i);
        let typing = type_one(cx, flat, &t, i);
        if flat.nodes[i].mode == NodeMode::Bypass {
            let read: Vec<PortName> = consumers[i].iter().map(|(_, _, out)| out.clone()).collect();
            modes::bypass(&mut st.diags, flat, &t, i, &typing.outputs, &read);
            continue;
        }
        checked(cx, st, flat, &mut t, i, typing);
    }
    t.order = order.into_iter().filter(|&i| flat.nodes[i].alive).collect();
    t
}

/// What the check learns of one node, and what is wrong with it.
fn checked(cx: &Ctx<'_>, st: &mut State, flat: &Flat, t: &mut Typed, i: Idx, typing: NodeTyping) {
    report_typing(&mut st.diags, flat, i, &typing);
    let mut caused = std::mem::take(&mut t.caused);
    check_untyped_links(&mut st.diags, flat, t, i, &mut caused);
    t.caused = caused;
    t.typing[i] = Some(typing);
    check_inputs(cx, &mut st.diags, flat, t, i);
    learned(cx, flat, t, i);
    check_caps(&mut st.diags, flat, t, i);
}

fn learned(cx: &Ctx<'_>, flat: &Flat, t: &mut Typed, i: Idx) {
    t.outs[i] = t.typing[i]
        .iter()
        .flat_map(|ty| &ty.outputs)
        .filter_map(|(p, ty)| Some((p.clone(), ty.clone()?)))
        .collect();
    t.caps[i] = caps_of(cx, flat, t, i);
    t.models[i] = models_of(cx, flat, t, i);
}

/// Checks the nodes that were added behind `before` as [`run`] does, and types those whose inputs changed again. What
/// folding made of the others stays as it was judged; only the models and capabilities behind their values are read anew.
pub(crate) fn added(
    cx: &Ctx<'_>,
    st: &mut State,
    flat: &mut Flat,
    t: &mut Typed,
    before: usize,
    touched: &BTreeSet<Idx>,
) {
    let n = flat.nodes.len();
    t.typing.resize(n, None);
    t.outs.resize(n, BTreeMap::new());
    t.caps.resize(n, BTreeMap::new());
    t.models.resize(n, BTreeMap::new());
    let order = flat.topo().unwrap_or_default();
    for &i in &order {
        flat.settle(i);
        if i >= before {
            let typing = type_one(cx, flat, t, i);
            checked(cx, st, flat, t, i, typing);
        } else {
            if touched.contains(&i) {
                let typing = type_one(cx, flat, t, i);
                report_typing(&mut st.diags, flat, i, &typing);
                t.typing[i] = Some(typing);
            }
            learned(cx, flat, t, i);
            if touched.contains(&i) {
                check_caps(&mut st.diags, flat, t, i);
            }
        }
    }
    t.order = order;
}

/// The sockets that stayed empty although a name could have filled them.
pub(crate) fn left_empty(diags: &mut Diags, flat: &Flat, t: &Typed) {
    for (i, port, what) in &t.held {
        let node = &flat.nodes[*i];
        let empty = matches!(node.inputs.get(port), None | Some(FIn::Const(Value::Null)));
        if node.alive && empty && !diags.has_error_at(&node.origin) {
            diags.error("input.required", what, &node.origin, &node.path, Some(port));
        }
    }
}

/// A choice by its former name (from a recipe field, a subgraph's socket or `--set`) is the one it is now.
fn current_choices(flat: &mut Flat, i: Idx) {
    let node = &mut flat.nodes[i];
    for (port, input) in &mut node.inputs {
        if let FIn::Const(value) = input
            && let Some(p) = node.spec.input_port(port)
            && let Some(now) = p.constraints.current_choice(value)
        {
            *value = now;
        }
    }
}

/// The outputs the node has with its settings (`OutPortSpec::when`), as the editor shows them. Here a value that came
/// through a subgraph's socket is known; only one another node makes is not, and then every output stands.
fn hide_outputs(flat: &mut Flat, i: Idx) {
    let node = &mut flat.nodes[i];
    let set = |port: &PortName| match node.inputs.get(port) {
        None => Setting::Unset,
        Some(FIn::Const(value)) => Setting::Value(value),
        Some(_) => Setting::Linked,
    };
    let missing = |o: &OutPortSpec| {
        let setting = node.spec.missing_setting(o, &set)?;
        Some((o.name.clone(), NodeSpec::setting_words(setting)))
    };
    let hidden: BTreeMap<_, _> = node.spec.outputs.iter().filter_map(missing).collect();
    if let Some(spec) = node.spec.with_settings(&set) {
        node.spec = std::sync::Arc::new(spec);
        node.hidden = hidden;
    }
}

/// Outputs of the run, or of a body, that read one its node does not give.
pub(crate) fn hidden_targets(diags: &mut Diags, flat: &Flat, tgts: &[Tgt]) {
    for tgt in tgts {
        let Tgt::Out { src, .. } = tgt else {
            continue;
        };
        if let FIn::Link(j, out) = flat.chase(src)
            && let Some(setting) = flat.nodes[j].hidden.get(&out)
        {
            let node = &flat.nodes[j];
            let msg = format!("{} gives its output {out} only when {setting}", node.path);
            diags.error("output.hidden", msg, &node.origin, &node.path, Some(&out));
        }
    }
}

fn drop_unknown_ports(diags: &mut Diags, flat: &mut Flat, i: Idx) {
    let node = &flat.nodes[i];
    let unknown: Vec<PortName> = node
        .inputs
        .keys()
        .filter(|p| node.spec.input_port(p).is_none())
        .cloned()
        .collect();
    for p in &unknown {
        diags.warn(
            "port.unknown",
            format!("{} has no input {p}", node.spec.title),
            &node.origin,
            &node.path,
            Some(p),
        );
    }
    for p in unknown {
        flat.nodes[i].inputs.remove(&p);
    }
}

/// What a node's inputs hold, as `graft_graph::loaders` reads them.
fn held(node: &FNode) -> impl Fn(&PortName) -> Option<Value> {
    |port| match node.inputs.get(port)? {
        FIn::Const(v) => Some(v.clone()),
        _ => Some(Value::Null),
    }
}

/// The architecture of the model file on input `port` of a loader, which binds its variable `tp`.
fn file_arch(cx: &Ctx<'_>, flat: &Flat, i: Idx, tp: &TypeParam, port: &PortName) -> Option<ArchId> {
    let node = &flat.nodes[i];
    let model = serde_json::from_value::<ModelRef>(flat.constant(i, port)?.clone()).ok()?;
    let text = |p: &PortName| flat.constant(i, p)?.as_str().map(str::to_owned);
    let loader = Loader::new(&node.ty, &node.spec, tp, port, text);
    cx.opts.models.arch_for(&model, &loader)
}

/// A file reference without an architecture gets the one its loader is typed with, so the worker and the
/// capability check mean the same thing by it.
fn name_architectures(cx: &Ctx<'_>, flat: &mut Flat) {
    for i in 0..flat.nodes.len() {
        let spec = flat.nodes[i].spec.clone();
        for tp in &spec.type_params {
            let (Some(BindRule::FromModelFile(port))
            | Some(BindRule::FromInputOrModelFile { file: port, .. })) = &tp.bind
            else {
                continue;
            };
            let Some(arch) = file_arch(cx, flat, i, tp, port) else {
                continue;
            };
            if let Some(FIn::Const(Value::Object(model))) = flat.nodes[i].inputs.get_mut(port)
                && model.get("arch").is_none_or(Value::is_null)
            {
                model.insert("arch".into(), arch.as_str().into());
            }
        }
    }
}

fn type_one(cx: &Ctx<'_>, flat: &Flat, t: &Typed, i: Idx) -> NodeTyping {
    let node = &flat.nodes[i];
    let links = node
        .inputs
        .iter()
        .filter_map(|(p, v)| Some((p.clone(), t.src_type(flat, v)?)))
        .collect();
    let consts = node.inputs.iter().filter_map(|(p, v)| match v {
        FIn::Const(c) if !c.is_null() => Some((p.clone(), c.clone())),
        _ => None,
    });
    let mut bound = BTreeMap::new();
    for tp in &node.spec.type_params {
        let arch = match &tp.bind {
            Some(BindRule::FromInput(port)) => flat
                .constant(i, port)
                .and_then(Value::as_str)
                .filter(|s| ArchId::is_valid(s))
                .map(ArchId::new),
            Some(BindRule::FromModelFile(port)) => file_arch(cx, flat, i, tp, port),
            Some(BindRule::FromInputOrModelFile { .. })
                if loaders::is_auto_family(&node.spec, &held(node)) =>
            {
                None // `check_inputs` says what to set
            }
            Some(BindRule::FromInputOrModelFile { input, file }) => flat
                .constant(i, input)
                .and_then(Value::as_str)
                .filter(|s| *s != BindRule::AUTO && ArchId::is_valid(s))
                .map(ArchId::new)
                .or_else(|| file_arch(cx, flat, i, tp, file)),
            None => None,
        };
        bound.extend(arch.map(|a| (tp.name.clone(), a)));
    }
    type_node_consts(&node.spec, &links, &consts.collect(), &bound)
}

/// A link that reads an output whose type is still unknown (its producer has a type variable nothing
/// binds) would carry no value at run time: an error, not a silent `null`. Not reported when the
/// producer has an error already, or is untyped because of one upstream (`caused`): a missing model
/// leaves every node after its loader untyped, and the loader's line is the one that matters.
fn check_untyped_links(
    diags: &mut Diags,
    flat: &Flat,
    t: &Typed,
    i: Idx,
    caused: &mut BTreeSet<Idx>,
) {
    let node = &flat.nodes[i];
    for (port, v) in &node.inputs {
        let FIn::Link(j, out) = v else { continue };
        let src = &flat.nodes[*j];
        if caused.contains(j) || diags.has_error_at(&src.origin) {
            caused.insert(i);
            continue;
        }
        if let Some(setting) = src.hidden.get(out) {
            let msg = format!(
                "{port} is linked from {out} of {}, which is there only when {setting}",
                src.path
            );
            diags.error("output.hidden", msg, &node.origin, &node.path, Some(port));
            caused.insert(i);
            continue;
        }
        if t.typing[*j].is_some()
            && !t.outs[*j].contains_key(out)
            && src.spec.outputs.iter().any(|o| &o.name == out)
        {
            let msg = format!(
                "{port} reads {}:{out}, whose type is unknown: a type variable of {} is not bound (link or set its input)",
                src.path, src.spec.title
            );
            diags.error("type.unbound", msg, &node.origin, &node.path, Some(port));
        }
    }
}

fn report_typing(diags: &mut Diags, flat: &Flat, i: Idx, typing: &NodeTyping) {
    let node = &flat.nodes[i];
    for (_, m) in &typing.bind_errors {
        diags.error("type.arch", m.to_string(), &node.origin, &node.path, None);
    }
    for (port, r) in &typing.links {
        if let Err(m) = r {
            let code = if matches!(m, Mismatch::Arch { .. }) {
                "type.arch"
            } else {
                "type.mismatch"
            };
            diags.error(
                code,
                format!("{port}: {m}"),
                &node.origin,
                &node.path,
                Some(port),
            );
        }
    }
}

/// Constants against the bound port types, link/const-only ports, required inputs, model presence.
fn check_inputs(cx: &Ctx<'_>, diags: &mut Diags, flat: &Flat, t: &mut Typed, i: Idx) {
    let node = &flat.nodes[i];
    let at = |diags: &mut Diags, code: &str, msg: String, port: &PortName| {
        diags.error(code, msg, &node.origin, &node.path, Some(port))
    };
    for (port, v) in &node.inputs {
        let Some(ps) = node.spec.input_port(port) else {
            continue;
        };
        let FIn::Const(value) = v else {
            if ps.const_only {
                at(
                    diags,
                    "type.mismatch",
                    format!("{port} only accepts a constant"),
                    port,
                );
            }
            continue;
        };
        if ps.link_only && !value.is_null() {
            at(
                diags,
                "type.mismatch",
                format!("{port} only accepts a link"),
                port,
            );
            continue;
        }
        let ty = t.input_type(i, port).cloned();
        match check_const(ty.as_ref(), ps, value) {
            Ok(()) => {}
            Err(ConstProblem::Invalid(m)) => {
                at(diags, "type.mismatch", format!("{port}: {m}"), port)
            }
            Err(ConstProblem::Range(m)) => at(diags, "input.range", format!("{port}: {m}"), port),
            Err(ConstProblem::Choice(m)) => at(diags, "input.choice", format!("{port}: {m}"), port),
        }
        for f in file_refs(ty.as_ref(), value) {
            if let Err(why) = cx.opts.files.hash_of(&f) {
                at(
                    diags,
                    "file.missing",
                    format!("{port}: input file {} cannot be read ({why})", f.path),
                    port,
                );
            }
        }
        if let (Some(Type::ModelFile(_) | Type::ModelDir(_)), Ok(m)) =
            (&ty, serde_json::from_value::<ModelRef>(value.clone()))
        {
            match cx.model(&m) {
                Some(r) => {
                    t.sizes.insert(r.sha256.clone(), r.size);
                    let types = crate::Types(cx.opts.models);
                    if let Some(other) =
                        loaders::other_loader_for(cx.specs, &node.spec, ps, &m, &types)
                    {
                        at(diags, "model.wrong_loader", other.message.clone(), port);
                        if node.origin.exact
                            && let Some(d) = diags.0.last_mut()
                        {
                            d.diag.fix = Some(other.fix(&node.origin.scope, &node.origin.node));
                        }
                    }
                }
                None => {
                    let how = cx
                        .opts
                        .models
                        .download_hint(&m)
                        .map(|h| format!("; {h}"))
                        .unwrap_or_default();
                    at(
                        diags,
                        "model.missing",
                        format!("{port}: {}{how}", m.not_installed()),
                        port,
                    );
                }
            }
        }
    }
    let types = crate::Types(cx.opts.models);
    if let Some((port, why)) = loaders::family_unknown(&node.spec, &held(node), &types) {
        at(diags, "input.required", why, &port);
    }
    for p in node
        .spec
        .inputs
        .iter()
        .filter(|p| !p.optional && p.default.is_none())
    {
        let filled = |v: &FIn| !matches!(v, FIn::Const(Value::Null));
        let inputs = node.inputs.iter().map(|(k, v)| (k, filled(v)));
        if let Some(parts) = Parts::new(&node.ty, p, inputs, names_of(node)) {
            if let Some((port, what)) = parts.missing(&node.spec.title) {
                let named = !cx.doc.assets.is_empty()
                    && (node.spec.references.as_ref())
                        .is_some_and(|r| crate::assets::fills(r, &p.name));
                if named {
                    t.held.push((i, port, what));
                } else {
                    at(diags, "input.required", what, &port);
                }
            }
        } else if !node.inputs.get(&p.name).is_some_and(filled) {
            let what = format!("{} needs a value or a link", p.name);
            let named = !cx.doc.assets.is_empty()
                && (node.spec.references.as_ref())
                    .is_some_and(|r| crate::assets::fills(r, &p.name));
            if named {
                t.held.push((i, p.name.clone(), what));
            } else {
                at(diags, "input.required", what, &p.name);
            }
        }
    }
    let set = |name: &str| {
        node.inputs
            .iter()
            .any(|(k, v)| k.base() == name && !matches!(v, FIn::Const(Value::Null)))
    };
    for group in node.spec.unmet_groups(set) {
        let names: Vec<&str> = group.iter().map(PortName::as_str).collect();
        at(
            diags,
            "input.required",
            format!("set at least one of {}", names.join(" or ")),
            &group[0],
        );
    }
}

/// The names a String template gives its values.
fn names_of(node: &crate::flat::FNode) -> Option<&str> {
    match node.inputs.get(&PortName::new("names")) {
        Some(FIn::Const(v)) => v.as_str(),
        _ => None,
    }
}

/// The input-file references a constant of a `File` (or `List<File>`) port holds.
fn file_refs(ty: Option<&Type>, value: &Value) -> Vec<FileRef> {
    match (ty, value) {
        (Some(Type::File(_)), v) => serde_json::from_value(v.clone()).into_iter().collect(),
        (Some(Type::List(e)), Value::Array(items)) => {
            items.iter().flat_map(|i| file_refs(Some(e), i)).collect()
        }
        _ => Vec::new(),
    }
}

/// The model reference a constant input holds, resolved.
fn resolved_model(cx: &Ctx<'_>, v: Option<&FIn>) -> Option<crate::ResolvedModel> {
    let Some(FIn::Const(value)) = v else {
        return None;
    };
    cx.model(&serde_json::from_value::<ModelRef>(value.clone()).ok()?)
}

/// Capabilities per output: `caps_from` a model-file input (or the value linked there), or, for an
/// output typed by a whole-type variable (`Switch`, `ListIndex`), what every input of that variable
/// is known to carry.
fn caps_of(cx: &Ctx<'_>, flat: &Flat, t: &Typed, i: Idx) -> BTreeMap<PortName, BTreeSet<String>> {
    let node = &flat.nodes[i];
    let linked = |v: &FIn| t.caps_in(flat, v).cloned();
    let mut out = BTreeMap::new();
    for o in &node.spec.outputs {
        let caps = match &o.caps_from {
            Some(port) => match node.inputs.get(port) {
                Some(v @ (FIn::Link(..) | FIn::Param(_))) => linked(v),
                v => resolved_model(cx, v).map(|r| r.capabilities.into_iter().collect()),
            },
            None => var_of(&o.ty).and_then(|var| {
                let sets: Vec<Option<BTreeSet<String>>> = node
                    .inputs
                    .iter()
                    .filter(|(p, _)| {
                        node.spec
                            .input_port(p)
                            .is_some_and(|ps| var_of(&ps.ty) == Some(var))
                    })
                    .map(|(_, v)| linked(v))
                    .collect();
                let first = sets.first()?.clone()?;
                sets.into_iter().try_fold(first, |acc, s| {
                    Some(acc.intersection(&s?).cloned().collect())
                })
            }),
        };
        out.extend(caps.map(|c| (o.name.clone(), c)));
    }
    out
}

fn var_of(ty: &TypeExpr) -> Option<&VarName> {
    match ty {
        TypeExpr::Var(v) => Some(v),
        TypeExpr::List(e) => var_of(e),
        _ => None,
    }
}

fn check_caps(diags: &mut Diags, flat: &Flat, t: &Typed, i: Idx) {
    let node = &flat.nodes[i];
    for (port, v) in &node.inputs {
        let Some(ps) = node.spec.input_port(port) else {
            continue;
        };
        let Some(have) = t.caps_in(flat, v) else {
            continue;
        };
        let missing: Vec<&String> = ps.requires.iter().filter(|c| !have.contains(*c)).collect();
        if missing.is_empty() {
            continue;
        }
        let src = match v {
            FIn::Link(j, _) => flat.nodes[*j].path.to_string(),
            FIn::Param(n) => format!(
                "{} (passed in as ${n})",
                flat.param_facts
                    .get(n)
                    .map_or("the caller", |f| f.from.as_str())
            ),
            FIn::Const(_) => continue,
        };
        let vae = matches!(t.input_type(i, port), Some(Type::Vae(_)));
        if vae && missing.iter().any(|c| c.as_str() == "encoder") {
            let msg = format!(
                "{port}: the VAE from {src} cannot encode (decoder-only file); use a VAE with an encoder"
            );
            diags.error("vae.no_encoder", msg, &node.origin, &node.path, Some(port));
        } else {
            let list = missing
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            diags.error(
                "capability.missing",
                format!("{port}: the value from {src} lacks {list}"),
                &node.origin,
                &node.path,
                Some(port),
            );
        }
    }
}

/// A model-handle output (`Model`, `Clip`, `Vae`, `Opaque`) carries this node's model-file inputs plus
/// the files behind the handles of the same kind it reads: a LoRA's `clip` carries the text encoders and
/// the LoRA, not the diffusion model.
fn models_of(cx: &Ctx<'_>, flat: &Flat, t: &Typed, i: Idx) -> BTreeMap<PortName, BTreeSet<Sha256>> {
    let node = &flat.nodes[i];
    let own: BTreeSet<Sha256> = node
        .inputs
        .values()
        .filter_map(|v| resolved_model(cx, Some(v)).map(|r| r.sha256))
        .collect();
    let mut out = BTreeMap::new();
    for (port, ty) in &t.outs[i] {
        let Some(kind) = handle_kind(ty) else {
            continue;
        };
        let mut files = own.clone();
        for v in node.inputs.values() {
            let src = t.src_type(flat, v);
            if src.as_ref().and_then(handle_kind) == Some(kind.clone()) {
                files.extend(t.models_in(flat, v).into_iter().flatten().cloned());
            }
        }
        out.insert(port.clone(), files);
    }
    out
}

/// The kind of model handle a type is (`None` for ordinary values).
fn handle_kind(ty: &Type) -> Option<String> {
    match ty {
        Type::Model(_) => Some("model".into()),
        Type::Clip(_) => Some("clip".into()),
        Type::Vae(_) => Some("vae".into()),
        Type::Opaque(k) => Some(k.to_string()),
        Type::List(e) => handle_kind(e),
        _ => None,
    }
}
