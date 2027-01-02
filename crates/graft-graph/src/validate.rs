//! Document validation: the diagnostics of `docs/contracts/core-api.md` §4 that can be judged from
//! the document, the node specs and the model registry. Compile-time checks (capabilities, list
//! lengths, environment chains, effect approval) belong to the compiler and the engine.

use crate::constant::{ConstProblem, check_const};
use crate::topology::{call_cycle, cyclic_nodes};
use crate::typer::{HiddenOutput, Typer};
use crate::*;
use graft_types::*;
use serde_json::{Value, json};

struct Out(Vec<Diagnostic>);

impl Out {
    fn push(
        &mut self,
        severity: Severity,
        code: &str,
        message: String,
        scope: &Scope,
        node: Option<&NodeId>,
        port: Option<&PortName>,
    ) -> &mut Diagnostic {
        self.0.push(Diagnostic {
            severity,
            code: code.to_owned(),
            message,
            scope: scope.clone(),
            node: node.cloned(),
            port: port.cloned(),
            port_label: None,
            hint: None,
            fix: None,
            download: None,
            id: None,
        });
        self.0.last_mut().expect("just pushed")
    }

    /// Something reads an output that is not there with the settings its node has now; the fix brings it back.
    fn hidden(
        &mut self,
        message: String,
        hidden: HiddenOutput,
        scope: &Scope,
        node: Option<&NodeId>,
        port: &PortName,
    ) {
        let label = match &hidden.bring {
            EditOp::SetInput { to, value, .. } => {
                format!("Set {} to {}", to.port, value.as_str().unwrap_or_default())
            }
            _ => "Bring the output back".to_owned(),
        };
        self.push(
            Severity::Error,
            "output.hidden",
            message,
            scope,
            node,
            Some(port),
        )
        .fix = Some(fix(label, hidden.bring));
    }
}

fn fix(label: String, op: EditOp) -> Transaction {
    Transaction {
        ops: vec![op],
        label: Some(label),
        coalesce: None,
    }
}

/// The problems of a document that needs no session: ids, types, values and models, not what only a run or the disk shows.
pub fn validate(doc: &GraphDoc, specs: &dyn SpecSource, models: &dyn ModelTypes) -> Diagnostics {
    let typer = Typer::new(doc, specs, models);
    let mut out = Out(Vec::new());
    for scope in doc.scopes() {
        for id in cyclic_nodes(doc, &scope) {
            out.push(
                Severity::Error,
                "graph.cycle",
                format!("{id} is part of a cycle"),
                &scope,
                Some(&id),
                None,
            );
        }
        let Some(nodes) = doc.scope_nodes(&scope) else {
            continue;
        };
        let framed = doc.frame_modes(&scope);
        for (id, node) in nodes.iter() {
            let mode = framed.get(id).copied().unwrap_or(node.mode);
            check_node(&mut out, &typer, &scope, id, node, mode);
        }
        check_named(&mut out, &scope, nodes);
    }
    if let Some(cycle) = call_cycle(doc) {
        for sg in cycle {
            out.push(
                Severity::Error,
                "graph.cycle",
                format!("subgraph {sg} calls itself"),
                &Scope::Subgraph(sg),
                None,
                None,
            );
        }
    }
    check_subgraph_outputs(&mut out, &typer);
    check_interface(&mut out, &typer);
    let mut diagnostics = Diagnostics(out.0);
    diagnostics.label_ports(doc, specs);
    diagnostics.give_ids(doc);
    diagnostics
}

/// The problems of these nodes alone, as [`validate`] finds them: not those of a whole scope, such as a cycle.
pub(crate) fn problems_of(
    typer: &Typer,
    nodes: &[(Scope, NodeId)],
    specs: &dyn SpecSource,
) -> Vec<Diagnostic> {
    let mut out = Out(Vec::new());
    for (scope, id) in nodes {
        if let Some(node) = typer.doc.node(scope, id) {
            let framed = typer.doc.frame_modes(scope);
            let mode = framed.get(id).copied().unwrap_or(node.mode);
            check_node(&mut out, typer, scope, id, node, mode);
        }
    }
    let mut diagnostics = Diagnostics(out.0);
    diagnostics.label_ports(typer.doc, specs);
    diagnostics.give_ids(typer.doc);
    diagnostics.0
}

/// Named wires (Set and Get) of one scope: a name that is empty or fed by a link, a name two Sets
/// give, and a Get whose name no Set in this scope gives (names do not cross subgraph boundaries).
fn check_named(out: &mut Out, scope: &Scope, nodes: &NodeMap) {
    use crate::named::{self, NamedKind, ScopeWires};
    let wires = ScopeWires::of(nodes);
    let name_port = PortName::new(named::NAME);
    for (id, node) in nodes.iter() {
        let Some(kind) = named::kind(&node.ty) else {
            continue;
        };
        let what = if kind == NamedKind::Set { "Set" } else { "Get" };
        let name = match named::name_of(node) {
            None => {
                out.push(
                    Severity::Error,
                    "named.name",
                    format!("{what} takes its name as a constant, not from a link"),
                    scope,
                    Some(id),
                    Some(&name_port),
                );
                continue;
            }
            Some(n) if n.is_empty() => {
                out.push(
                    Severity::Error,
                    "named.name",
                    format!("{what} needs a name"),
                    scope,
                    Some(id),
                    Some(&name_port),
                );
                continue;
            }
            Some(n) => n,
        };
        match kind {
            NamedKind::Set => {
                let all = wires.sets.get(&name).map_or(&[][..], Vec::as_slice);
                if all.len() > 1 {
                    let others: Vec<String> = all
                        .iter()
                        .filter(|s| *s != id)
                        .map(ToString::to_string)
                        .collect();
                    out.push(
                        Severity::Error,
                        "named.duplicate",
                        format!(
                            "the name {name:?} is set more than once in this graph (also by {})",
                            others.join(", ")
                        ),
                        scope,
                        Some(id),
                        Some(&name_port),
                    );
                }
            }
            NamedKind::Get if !wires.sets.contains_key(&name) => {
                out.push(
                    Severity::Error,
                    "named.missing",
                    format!("no Set gives the name {name:?} in this graph"),
                    scope,
                    Some(id),
                    Some(&name_port),
                )
                .hint = Some(
                    "add a Set with this name (names do not cross subgraph boundaries)".to_owned(),
                );
            }
            NamedKind::Get => {}
        }
    }
}

/// `mode` is the node's effective mode (its frame's when a non-active frame holds it).
fn check_node(
    out: &mut Out,
    typer: &Typer,
    scope: &Scope,
    id: &NodeId,
    node: &Node,
    mode: NodeMode,
) {
    let Some(spec) = typer.instance_spec(node) else {
        let (message, hint) = typer.doc.requires.unknown_node(&node.ty);
        out.push(
            Severity::Error,
            "node.unknown",
            message,
            scope,
            Some(id),
            None,
        )
        .hint = Some(hint);
        check_links(out, typer, scope, id, node, None);
        return;
    };
    if let Some(why) = &spec.deprecated {
        out.push(
            Severity::Warning,
            "node.deprecated",
            format!("{} is deprecated: {why}", spec.title),
            scope,
            Some(id),
            None,
        );
    }
    check_links(out, typer, scope, id, node, Some(&spec));
    let typing = typer.typing(scope, id);
    if let Some(t) = &typing {
        for (_, m) in &t.bind_errors {
            out.push(
                Severity::Error,
                "type.arch",
                m.to_string(),
                scope,
                Some(id),
                None,
            );
        }
        if !spec.type_params.is_empty()
            && t.outputs.iter().any(|(_, ty)| ty.is_none())
            && crate::named::kind(&node.ty).is_none()
        {
            let why = typer.family_unknown(&spec, node);
            out.push(
                Severity::Info,
                "type.unbound",
                why.unwrap_or_else(|| {
                    format!("{} has not been given an architecture yet", spec.title)
                }),
                scope,
                Some(id),
                None,
            );
        }
    }
    for (port, input) in &node.inputs {
        let Some(ps) = spec.input_port(port) else {
            out.push(
                Severity::Warning,
                "port.unknown",
                format!("{} has no input {port}", spec.title),
                scope,
                Some(id),
                Some(port),
            );
            continue;
        };
        match input {
            Input::Link { .. } => {
                if let Some(Err(m)) = typing.as_ref().and_then(|t| t.links.get(port)) {
                    let code = if matches!(m, Mismatch::Arch { .. }) {
                        "type.arch"
                    } else {
                        "type.mismatch"
                    };
                    let to = InPortRef {
                        node: id.clone(),
                        port: port.clone(),
                    };
                    out.push(
                        Severity::Error,
                        code,
                        m.to_string(),
                        scope,
                        Some(id),
                        Some(port),
                    )
                    .fix = Some(fix(
                        format!("Disconnect {to}"),
                        EditOp::Disconnect {
                            scope: scope.clone(),
                            to,
                        },
                    ));
                }
                if ps.const_only {
                    out.push(
                        Severity::Error,
                        "type.mismatch",
                        format!("{port} only accepts a constant"),
                        scope,
                        Some(id),
                        Some(port),
                    );
                }
            }
            Input::Const { value } => {
                let ty = typing.as_ref().and_then(|t| {
                    t.inputs
                        .iter()
                        .find(|(n, _)| n.as_str() == port.base())
                        .and_then(|(_, t)| t.clone())
                });
                let archs = model_archs(&spec, node, ps);
                let models = typer.models();
                check_constant(
                    out,
                    scope,
                    (id, node),
                    port,
                    ps,
                    ty.as_ref(),
                    value,
                    &archs,
                    models,
                );
                if let Ok(m) = serde_json::from_value::<ModelRef>(value.clone())
                    && let Some(other) =
                        loaders::other_loader_for(typer.specs(), &spec, ps, &m, models)
                {
                    out.push(
                        Severity::Error,
                        "model.wrong_loader",
                        other.message.clone(),
                        scope,
                        Some(id),
                        Some(port),
                    )
                    .fix = Some(other.fix(scope, id));
                }
            }
        }
    }
    if mode != NodeMode::Muted {
        check_required(out, typer.doc, scope, id, node, &spec);
    }
    check_flow(out, typer, scope, id, node, &spec);
}

/// Every link names an existing source node (or subgraph input) and output port.
fn check_links(
    out: &mut Out,
    typer: &Typer,
    scope: &Scope,
    id: &NodeId,
    node: &Node,
    _spec: Option<&NodeSpec>,
) {
    for (port, input) in &node.inputs {
        let Input::Link { from } = input else {
            continue;
        };
        let exists = if from.node.is_subgraph_inputs() {
            matches!(scope, Scope::Subgraph(sg) if typer.doc.subgraphs.get(sg).is_some_and(|s| s.inputs.iter().any(|p| p.name == from.port)))
        } else {
            match typer.node_spec(scope, &from.node) {
                Ok((_, s)) => s.outputs.iter().any(|o| o.name == from.port),
                Err(EditError::UnknownNodeType { .. }) => true,
                Err(_) => false,
            }
        };
        if !exists && let Some(hidden) = typer.hidden_output(scope, from) {
            out.hidden(
                format!(
                    "{port} is linked from {} of {}, which is there only when {}",
                    from.port, from.node, hidden.setting
                ),
                hidden,
                scope,
                Some(id),
                port,
            );
        } else if !exists {
            out.push(
                Severity::Error,
                "node.unknown",
                format!("{port} is linked from {from}, which does not exist"),
                scope,
                Some(id),
                Some(port),
            );
        }
    }
}

/// The architectures (or detected sub-types) the model input `port` of `node` takes, empty for every file of
/// its kind: what its picker lists, with the values the node's other inputs hold now.
pub fn model_archs(spec: &NodeSpec, node: &Node, port: &PortSpec) -> Vec<ArchId> {
    let text = |name: &PortName| {
        let set = match node.inputs.get(name) {
            Some(Input::Const { value }) if !value.is_null() => Some(value),
            _ => None,
        };
        let value = set.or_else(|| spec.input_port(name)?.default.as_ref())?;
        value.as_str().map(str::to_owned)
    };
    port.widget
        .as_ref()
        .map(|w| w.model_archs(text))
        .unwrap_or_default()
}

/// An open slot (a `*` name) with the architecture its input takes: the one another input chose (a text
/// encoder's `family`, which may have changed since the slot was written), else the only one there is when the
/// reference names none. Any other reference stays as it is.
fn open_slot(mut m: ModelRef, port: &PortSpec, archs: &[ArchId]) -> ModelRef {
    let follows = matches!(
        &port.widget,
        Some(WidgetHint::Model {
            arch_from: Some(_),
            ..
        })
    );
    if m.name.contains('*')
        && let [only] = archs
        && (follows || m.arch.is_none())
    {
        m.arch = Some(only.clone());
    }
    m
}

/// "the Qwen3 4B text encoder or the Qwen3 8B text encoder", for a slot that names no architecture while its
/// input takes a few.
fn releases(m: &ModelRef, archs: &[ArchId]) -> Option<String> {
    if m.arch.is_some() || archs.is_empty() || archs.len() > 3 {
        return None;
    }
    let names: Option<Vec<&str>> = archs
        .iter()
        .map(|a| release_of(m.kind.as_str(), a.as_str()))
        .collect();
    Some(names?.join(" or "))
}

#[allow(clippy::too_many_arguments)]
fn check_constant(
    out: &mut Out,
    scope: &Scope,
    (id, node): (&NodeId, &Node),
    port: &PortName,
    ps: &PortSpec,
    ty: Option<&Type>,
    value: &Value,
    archs: &[ArchId],
    models: &dyn ModelTypes,
) {
    if ps.link_only && !value.is_null() {
        out.push(
            Severity::Error,
            "type.mismatch",
            format!("{port} only accepts a link"),
            scope,
            Some(id),
            Some(port),
        );
        return;
    }
    match check_const(ty, ps, value) {
        Ok(()) => {}
        Err(ConstProblem::Invalid(m)) => {
            out.push(
                Severity::Error,
                "type.mismatch",
                format!("{port}: {m}"),
                scope,
                Some(id),
                Some(port),
            );
            return;
        }
        Err(ConstProblem::Choice(m)) => {
            out.push(
                Severity::Error,
                "input.choice",
                format!("{port}: {m}"),
                scope,
                Some(id),
                Some(port),
            );
            return;
        }
        Err(ConstProblem::Range(m)) => {
            let d = out.push(
                Severity::Error,
                "input.range",
                format!("{port}: {m}"),
                scope,
                Some(id),
                Some(port),
            );
            let (lo, hi) = (
                ps.constraints.min.unwrap_or(f64::MIN),
                ps.constraints.max.unwrap_or(f64::MAX),
            );
            // A manifest may declare an empty range (min above max) or a NaN bound: there is no value to
            // offer then, and `f64::clamp` would panic.
            if let Some(n) = value.as_f64()
                && lo <= hi
            {
                let clamped = n.clamp(lo, hi);
                let v = if ty == Some(&Type::Int) {
                    json!(clamped as i64)
                } else {
                    json!(clamped)
                };
                let to = InPortRef {
                    node: id.clone(),
                    port: port.clone(),
                };
                d.fix = Some(fix(
                    format!("Set {to} to {clamped}"),
                    EditOp::SetInput {
                        scope: scope.clone(),
                        to,
                        value: v,
                    },
                ));
            }
            return;
        }
    }
    if matches!(ty, Some(Type::ModelFile(_) | Type::ModelDir(_)))
        && let Ok(m) = serde_json::from_value::<ModelRef>(value.clone())
    {
        match models.status(&m) {
            ModelStatus::Present => {}
            ModelStatus::Missing => {
                let m = open_slot(m, ps, archs);
                let declared = models.declared_at(node, port, &m);
                let hint = match &declared {
                    Some(d) => format!(
                        "Download it (plugin {} declares it): Download in the app, or `graft models download {} {}`",
                        d.plugin, d.plugin, d.model
                    ),
                    None => "Locate the file or download it".to_owned(),
                };
                // An open slot (a template's `*`) names what it needs: the declared model of its kind and
                // architecture, else the releases its input takes.
                let message = match &declared {
                    Some(d) if !d.title.is_empty() => m.not_installed_but(Some(&d.title)),
                    _ => m.not_installed_but(releases(&m, archs).as_deref()),
                };
                let d = out.push(
                    Severity::Warning,
                    "model.missing",
                    message,
                    scope,
                    Some(id),
                    Some(port),
                );
                d.hint = Some(hint);
                d.download = declared;
            }
            ModelStatus::HashChanged => {
                out.push(
                    Severity::Warning,
                    "model.hash_changed",
                    format!(
                        "{} is a different file than the one this graph was made with",
                        m.name
                    ),
                    scope,
                    Some(id),
                    Some(port),
                );
            }
            ModelStatus::Unsupported(why) => {
                out.push(
                    Severity::Error,
                    "model.unsupported",
                    format!("{} is not a supported model ({why})", m.name),
                    scope,
                    Some(id),
                    Some(port),
                );
            }
        }
    }
}

/// Whether the names in the texts of `node` bring files for its socket `port`. A text that comes over a wire counts when
/// the workflow has names at all: what it says shows only in a run, which looks again.
fn names_bring(doc: &GraphDoc, node: &Node, spec: &NodeSpec, port: &PortName) -> bool {
    use graft_types::asset_names::find_names;
    let Some(takes) = spec.references.as_ref().filter(|_| !doc.assets.is_empty()) else {
        return false;
    };
    let kinds = [FileKind::Picture, FileKind::Video, FileKind::Sound];
    let fits = |b: &AssetBinding| {
        let mut files = b.files.iter();
        files.any(|f| match takes.input.as_ref() == Some(port) {
            true => kinds.contains(&f.kind),
            false => takes.sockets(f.kind).contains(port),
        })
    };
    let known = assets::known(&doc.assets);
    let mut texts = node.inputs.iter().filter(|(p, _)| spec.takes_names(p));
    texts.any(|(_, input)| match input {
        Input::Const { value } => {
            let names = find_names(value.as_str().unwrap_or_default(), &known);
            let mut bound = names
                .iter()
                .filter_map(|n| assets::entry(&doc.assets, &n.name));
            bound.any(|(_, b)| fits(b))
        }
        _ => doc.assets.values().any(fits),
    })
}

fn check_required(
    out: &mut Out,
    doc: &GraphDoc,
    scope: &Scope,
    id: &NodeId,
    node: &Node,
    spec: &NodeSpec,
) {
    let filled = |name: &str| {
        node.inputs
            .iter()
            .filter(|(k, v)| {
                k.base() == name && !matches!(v, Input::Const { value } if value.is_null())
            })
            .count()
    };
    for p in &spec.inputs {
        if p.optional || p.default.is_some() {
            continue;
        }
        let (port, what) = match Parts::of(node, p) {
            Some(parts) => match parts.missing(&spec.title) {
                Some(missing) => missing,
                None => continue,
            },
            None if filled(p.name.as_str()) > 0 || names_bring(doc, node, spec, &p.name) => {
                continue;
            }
            None => (
                p.name.clone(),
                format!("{} needs a value or a link", p.name),
            ),
        };
        out.push(
            Severity::Error,
            "input.required",
            what,
            scope,
            Some(id),
            Some(&port),
        );
    }
    for group in spec.unmet_groups(|name| filled(name) > 0) {
        let names: Vec<&str> = group.iter().map(PortName::as_str).collect();
        out.push(
            Severity::Error,
            "input.required",
            format!("set at least one of {}", names.join(" or ")),
            scope,
            Some(id),
            group.first(),
        );
    }
}

/// Flow nodes name body subgraphs in their props; a `Retry` body's `accept` must not depend on a
/// side-effect node.
fn check_flow(
    out: &mut Out,
    typer: &Typer,
    scope: &Scope,
    id: &NodeId,
    node: &Node,
    spec: &NodeSpec,
) {
    let Some(PortsFrom::Subgraph { props }) = &spec.ports_from else {
        return;
    };
    let mut bodies = true;
    for prop in props {
        let sg = node.props.get(prop).and_then(Value::as_str);
        if !sg.is_some_and(|s| typer.doc.subgraphs.contains_key(&SubgraphId::new(s))) {
            bodies = false;
            out.push(
                Severity::Error,
                "flow.interface",
                format!("{} needs a subgraph in its `{prop}` prop", spec.title),
                scope,
                Some(id),
                None,
            );
        }
    }
    // The bodies exist: their interfaces must fit the flow node (as the compiler derives its ports).
    if bodies
        && let Some(base) = typer.spec(&node.ty)
        && let Err(why) = flow_ports(&base, &node.props, &typer.doc.subgraphs)
    {
        out.push(
            Severity::Error,
            "flow.interface",
            format!("{}: {why}", spec.title),
            scope,
            Some(id),
            None,
        );
    }
    if spec.id != "Retry" {
        return;
    }
    let Some(sg) = node
        .props
        .get("body")
        .and_then(Value::as_str)
        .and_then(|s| typer.doc.subgraphs.get(&SubgraphId::new(s)))
    else {
        return;
    };
    let Some(accept) = sg.outputs.iter().find(|o| o.name.as_str() == "accept") else {
        out.push(
            Severity::Error,
            "flow.interface",
            "the Retry body has no `accept` output".to_owned(),
            scope,
            Some(id),
            None,
        );
        return;
    };
    let Some(from) = &accept.from else {
        return;
    };
    let mut stack = vec![from.node.clone()];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(n) = stack.pop() {
        let Some(inner) = sg.nodes.get(&n) else {
            continue;
        };
        if !seen.insert(n.clone()) {
            continue;
        }
        if typer.spec(&inner.ty).is_some_and(|s| s.effect.is_some()) {
            out.push(
                Severity::Error,
                "effect.in_accept",
                format!("accept depends on the side-effect node {n}"),
                scope,
                Some(id),
                None,
            );
        }
        stack.extend(inner.inputs.values().filter_map(|i| {
            if let Input::Link { from } = i {
                Some(from.node.clone())
            } else {
                None
            }
        }));
    }
}

fn check_subgraph_outputs(out: &mut Out, typer: &Typer) {
    for (sg_id, sg) in &typer.doc.subgraphs {
        let scope = Scope::Subgraph(sg_id.clone());
        for o in &sg.outputs {
            let Some(from) = &o.from else {
                out.push(
                    Severity::Warning,
                    "interface.unconnected",
                    format!("output {} of {} is not connected", o.name, sg.title),
                    &scope,
                    None,
                    Some(&o.name),
                );
                continue;
            };
            let ok = if from.node.is_subgraph_inputs() {
                sg.inputs.iter().any(|p| p.name == from.port)
            } else {
                typer
                    .node_spec(&scope, &from.node)
                    .is_ok_and(|(_, s)| s.outputs.iter().any(|p| p.name == from.port))
            };
            if !ok && let Some(hidden) = typer.hidden_output(&scope, from) {
                let why = format!(
                    "output {} of {} comes from {} of {}, which is there only when {}",
                    o.name, sg.title, from.port, from.node, hidden.setting
                );
                out.hidden(why, hidden, &scope, None, &o.name);
            } else if !ok {
                out.push(
                    Severity::Error,
                    "interface.bind",
                    format!(
                        "output {} of {} comes from {from}, which does not exist",
                        o.name, sg.title
                    ),
                    &scope,
                    None,
                    Some(&o.name),
                );
            }
        }
    }
}

fn check_interface(out: &mut Out, typer: &Typer) {
    let root = Scope::Root;
    for input in &typer.doc.interface.inputs {
        let name = &input.port.name;
        if !input
            .port
            .ty
            .concrete()
            .is_some_and(Type::is_constant_capable)
        {
            out.push(
                Severity::Error,
                "interface.type",
                format!(
                    "interface input {name} has type {}, which has no constant form",
                    input.port.ty
                ),
                &root,
                None,
                Some(name),
            )
            .hint = Some("declare a File input and bind it to a loader's file port".to_owned());
        }
        if input.bind.is_empty() {
            out.push(
                Severity::Warning,
                "interface.bind",
                format!("interface input {name} is not bound to any node input"),
                &root,
                None,
                Some(name),
            );
        }
        for b in &input.bind {
            let ok = typer
                .node_spec(&root, &b.node)
                .map_or(true, |(_, s)| s.input_port(&b.port).is_some());
            if !ok || typer.doc.node(&root, &b.node).is_none() {
                out.push(
                    Severity::Error,
                    "interface.bind",
                    format!("interface input {name} binds {b}, which does not exist"),
                    &root,
                    Some(&b.node),
                    Some(&b.port),
                );
            }
        }
    }
    for o in &typer.doc.interface.outputs {
        let ok = typer
            .node_spec(&root, &o.from.node)
            .map_or(typer.doc.node(&root, &o.from.node).is_some(), |(_, s)| {
                s.outputs.iter().any(|p| p.name == o.from.port)
            });
        if !ok && let Some(hidden) = typer.hidden_output(&root, &o.from) {
            let why = format!(
                "interface output {} comes from {} of {}, which is there only when {}",
                o.name, o.from.port, o.from.node, hidden.setting
            );
            out.hidden(why, hidden, &root, Some(&o.from.node), &o.from.port);
        } else if !ok {
            out.push(
                Severity::Error,
                "interface.bind",
                format!(
                    "interface output {} comes from {}, which does not exist",
                    o.name, o.from
                ),
                &root,
                Some(&o.from.node),
                Some(&o.from.port),
            );
        }
    }
}
