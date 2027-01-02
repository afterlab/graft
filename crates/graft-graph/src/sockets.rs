//! The sockets of a subgraph: who uses them, what a new one takes over from the port it is made for, and
//! the ports a call of the subgraph has.

use crate::typer::Typer;
use crate::{
    EditOp, Extra, FlowKind, GraphDoc, Input, InterfacePort, Parts, Scope, Session, Subgraph,
    SubgraphOutput,
    flow::{out_port, port},
    flow_ports,
};
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A node that runs a subgraph: a call of it, or a flow node that has it as a body.
#[derive(Clone, Debug, PartialEq)]
pub struct SubgraphUser {
    pub scope: Scope,
    pub node: NodeId,
    /// `None` for a call node.
    pub flow: Option<FlowKind>,
}

impl SubgraphUser {
    /// Whether the subgraph's input (or output) `name` is a port of the node: a flow node keeps some
    /// body sockets to itself.
    pub fn shows(&self, input: bool, name: &str) -> bool {
        !self.flow.is_some_and(|k| {
            let own = if input {
                k.own_inputs()
            } else {
                k.own_outputs()
            };
            own.contains(&name)
        })
    }
}

/// Every node that runs subgraph `id`, in every scope.
pub fn subgraph_users(doc: &GraphDoc, id: &SubgraphId) -> Vec<SubgraphUser> {
    let mut out = Vec::new();
    for scope in doc.scopes() {
        for (node, n) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            let flow = FlowKind::of_type(&n.ty);
            let uses = match (&n.ty, flow) {
                (NodeTypeRef::Subgraph(s), _) => s == id,
                (_, Some(kind)) => kind
                    .body_props()
                    .iter()
                    .any(|p| n.props.get(*p).and_then(Value::as_str) == Some(id.as_str())),
                _ => false,
            };
            if uses {
                out.push(SubgraphUser {
                    scope: scope.clone(),
                    node: node.clone(),
                    flow,
                });
            }
        }
    }
    out
}

/// The wires and typed values that go with a socket.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SocketLoss {
    /// Wires inside the subgraph.
    pub inside: usize,
    /// Per node that runs the subgraph, the wires on that socket (a node without any is left out).
    pub outside: Vec<(Scope, NodeId, usize)>,
    /// The nodes that run the subgraph and hold a value of their own for the socket.
    pub values: Vec<(Scope, NodeId)>,
}

/// What removing the input (or output) `name` of subgraph `id` disconnects.
pub fn socket_loss(doc: &GraphDoc, id: &SubgraphId, input: bool, name: &PortName) -> SocketLoss {
    let mut loss = SocketLoss::default();
    let within = Scope::Subgraph(id.clone());
    loss.inside = if input {
        doc.consumers(&within, &NodeId::new(NodeId::SUBGRAPH_INPUTS))
            .iter()
            .filter(|(_, p)| p == name)
            .count()
    } else {
        let to = InPortRef {
            node: NodeId::new(NodeId::SUBGRAPH_OUTPUTS),
            port: name.clone(),
        };
        usize::from(doc.link_source(&within, &to).is_some())
    };
    for user in subgraph_users(doc, id) {
        if !user.shows(input, name.as_str()) {
            continue;
        }
        let wires = if input {
            let to = InPortRef {
                node: user.node.clone(),
                port: name.clone(),
            };
            usize::from(doc.link_source(&user.scope, &to).is_some())
        } else {
            doc.consumers(&user.scope, &user.node)
                .iter()
                .filter(|(_, p)| p == name)
                .count()
        };
        let held = doc
            .node(&user.scope, &user.node)
            .and_then(|n| n.inputs.get(name));
        if input && matches!(held, Some(Input::Const { value }) if !value.is_null()) {
            loss.values.push((user.scope.clone(), user.node.clone()));
        }
        if wires > 0 {
            loss.outside.push((user.scope, user.node, wires));
        }
    }
    loss
}

/// A port name from any text: "HD image" is `hd_image`.
pub fn port_ident(s: &str) -> String {
    let t: String = s
        .trim()
        .trim_start_matches('$')
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if t.starts_with(|c: char| c.is_ascii_lowercase()) {
        t
    } else {
        format!("p_{t}")
    }
}

/// `base`, or `base_2`, `base_3`, … when it is taken.
pub fn unique_port(taken: impl Fn(&str) -> bool, base: &str) -> PortName {
    if !taken(base) {
        return PortName::new(base);
    }
    let mut n = 2;
    loop {
        let name = format!("{base}_{n}");
        if !taken(&name) {
            return PortName::new(name);
        }
        n += 1;
    }
}

/// A call may leave the input `name` unset: nothing inside reads it, or every port that does is optional.
fn may_stay_unset(
    doc: &GraphDoc,
    sg: &Subgraph,
    name: &PortName,
    spec_of: &dyn Fn(&NodeTypeRef) -> Option<Arc<NodeSpec>>,
    within: &mut Vec<SubgraphId>,
) -> bool {
    let is_it = |from: &OutPortRef| from.node.is_subgraph_inputs() && &from.port == name;
    if sg
        .outputs
        .iter()
        .any(|o| o.from.as_ref().is_some_and(is_it))
    {
        return false;
    }
    sg.nodes.values().all(|n| {
        n.inputs.iter().all(|(port, input)| {
            if !matches!(input, Input::Link { from } if is_it(from)) {
                return true;
            }
            match &n.ty {
                NodeTypeRef::Subgraph(id) => {
                    let Some(inner) = doc.subgraphs.get(id).filter(|_| !within.contains(id)) else {
                        return false;
                    };
                    let declared = inner.inputs.iter().find(|p| &p.name == port);
                    within.push(id.clone());
                    let unset = declared.is_some_and(|p| {
                        p.default.is_some() || may_stay_unset(doc, inner, port, spec_of, within)
                    });
                    within.pop();
                    unset
                }
                NodeTypeRef::Plugin { .. } => spec_of(&n.ty)
                    .map(|s| match s.ports_from {
                        Some(_) => flow_ports(&s, &n.props, &doc.subgraphs).map_or(s, Arc::new),
                        None => s,
                    })
                    .and_then(|s| {
                        s.input_port(port)
                            .map(|p| p.optional || p.default.is_some())
                    })
                    .unwrap_or(false),
            }
        })
    })
}

/// The spec of a local subgraph call: its interface becomes ordinary typed ports. An input without a
/// default is optional while nothing inside needs it. `spec_of` finds the spec of a plugin node type.
pub fn call_spec(
    doc: &GraphDoc,
    id: &SubgraphId,
    sg: &Subgraph,
    spec_of: &dyn Fn(&NodeTypeRef) -> Option<Arc<NodeSpec>>,
) -> NodeSpec {
    let inputs: Vec<PortSpec> = sg
        .inputs
        .iter()
        .map(|i| {
            let mut p = port(i, i.ty.clone());
            p.optional = i.default.is_some()
                || may_stay_unset(doc, sg, &i.name, spec_of, &mut vec![id.clone()]);
            p
        })
        .collect();
    let outputs: Vec<OutPortSpec> = sg
        .outputs
        .iter()
        .map(|o| out_port(o, o.ty.clone()))
        .collect();
    serde_json::from_value(
        json!({"id": id, "version": "1.0", "title": sg.title, "category": "subgraph",
               "inputs": inputs, "outputs": outputs, "implementations": []}),
    )
    .expect("a subgraph interface is always a valid node spec")
}

/// A widget that stands on its own: one that edits or reads sibling inputs means nothing on a socket.
fn own_widget(hint: &WidgetHint) -> Option<WidgetHint> {
    match hint {
        WidgetHint::RepeatRows { .. } | WidgetHint::Crop { .. } => None,
        WidgetHint::MaskPainter { .. } => Some(WidgetHint::MaskPainter { image_port: None }),
        WidgetHint::Pose { .. } => Some(WidgetHint::Pose { image_port: None }),
        WidgetHint::Bbox { single, .. } => Some(WidgetHint::Bbox {
            image_port: None,
            single: *single,
        }),
        WidgetHint::Points { .. } => Some(WidgetHint::Points { image_port: None }),
        other => Some(other.clone()),
    }
}

/// A change of one socket of a subgraph, as the app offers it.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum SocketEdit {
    /// A new last input; `feeds` is the inner port it is wired to.
    AddInput {
        port: InterfacePort,
        feeds: Option<InPortRef>,
    },
    /// A new last output.
    AddOutput(SubgraphOutput),
    Remove {
        input: bool,
        name: PortName,
    },
    /// Gives the socket the label `to` and the name that follows from it.
    Rename {
        input: bool,
        name: PortName,
        to: String,
    },
    /// Moves the socket up (negative) or down its list.
    Move {
        input: bool,
        name: PortName,
        by: i32,
    },
}

/// The ops of a [`SocketEdit`], and what the socket is called after them.
#[derive(Clone, Debug)]
pub struct SocketPlan {
    pub ops: Vec<EditOp>,
    pub name: PortName,
}

const LOOP_OUTPUTS: [&str; 2] = ["state_", "collect_"];

/// The subgraphs whose sockets change together with those of `id`: the two bodies of an If have the
/// same ones.
pub(crate) fn twins(doc: &GraphDoc, id: &SubgraphId) -> Vec<SubgraphId> {
    let mut out = vec![id.clone()];
    let mut next = 0;
    while let Some(sg) = out.get(next).cloned() {
        next += 1;
        for user in subgraph_users(doc, &sg) {
            let Some(kind) = user.flow.filter(|k| *k == FlowKind::If) else {
                continue;
            };
            let Some(node) = doc.node(&user.scope, &user.node) else {
                continue;
            };
            for prop in kind.body_props() {
                let body = node.props.get(*prop).and_then(Value::as_str);
                let body = body.map(SubgraphId::new).filter(|b| !out.contains(b));
                out.extend(body.filter(|b| doc.subgraphs.contains_key(b)));
            }
        }
    }
    out
}

/// `label` with the number the name got when the plain one was taken, if another socket reads the same.
fn numbered(
    label: Option<String>,
    base: &str,
    name: &PortName,
    others: &[String],
) -> Option<String> {
    let label = label?;
    match name
        .as_str()
        .strip_prefix(base)
        .and_then(|r| r.strip_prefix('_'))
    {
        Some(n) if others.contains(&label.to_lowercase()) => Some(format!("{label} {n}")),
        _ => Some(label),
    }
}

/// What the sockets on one side read, in lower case, but for `but`.
fn labels(sg: &Subgraph, input: bool, but: Option<&PortName>) -> Vec<String> {
    let read = |name: &PortName, label: &Option<String>| {
        label
            .clone()
            .unwrap_or_else(|| name.as_str().replace('_', " "))
            .to_lowercase()
    };
    match input {
        true => sg
            .inputs
            .iter()
            .filter(|p| Some(&p.name) != but)
            .map(|p| read(&p.name, &p.label))
            .collect(),
        false => sg
            .outputs
            .iter()
            .filter(|p| Some(&p.name) != but)
            .map(|p| read(&p.name, &p.label))
            .collect(),
    }
}

/// The edit ops that change one socket of subgraph `id` and keep everything that runs the subgraph
/// working: names stay unique, the outputs of a Loop body keep the prefix that says what becomes of them,
/// and both bodies of an If change alike. `Err` is one sentence for the user.
pub fn socket_edit(
    doc: &GraphDoc,
    id: &SubgraphId,
    edit: SocketEdit,
) -> Result<SocketPlan, String> {
    let all = twins(doc, id);
    let users: Vec<SubgraphUser> = all.iter().flat_map(|s| subgraph_users(doc, s)).collect();
    let in_loop = users.iter().any(|u| u.flow == Some(FlowKind::Loop));
    let title = |u: &SubgraphUser| {
        let node = doc.node(&u.scope, &u.node);
        let own = node.and_then(|n| n.title.clone());
        own.unwrap_or_else(|| u.flow.map_or_else(String::new, |k| format!("{k:?}")))
    };
    let stays = |input: bool, name: &PortName| {
        let found = users.iter().find_map(|u| {
            let why = u.flow?.needs_socket(input, name.as_str())?;
            Some(format!("{name} has to stay as it is: {why} ({})", title(u)))
        });
        found.map_or(Ok(()), Err)
    };
    let taken = |input: bool, name: &str, but: Option<&PortName>| {
        let has = |sg: &Subgraph| match input {
            true => sg.inputs.iter().any(|p| p.name.as_str() == name),
            false => sg.outputs.iter().any(|p| p.name.as_str() == name),
        };
        but.is_none_or(|b| b.as_str() != name)
            && (all.iter().filter_map(|s| doc.subgraphs.get(s)).any(has)
                || users.iter().any(|u| !u.shows(input, name)))
    };
    let mut sgs: Vec<(SubgraphId, Subgraph)> = all
        .iter()
        .filter_map(|s| Some((s.clone(), doc.subgraphs.get(s)?.clone())))
        .collect();
    if sgs.is_empty() {
        return Err("that subgraph no longer exists".to_owned());
    }
    let mut renamed = [BTreeMap::new(), BTreeMap::new()];
    let mut wire = None;
    let name = match edit {
        SocketEdit::AddInput { mut port, feeds } => {
            let base = port.name.to_string();
            port.name = unique_port(|n| taken(true, n, None), &base);
            port.label = numbered(
                port.label,
                &base,
                &port.name,
                &labels(&sgs[0].1, true, None),
            );
            for (_, sg) in &mut sgs {
                sg.inputs.push(port.clone());
            }
            wire = feeds.map(|to| EditOp::Connect {
                scope: Scope::Subgraph(id.clone()),
                from: OutPortRef {
                    node: NodeId::new(NodeId::SUBGRAPH_INPUTS),
                    port: port.name.clone(),
                },
                to,
            });
            port.name
        }
        SocketEdit::AddOutput(mut output) => {
            let mut base = output.name.to_string();
            if in_loop && !LOOP_OUTPUTS.iter().any(|p| base.starts_with(p)) {
                base = format!("collect_{base}");
                output.label = None;
            }
            output.name = unique_port(|n| taken(false, n, None), &base);
            output.label = numbered(
                output.label,
                &base,
                &output.name,
                &labels(&sgs[0].1, false, None),
            );
            for (sg_id, sg) in &mut sgs {
                let from = output.from.clone().filter(|_| sg_id == id);
                sg.outputs.push(SubgraphOutput {
                    from,
                    ..output.clone()
                });
            }
            output.name
        }
        SocketEdit::Remove { input, name } => {
            stays(input, &name)?;
            for (_, sg) in &mut sgs {
                match input {
                    true => sg.inputs.retain(|p| p.name != name),
                    false => sg.outputs.retain(|p| p.name != name),
                }
            }
            name
        }
        SocketEdit::Rename { input, name, to } => {
            let label = to.split_whitespace().collect::<Vec<_>>().join(" ");
            if label.is_empty() {
                return Err("a socket needs a name".to_owned());
            }
            stays(input, &name)?;
            let kept = LOOP_OUTPUTS
                .iter()
                .find(|p| in_loop && name.as_str().starts_with(**p))
                .copied()
                .unwrap_or_default();
            let mut ident = text_ident(&label);
            if !kept.is_empty() {
                ident = format!("{kept}{}", ident.strip_prefix(kept).unwrap_or(&ident));
            }
            // A Loop's `state_x` output feeds its `state_x` input, so the two keep one name.
            let pair = kept == "state_";
            let clash =
                |n: &str| taken(input, n, Some(&name)) || (pair && taken(!input, n, Some(&name)));
            let new = unique_port(clash, &ident);
            let label = numbered(
                Some(label),
                &ident,
                &new,
                &labels(&sgs[0].1, input, Some(&name)),
            );
            for (_, sg) in &mut sgs {
                if input || pair {
                    for p in sg.inputs.iter_mut().filter(|p| p.name == name) {
                        (p.name, p.label) = (new.clone(), label.clone());
                    }
                }
                if !input || pair {
                    for p in sg.outputs.iter_mut().filter(|p| p.name == name) {
                        (p.name, p.label) = (new.clone(), label.clone());
                    }
                }
            }
            if new != name {
                renamed = [input || pair, !input || pair].map(|on| {
                    on.then(|| (name.clone(), new.clone()))
                        .into_iter()
                        .collect()
                });
            }
            new
        }
        SocketEdit::Move { input, name, by } => {
            for (_, sg) in &mut sgs {
                match input {
                    true => shift(&mut sg.inputs, |p| p.name == name, by),
                    false => shift(&mut sg.outputs, |p| p.name == name, by),
                }
            }
            name
        }
    };
    let ops = sgs
        .into_iter()
        .map(|(sg_id, sg)| {
            let before = &doc.subgraphs[&sg_id];
            let only = |names: &BTreeMap<PortName, PortName>, has: &dyn Fn(&PortName) -> bool| {
                let kept = names.iter().filter(|(old, _)| has(old));
                kept.map(|(a, b)| (a.clone(), b.clone())).collect()
            };
            EditOp::SetSubgraphInterface {
                renamed_inputs: only(&renamed[0], &|n| before.inputs.iter().any(|p| &p.name == n)),
                renamed_outputs: only(&renamed[1], &|n| {
                    before.outputs.iter().any(|p| &p.name == n)
                }),
                id: sg_id,
                inputs: sg.inputs,
                outputs: sg.outputs,
            }
        })
        .chain(wire)
        .collect();
    Ok(SocketPlan { ops, name })
}

fn shift<T>(list: &mut Vec<T>, is_it: impl Fn(&T) -> bool, by: i32) {
    if let Some(at) = list.iter().position(is_it) {
        let to = (at as i64 + i64::from(by)).clamp(0, list.len() as i64 - 1) as usize;
        let item = list.remove(at);
        list.insert(to, item);
    }
}

/// The name a typed label gives: runs of anything but letters and digits become one underscore.
fn text_ident(label: &str) -> String {
    let words: Vec<String> = label
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    match words.is_empty() {
        true => "socket".to_owned(),
        false => port_ident(&words.join("_")),
    }
}

/// [`Session::socket_for_input`] of a document that is being edited.
pub(crate) fn for_input(typer: &Typer, scope: &Scope, to: &InPortRef) -> Option<InterfacePort> {
    let (node, spec) = typer.node_spec(scope, &to.node).ok()?;
    let p = spec.input_port(&to.port).filter(|p| !p.const_only)?;
    let bound = typer.typing(scope, &to.node).and_then(|t| {
        let found = t.inputs.iter().find(|(n, _)| n == &p.name)?;
        found.1.clone()
    });
    let typed = match node.inputs.get(&to.port) {
        Some(Input::Const { value }) if !value.is_null() => Some(value.clone()),
        _ => None,
    };
    let parts = Parts::of(node, p);
    let (name, label) = match (&parts, to.port.variadic_index()) {
        (Some(parts), Some(i)) => {
            let name = parts.given_name(i).unwrap_or(parts.noun());
            (port_ident(name), None)
        }
        _ => (port_ident(p.name.as_str()), p.label.clone()),
    };
    Some(InterfacePort {
        name: PortName::new(name),
        ty: bound.map_or_else(|| p.ty.clone(), TypeExpr::Concrete),
        default: typed.or_else(|| p.default.clone()),
        label,
        widget: p.widget.as_ref().and_then(own_widget),
        constraints: p.constraints.clone(),
        group: None,
        aliases: Vec::new(),
        extra: Extra::new(),
    })
}

/// [`Session::socket_for_output`] of a document that is being edited.
pub(crate) fn for_output(
    typer: &Typer,
    scope: &Scope,
    from: &OutPortRef,
) -> Option<SubgraphOutput> {
    let bound = typer.output_type(scope, from).map(TypeExpr::Concrete);
    let (declared, label) = if from.node.is_subgraph_inputs() {
        let Scope::Subgraph(id) = scope else {
            return None;
        };
        let sg = typer.doc.subgraphs.get(id)?;
        let i = sg.inputs.iter().find(|i| i.name == from.port)?;
        (i.ty.clone(), i.label.clone())
    } else {
        let (_, spec) = typer.node_spec(scope, &from.node).ok()?;
        let o = spec.outputs.iter().find(|o| o.name == from.port)?;
        (o.ty.clone(), o.label.clone())
    };
    Some(SubgraphOutput {
        name: PortName::new(port_ident(from.port.as_str())),
        ty: bound.unwrap_or(declared),
        label,
        from: Some(from.clone()),
        extra: Extra::new(),
    })
}

impl Session {
    /// A new subgraph input made for the node input `to`: its type, and the label, widget, limits and
    /// value that input has now, so every call shows the same control and gives the same result.
    /// `None` for a port that takes no link or does not exist. The name is not checked for clashes.
    pub fn socket_for_input(&self, scope: &Scope, to: &InPortRef) -> Option<InterfacePort> {
        let doc = self.snapshot();
        let (specs, models) = self.sources();
        for_input(&Typer::new(&doc, specs, models), scope, to)
    }

    /// A new subgraph output fed by the node output `from`, typed and labelled as it is.
    pub fn socket_for_output(&self, scope: &Scope, from: &OutPortRef) -> Option<SubgraphOutput> {
        let doc = self.snapshot();
        let (specs, models) = self.sources();
        for_output(&Typer::new(&doc, specs, models), scope, from)
    }
}
