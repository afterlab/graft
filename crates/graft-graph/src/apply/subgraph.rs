//! Subgraph ops: change a subgraph's interface, remove a subgraph.

use super::links::{replace_input, unlink};
use super::nodes::rename_inputs;
use super::*;
use crate::flow::map_over;
use crate::sockets::{SubgraphUser, subgraph_users};
use serde_json::json;

/// What became of the sockets on one side: each old name's new one, or nothing.
struct Moves {
    old: Vec<PortName>,
    new: Vec<PortName>,
    renamed: BTreeMap<PortName, PortName>,
}

impl Moves {
    fn had(&self, name: &PortName) -> bool {
        self.old.contains(name)
    }
    fn to(&self, name: &PortName) -> Option<PortName> {
        if let Some(n) = self.renamed.get(name) {
            return Some(n.clone());
        }
        let free = !self.renamed.values().any(|n| n == name);
        (free && self.new.contains(name)).then(|| name.clone())
    }
}

/// Names are valid, unique, and every rename leads from a socket there is to one that is listed.
fn moves(
    w: &Work,
    old: Vec<PortName>,
    new: Vec<PortName>,
    renamed: &BTreeMap<PortName, PortName>,
) -> Result<Moves, EditError> {
    for (i, name) in new.iter().enumerate() {
        if !PortName::is_valid(name.as_str()) || name.as_str().contains('.') {
            return Err(w.bad(format!("{name} is not a valid port name")));
        }
        if new[..i].contains(name) {
            return Err(EditError::DuplicateId {
                id: name.to_string(),
            });
        }
    }
    let mut seen = Vec::new();
    for (from, to) in renamed {
        if !old.contains(from) {
            return Err(w.bad(format!("there is no {from} to rename")));
        }
        if !new.contains(to) || seen.contains(&to) {
            return Err(w.bad(format!("{from} cannot be renamed to {to}")));
        }
        seen.push(to);
    }
    Ok(Moves {
        old,
        new,
        renamed: renamed.clone(),
    })
}

/// A flow node cannot run with the body as it would be: why, in one sentence.
fn check_flow(w: &Work, user: &SubgraphUser, ins: &Moves, outs: &Moves) -> Result<(), EditError> {
    let Some(kind) = user.flow else { return Ok(()) };
    let node = w.node(&user.scope, &user.node)?;
    let title = node.title.clone().unwrap_or_else(|| format!("{kind:?}"));
    for (moves, input) in [(ins, true), (outs, false)] {
        for name in &moves.old {
            if let Some(why) = kind.needs_socket(input, name.as_str())
                && moves.to(name).as_ref() != Some(name)
            {
                return Err(w.bad(format!("{name} has to stay: {why} ({title})")));
            }
        }
        for name in moves.new.iter().filter(|n| !moves.had(n)) {
            let own = if input {
                kind.own_inputs()
            } else {
                kind.own_outputs()
            };
            if own.contains(&name.as_str()) && kind.needs_socket(input, name.as_str()).is_none() {
                return Err(w.bad(format!("{title} has a {name} of its own; use another name")));
            }
        }
    }
    let state =
        |n: &PortName| n.as_str().starts_with("state_") || n.as_str().starts_with("collect_");
    if kind == FlowKind::Loop
        && outs.old.iter().all(state)
        && let Some(name) = outs.new.iter().find(|n| !state(n))
    {
        return Err(w.bad(format!(
            "{title} gives back outputs named state_… (the next round starts with them) or collect_… (gathered into a list); {name} is neither"
        )));
    }
    if kind == FlowKind::Map {
        let over = map_over(&node.props);
        if over.iter().any(|p| ins.had(p)) && !over.iter().any(|p| ins.to(p).is_some()) {
            return Err(w.bad(format!(
                "{} has to stay: {title} runs once for each of its items",
                over[0]
            )));
        }
    }
    Ok(())
}

/// Whether the other body of an If still has the socket: its ports are both bodies', so a wire stays
/// until both have let go of it.
fn other_body_has(
    w: &Work,
    user: &SubgraphUser,
    id: &SubgraphId,
    input: bool,
    name: &PortName,
) -> bool {
    if user.flow != Some(FlowKind::If) {
        return false;
    }
    let Some(node) = w.doc.node(&user.scope, &user.node) else {
        return false;
    };
    FlowKind::If
        .body_props()
        .iter()
        .filter_map(|p| node.props.get(*p)?.as_str())
        .filter(|other| *other != id.as_str())
        .filter_map(|other| w.doc.subgraphs.get(&SubgraphId::new(other)))
        .any(|sg| match input {
            true => sg.inputs.iter().any(|p| &p.name == name),
            false => sg.outputs.iter().any(|p| &p.name == name),
        })
}

pub(super) fn set_interface(
    w: &mut Work,
    id: &SubgraphId,
    inputs: &[InterfacePort],
    outputs: &[SubgraphOutput],
    renamed_inputs: &BTreeMap<PortName, PortName>,
    renamed_outputs: &BTreeMap<PortName, PortName>,
) -> Result<Inverse, EditError> {
    let scope = Scope::Subgraph(id.clone());
    w.scope_ok(&scope)?;
    let before = w.doc.subgraphs[id].clone();
    let ins = moves(
        w,
        before.inputs.iter().map(|p| p.name.clone()).collect(),
        inputs.iter().map(|p| p.name.clone()).collect(),
        renamed_inputs,
    )?;
    let outs = moves(
        w,
        before.outputs.iter().map(|p| p.name.clone()).collect(),
        outputs.iter().map(|p| p.name.clone()).collect(),
        renamed_outputs,
    )?;
    let users = subgraph_users(&w.doc, id);
    if !w.trusted {
        for user in &users {
            check_flow(w, user, &ins, &outs)?;
        }
    }
    let undo = w.snapshot(&w.doc.scopes().collect::<Vec<_>>(), true);

    // Inside: links from the inputs follow their names.
    let from_inputs = |from: &OutPortRef| from.node.is_subgraph_inputs();
    let mut outputs = outputs.to_vec();
    for o in &mut outputs {
        if let Some(from) = o
            .from
            .as_ref()
            .filter(|f| from_inputs(f) && !ins.new.contains(&f.port))
        {
            o.from = ins.to(&from.port).map(|port| OutPortRef {
                port,
                ..from.clone()
            });
        }
    }
    let read: Vec<(InPortRef, PortName)> = w
        .doc
        .consumers(&scope, &NodeId::new(NodeId::SUBGRAPH_INPUTS))
        .into_iter()
        .filter(|(to, _)| !to.node.is_subgraph_outputs())
        .collect();
    if let Some(sg) = w.doc.subgraphs.get_mut(id) {
        sg.inputs = inputs.to_vec();
        sg.outputs = outputs.clone();
    }
    for (to, port) in read {
        follow(
            w,
            &scope,
            &to,
            &NodeId::new(NodeId::SUBGRAPH_INPUTS),
            &port,
            ins.to(&port),
        )?;
    }
    let out_node = NodeId::new(NodeId::SUBGRAPH_OUTPUTS);
    rename_routes(w, &scope, &out_node, &|p| outs.to(p));
    if !w.trusted {
        check_sources(w, &scope, &before, &outputs)?;
    }

    // Outside: every node that runs the subgraph.
    for user in users {
        let call = user.flow.is_none();
        let keep = |input: bool, name: &PortName, moves: &Moves| {
            let mine = moves.had(name) && user.shows(input, name.as_str());
            if !mine {
                // A call has no inputs but the subgraph's.
                return (!call || !input || moves.new.contains(name)).then(|| name.clone());
            }
            moves
                .to(name)
                .or_else(|| other_body_has(w, &user, id, input, name).then(|| name.clone()))
        };
        let node = w.node(&user.scope, &user.node)?;
        let in_map: BTreeMap<PortName, Option<PortName>> = node
            .inputs
            .keys()
            .cloned()
            .chain(ins.old.iter().cloned())
            .map(|p| (p.clone(), keep(true, &p, &ins)))
            .collect();
        let read: Vec<(InPortRef, PortName, Option<PortName>)> = w
            .doc
            .consumers(&user.scope, &user.node)
            .into_iter()
            .map(|(to, port)| {
                let now = keep(false, &port, &outs);
                (to, port, now)
            })
            .collect();
        let moved = |p: &PortName| in_map.get(p).cloned().unwrap_or_else(|| Some(p.clone()));
        rename_inputs(w, &user.scope, &user.node, &moved)?;
        for (to, port, now) in read {
            follow(w, &user.scope, &to, &user.node, &port, now)?;
        }
        if user.scope.is_root() {
            let face = &mut w.doc.interface;
            for i in &mut face.inputs {
                i.bind.retain_mut(|b| {
                    if b.node != user.node {
                        return true;
                    }
                    let now = moved(&b.port);
                    if let Some(p) = &now {
                        b.port = p.clone();
                    }
                    now.is_some()
                });
            }
            face.outputs.retain_mut(|o| {
                if o.from.node != user.node || !outs.had(&o.from.port) {
                    return true;
                }
                let now = outs.to(&o.from.port);
                if let Some(p) = &now {
                    o.from.port = p.clone();
                }
                now.is_some()
            });
        }
        if user.flow == Some(FlowKind::Map) {
            let node = w.node_mut(&user.scope, &user.node)?;
            let over = map_over(&node.props);
            if over.iter().any(|p| ins.had(p)) {
                let over: Vec<PortName> = over
                    .iter()
                    .filter_map(|p| {
                        if ins.had(p) {
                            ins.to(p)
                        } else {
                            Some(p.clone())
                        }
                    })
                    .collect();
                node.props.insert("over".to_owned(), json!(over));
            }
        }
    }
    Ok(vec![undo])
}

/// The link `node:port` → `to` now reads `node:now`, or ends.
fn follow(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
    node: &NodeId,
    port: &PortName,
    now: Option<PortName>,
) -> Result<(), EditError> {
    match now {
        Some(now) if now == *port => {}
        Some(port) => {
            let from = OutPortRef {
                node: node.clone(),
                port,
            };
            replace_input(w, scope, to, Some(Input::Link { from }))?;
        }
        None => {
            unlink(w, scope, to)?;
        }
    }
    Ok(())
}

fn rename_routes(
    w: &mut Work,
    scope: &Scope,
    node: &NodeId,
    moved: &dyn Fn(&PortName) -> Option<PortName>,
) {
    let Some(layout) = w.doc.layout.0.get_mut(&scope.layout_key()) else {
        return;
    };
    layout.routes = std::mem::take(&mut layout.routes)
        .into_iter()
        .filter_map(|(key, via)| match key.parse::<InPortRef>() {
            Ok(to) if to.node == *node => {
                let port = moved(&to.port)?;
                Some((InPortRef { port, ..to }.to_string(), via))
            }
            _ => Some((key, via)),
        })
        .collect();
}

/// What newly feeds an output exists and fits its type.
fn check_sources(
    w: &Work,
    scope: &Scope,
    before: &Subgraph,
    outputs: &[SubgraphOutput],
) -> Result<(), EditError> {
    for o in outputs {
        let Some(from) = &o.from else { continue };
        if before
            .outputs
            .iter()
            .any(|b| b.from.as_ref() == Some(from) && b.ty == o.ty)
        {
            continue;
        }
        let to = InPortRef {
            node: NodeId::new(NodeId::SUBGRAPH_OUTPUTS),
            port: o.name.clone(),
        };
        super::links::check_link(w, scope, from, &to)?;
    }
    Ok(())
}

pub(super) fn remove(w: &mut Work, id: &SubgraphId) -> Result<Inverse, EditError> {
    let scope = Scope::Subgraph(id.clone());
    w.scope_ok(&scope)?;
    if let Some(u) = subgraph_users(&w.doc, id).first() {
        let (n, s) = (&u.node, &u.scope);
        return Err(w.bad(match u.flow {
            None => format!(
                "subgraph {id} is still called by {n} in {s}; expand or remove the call first"
            ),
            Some(kind) => format!(
                "subgraph {id} is the body of {n} ({kind:?}) in {s}; give it another body first"
            ),
        }));
    }
    let undo = w.snapshot(std::slice::from_ref(&scope), false);
    w.doc.subgraphs.remove(id);
    w.doc.layout.0.remove(&scope.layout_key());
    Ok(vec![undo])
}
