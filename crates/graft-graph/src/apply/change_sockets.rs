//! `change_sockets`: adds, renames, removes and orders single sockets of a subgraph. Every step is a
//! [`set_interface`](super::subgraph::set_interface), so wires and values follow as they do there, and the two bodies of an
//! If, which have the same sockets, change alike.

use super::subgraph::set_interface;
use super::*;
use crate::sockets::{subgraph_users, twins};
use crate::typer::Typer;

/// What one `change_sockets` asks for.
pub(super) struct Asked<'a> {
    pub add_inputs: &'a [NewInput],
    pub add_outputs: &'a [NewOutput],
    pub rename_inputs: &'a BTreeMap<PortName, PortName>,
    pub rename_outputs: &'a BTreeMap<PortName, PortName>,
    pub remove_inputs: &'a [PortName],
    pub remove_outputs: &'a [PortName],
    pub order_inputs: &'a [PortName],
    pub order_outputs: &'a [PortName],
}

type Names = BTreeMap<PortName, PortName>;
type Sockets = (Vec<InterfacePort>, Vec<SubgraphOutput>);

const STATE: &str = "state_";

pub(super) fn change_sockets(
    w: &mut Work,
    id: &SubgraphId,
    asked: Asked,
) -> Result<Inverse, EditError> {
    let scope = Scope::Subgraph(id.clone());
    w.scope_ok(&scope)?;
    let counts = [
        asked.add_inputs.len(),
        asked.add_outputs.len(),
        asked.rename_inputs.len(),
        asked.rename_outputs.len(),
        asked.remove_inputs.len(),
        asked.remove_outputs.len(),
        asked.order_inputs.len(),
        asked.order_outputs.len(),
    ];
    if counts.iter().all(|n| *n == 0) {
        return Err(w.bad("change_sockets says nothing to change"));
    }
    let undo = w.snapshot(&w.doc.scopes().collect::<Vec<_>>(), true);
    let all = twins(&w.doc, id);

    let sockets = w.doc.subgraphs[id].clone();
    let inputs: Vec<PortName> = sockets.inputs.iter().map(|p| p.name.clone()).collect();
    let outputs: Vec<PortName> = sockets.outputs.iter().map(|p| p.name.clone()).collect();
    known(
        w,
        "input",
        &inputs,
        asked.rename_inputs,
        asked.remove_inputs,
    )?;
    known(
        w,
        "output",
        &outputs,
        asked.rename_outputs,
        asked.remove_outputs,
    )?;
    let (rename_inputs, rename_outputs) = loop_names(w, &all, &asked, &inputs, &outputs)?;

    // What goes and what is called otherwise, before anything new takes a name.
    let gone = !asked.remove_inputs.is_empty() || !asked.remove_outputs.is_empty();
    if gone || !rename_inputs.is_empty() || !rename_outputs.is_empty() {
        for sg in &all {
            let here = w.doc.subgraphs[sg].clone();
            let (ins, outs) = (only(&rename_inputs, &here.inputs, |p| &p.name), {
                only(&rename_outputs, &here.outputs, |p| &p.name)
            });
            let now = (
                renamed(here.inputs, asked.remove_inputs, &ins, |p| {
                    (&mut p.name, &mut p.label)
                }),
                renamed(here.outputs, asked.remove_outputs, &outs, |p| {
                    (&mut p.name, &mut p.label)
                }),
            );
            put(w, sg, now, &ins, &outs)?;
        }
    }
    add_inputs(w, id, &all, asked.add_inputs)?;
    let sources = asked.add_outputs.iter().map(|o| {
        // An input inside is named as it was before the op.
        let mut from = o.from.clone();
        if from.node.is_subgraph_inputs()
            && let Some(now) = rename_inputs.get(&from.port)
        {
            from.port = now.clone();
        }
        (&o.name, from)
    });
    let sources: Vec<(&PortName, OutPortRef)> = sources.collect();
    let mut new = Vec::new();
    for (name, from) in sources {
        new.push(new_output(w, &scope, name, from)?);
    }
    if !new.is_empty() || !asked.order_inputs.is_empty() || !asked.order_outputs.is_empty() {
        for sg in &all {
            let here = w.doc.subgraphs[sg].clone();
            let (mut inputs, mut outputs) = (here.inputs, here.outputs);
            for o in &new {
                // The other body of an If gets the socket too; what feeds it there is not known.
                match sg == id {
                    true => outputs.push(o.clone()),
                    false if outputs.iter().any(|had| had.name == o.name) => {}
                    false => outputs.push(SubgraphOutput {
                        from: None,
                        ..o.clone()
                    }),
                }
            }
            first(w, &mut inputs, asked.order_inputs, |p| &p.name)?;
            first(w, &mut outputs, asked.order_outputs, |p| &p.name)?;
            put(w, sg, (inputs, outputs), &Names::new(), &Names::new())?;
        }
    }
    Ok(vec![undo])
}

fn put(
    w: &mut Work,
    id: &SubgraphId,
    (inputs, outputs): Sockets,
    renamed_inputs: &Names,
    renamed_outputs: &Names,
) -> Result<(), EditError> {
    set_interface(w, id, &inputs, &outputs, renamed_inputs, renamed_outputs).map(drop)
}

/// Every socket that is renamed or removed is there, and only one of both happens to it.
fn known(
    w: &Work,
    side: &str,
    had: &[PortName],
    rename: &Names,
    remove: &[PortName],
) -> Result<(), EditError> {
    for name in rename.keys().chain(remove) {
        if !had.contains(name) {
            let names: Vec<&str> = had.iter().map(PortName::as_str).collect();
            return Err(w.bad(match names.is_empty() {
                true => format!("there is no {side} {name}: the subgraph has no {side}s"),
                false => format!(
                    "there is no {side} {name}: the {side}s are {}",
                    names.join(", ")
                ),
            }));
        }
    }
    match remove.iter().find(|n| rename.contains_key(*n)) {
        Some(name) => Err(w.bad(format!("{side} {name} is both renamed and removed"))),
        None => Ok(()),
    }
}

/// The renames as they have to be in the body of a Loop: what a name begins with says what becomes of an output, and a
/// `state_x` output feeds the `state_x` input of the next round, so both keep one name.
fn loop_names(
    w: &Work,
    all: &[SubgraphId],
    asked: &Asked,
    inputs: &[PortName],
    outputs: &[PortName],
) -> Result<(Names, Names), EditError> {
    let (mut ins, mut outs) = (asked.rename_inputs.clone(), asked.rename_outputs.clone());
    let users = all.iter().flat_map(|sg| subgraph_users(&w.doc, sg));
    if !users.into_iter().any(|u| u.flow == Some(FlowKind::Loop)) {
        return Ok((ins, outs));
    }
    for (from, to) in &outs {
        let kept = [STATE, "collect_"]
            .into_iter()
            .find(|p| from.as_str().starts_with(p));
        if let Some(kept) = kept.filter(|p| !to.as_str().starts_with(p)) {
            return Err(w.bad(format!(
                "{from} cannot be renamed to {to}: a Loop runs this subgraph, and the name has to begin with {kept}"
            )));
        }
    }
    let state = |names: &Names| -> Names {
        let of = names.iter().filter(|(n, _)| n.as_str().starts_with(STATE));
        of.map(|(a, b)| (a.clone(), b.clone())).collect()
    };
    let (of_ins, of_outs) = (state(&ins), state(&outs));
    for (mine, had, removed, theirs) in [
        (&mut ins, inputs, asked.remove_inputs, of_outs),
        (&mut outs, outputs, asked.remove_outputs, of_ins),
    ] {
        for (from, to) in theirs {
            if had.contains(&from) && !removed.contains(&from) {
                mine.entry(from).or_insert(to);
            }
        }
    }
    Ok((ins, outs))
}

/// The renames of sockets that this subgraph has.
fn only<T>(names: &Names, had: &[T], name: impl Fn(&T) -> &PortName) -> Names {
    let here = names
        .iter()
        .filter(|(n, _)| had.iter().any(|p| name(p) == *n));
    here.map(|(a, b)| (a.clone(), b.clone())).collect()
}

/// The list without what goes, with the new names. A label says the old name, so it goes with it.
fn renamed<T>(
    mut all: Vec<T>,
    remove: &[PortName],
    names: &Names,
    parts: impl Fn(&mut T) -> (&mut PortName, &mut Option<String>),
) -> Vec<T> {
    all.retain_mut(|p| !remove.contains(parts(p).0));
    for p in &mut all {
        let (name, label) = parts(p);
        if let Some(new) = names.get(name).filter(|new| *new != name) {
            *name = new.clone();
            *label = None;
        }
    }
    all
}

/// The sockets named in `order` first, the others after them as they are.
fn first<T>(
    w: &Work,
    all: &mut [T],
    order: &[PortName],
    name: impl Fn(&T) -> &PortName,
) -> Result<(), EditError> {
    for (i, n) in order.iter().enumerate() {
        if order[..i].contains(n) {
            return Err(w.bad(format!("{n} is named twice in the order")));
        }
        if !all.iter().any(|p| name(p) == n) {
            return Err(w.bad(format!("there is no {n} to put in order")));
        }
    }
    all.sort_by_key(|p| {
        let at = order.iter().position(|n| n == name(p));
        at.unwrap_or(order.len())
    });
    Ok(())
}

fn add_inputs(
    w: &mut Work,
    id: &SubgraphId,
    all: &[SubgraphId],
    new: &[NewInput],
) -> Result<(), EditError> {
    let scope = Scope::Subgraph(id.clone());
    for (i, NewInput { name, to }) in new.iter().enumerate() {
        if new[..i].iter().any(|had| had.to == *to) {
            return Err(w.bad(format!("two new inputs cannot both go to {to}")));
        }
        let port = new_input(w, &scope, name, to)?;
        for sg in all {
            let here = w.doc.subgraphs[sg].clone();
            let mut inputs = here.inputs;
            if sg == id || !inputs.iter().any(|had| had.name == *name) {
                inputs.push(port.clone());
                put(w, sg, (inputs, here.outputs), &Names::new(), &Names::new())?;
            }
        }
        let from = OutPortRef {
            node: NodeId::new(NodeId::SUBGRAPH_INPUTS),
            port: name.clone(),
        };
        super::links::connect(w, &scope, &from, to)?;
    }
    Ok(())
}

/// The socket for a port inside, with its type and the value, limits and control it has now: a call that leaves it unset
/// gives the same as before.
fn new_input(
    w: &Work,
    scope: &Scope,
    name: &PortName,
    to: &InPortRef,
) -> Result<InterfacePort, EditError> {
    let typer = Typer::new(&w.doc, w.specs, w.models);
    let (node, spec) = typer.node_spec(scope, &to.node)?;
    let port = spec
        .input_port(&to.port)
        .ok_or_else(|| EditError::UnknownPort {
            node: to.node.clone(),
            port: to.port.clone(),
        })?;
    if port.const_only {
        return Err(EditError::ConstOnly { to: to.clone() });
    }
    if let Some(Input::Link { from }) = node.inputs.get(&to.port) {
        return Err(w.bad(format!(
            "{to} reads {from} in {scope}; disconnect it there first"
        )));
    }
    let made = crate::sockets::for_input(&typer, scope, to);
    let made = made.ok_or_else(|| w.bad(format!("{to} cannot be an input of the subgraph")))?;
    Ok(InterfacePort {
        name: name.clone(),
        label: None,
        ..made
    })
}

fn new_output(
    w: &Work,
    scope: &Scope,
    name: &PortName,
    from: OutPortRef,
) -> Result<SubgraphOutput, EditError> {
    let typer = Typer::new(&w.doc, w.specs, w.models);
    if !from.node.is_subgraph_inputs() {
        typer.node_spec(scope, &from.node)?;
    }
    let made = crate::sockets::for_output(&typer, scope, &from);
    let made = made.ok_or_else(|| typer.no_output(scope, &from))?;
    Ok(SubgraphOutput {
        name: name.clone(),
        label: None,
        ..made
    })
}
