//! Node ops: add, remove (with reconnect), insert on a link, mode, title, props, version, variadics.

use super::links::{replace_input, unlink};
use super::*;
use crate::migrate::{move_inputs, rename_output, settle_node, upgrade_node};
use crate::topology::call_cycle;
use serde_json::Value;

#[allow(clippy::too_many_arguments)]
pub(super) fn add_node(
    w: &mut Work,
    scope: &Scope,
    id: &mut Option<NodeId>,
    ty: &NodeTypeRef,
    inputs: &BTreeMap<PortName, Input>,
    pos: Option<[f32; 2]>,
    title: &Option<String>,
    props: &BTreeMap<String, Value>,
) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    if !w.trusted && w.typer().spec(ty).is_none() {
        return Err(EditError::UnknownNodeType { ty: ty.clone() });
    }
    let nid = match id.clone() {
        Some(wanted) => {
            if !NodeId::is_valid(wanted.as_str()) {
                return Err(
                    w.bad(format!("{wanted} is not a valid node id (lower-case letters, digits and underscores, 2 to 32 characters)"))
                );
            }
            if w.doc.node(scope, &wanted).is_some() {
                return Err(EditError::DuplicateId {
                    id: wanted.to_string(),
                });
            }
            w.mapped(Some(wanted.as_str()), wanted.as_str());
            wanted
        }
        None => {
            let generated = w.doc.fresh_node_id(scope);
            w.mapped(None, generated.as_str());
            *id = Some(generated.clone());
            generated
        }
    };
    let node = Node {
        ty: ty.clone(),
        inputs: BTreeMap::new(),
        title: title.clone(),
        mode: NodeMode::Active,
        props: props.clone(),
        extra: BTreeMap::new(),
    };
    if let Some(nodes) = w.doc.scope_nodes_mut(scope) {
        nodes.insert(nid.clone(), node);
    }
    if let Some(pos) = pos {
        w.doc.scope_layout_mut(scope).nodes.insert(
            nid.clone(),
            NodeLayout {
                pos,
                ..NodeLayout::default()
            },
        );
    }
    if matches!(ty, NodeTypeRef::Subgraph(_)) && call_cycle(&w.doc).is_some() {
        return Err(EditError::Cycle { path: vec![nid] });
    }
    for (port, input) in inputs {
        let to = InPortRef {
            node: nid.clone(),
            port: port.clone(),
        };
        match input {
            Input::Link { from } => super::links::connect(w, scope, from, &to)?,
            Input::Const { value } => super::links::set_input(w, scope, &to, value)?,
        };
    }
    Ok(vec![EditOp::RemoveNodes {
        scope: scope.clone(),
        ids: vec![nid],
        reconnect: false,
    }])
}

pub(super) fn remove_nodes(
    w: &mut Work,
    scope: &Scope,
    ids: &[NodeId],
    reconnect: bool,
) -> Result<Inverse, EditError> {
    for id in ids {
        w.node(scope, id)?;
    }
    w.unlocked(scope, ids)?;
    let undo = w.snapshot(std::slice::from_ref(scope), scope.is_root());
    for id in ids {
        if w.doc.node(scope, id).is_none() {
            continue;
        }
        if reconnect {
            splice(w, scope, id)?;
        }
        for (to, _) in w.doc.consumers(scope, id) {
            unlink(w, scope, &to)?;
        }
        if let Some(nodes) = w.doc.scope_nodes_mut(scope) {
            nodes.remove(id);
        }
        let layout = w.doc.scope_layout_mut(scope);
        layout.nodes.remove(id);
        layout
            .routes
            .retain(|dest, _| dest.split(':').next() != Some(id.as_str()));
        if scope.is_root() {
            w.doc
                .interface
                .inputs
                .iter_mut()
                .for_each(|i| i.bind.retain(|b| &b.node != id));
            w.doc.interface.outputs.retain(|o| &o.from.node != id);
        }
    }
    Ok(vec![undo])
}

/// Like bypass: each consumer of the node's outputs is fed from the first input of the node that
/// is linked and fits it, where the types allow.
fn splice(w: &mut Work, scope: &Scope, id: &NodeId) -> Result<(), EditError> {
    let (node, spec) = {
        let typer = w.typer();
        let (n, s) = typer.node_spec(scope, id)?;
        (n.clone(), s)
    };
    let mut sources: Vec<(PortName, OutPortRef)> = Vec::new();
    for p in &spec.inputs {
        let mut instances: Vec<_> = node
            .inputs
            .iter()
            .filter(|(k, _)| k.base() == p.name.as_str())
            .collect();
        instances.sort_by_key(|(k, _)| k.variadic_index());
        sources.extend(instances.into_iter().filter_map(|(k, i)| {
            if let Input::Link { from } = i {
                Some((k.clone(), from.clone()))
            } else {
                None
            }
        }));
    }
    for (to, _out) in w.doc.consumers(scope, id) {
        let pick = {
            let typer = w.typer();
            sources
                .iter()
                .map(|(_, from)| from)
                .find(|from| matches!(typer.can_connect(scope, from, &to), Ok(c) if c.is_allowed()))
                .cloned()
        };
        if let Some(from) = pick {
            replace_input(w, scope, &to, Some(Input::Link { from }))?;
        }
    }
    Ok(())
}

/// Puts a new node on an existing link and wires the best-matching ports.
pub(super) fn insert_on_link(
    w: &mut Work,
    scope: &Scope,
    link: &InPortRef,
    id: &mut Option<NodeId>,
    ty: &NodeTypeRef,
    pos: [f32; 2],
) -> Result<Inverse, EditError> {
    if !link.node.is_subgraph_outputs() {
        w.node(scope, &link.node)?;
    }
    let Some(from) = w.doc.link_source(scope, link).cloned() else {
        return Err(w.bad(format!(
            "{link} is not connected, so there is no link to insert on"
        )));
    };
    let undo = w.snapshot(std::slice::from_ref(scope), false);
    add_node(
        w,
        scope,
        id,
        ty,
        &BTreeMap::new(),
        Some(pos),
        &None,
        &BTreeMap::new(),
    )?;
    let nid = id.clone().expect("add_node fills the id");
    let no_fit = |w: &Work| {
        w.bad(format!(
            "{ty} has no ports that fit between {from} and {link}"
        ))
    };

    let into = {
        let typer = w.typer();
        let (_, spec) = typer.node_spec(scope, &nid)?;
        let src = typer.output_type(scope, &from);
        let env = Bindings::for_spec(&spec);
        let rank = |p: &PortSpec| match &src {
            Some(t) => connectable(t, &p.ty, &env),
            None => Connectable::Exact,
        };
        spec.inputs
            .iter()
            .filter(|p| !p.const_only)
            .map(|p| (rank(p), p))
            .filter(|(c, _)| c.is_allowed())
            .min_by_key(|(c, p)| (c.rank(), p.name != from.port))
            .map(|(_, p)| match p.variadic {
                // A list takes the wire on its first part.
                Some(_) => PortName::new(format!("{}.0", p.name)),
                None => p.name.clone(),
            })
    };
    let Some(into) = into else {
        return Err(no_fit(w));
    };
    super::links::connect(
        w,
        scope,
        &from,
        &InPortRef {
            node: nid.clone(),
            port: into.clone(),
        },
    )?;

    let out = {
        let typer = w.typer();
        let (_, spec) = typer.node_spec(scope, &nid)?;
        spec.outputs
            .iter()
            .filter_map(|o| {
                let src = OutPortRef {
                    node: nid.clone(),
                    port: o.name.clone(),
                };
                typer
                    .can_connect(scope, &src, link)
                    .ok()
                    .filter(Connectable::is_allowed)
                    .map(|c| (c.rank(), o.name != link.port, o.name.clone()))
            })
            .min()
            .map(|(_, _, name)| name)
    };
    let Some(out) = out else {
        return Err(no_fit(w));
    };
    super::links::connect(
        w,
        scope,
        &OutPortRef {
            node: nid.clone(),
            port: out,
        },
        link,
    )?;
    // The wire's reroutes stay on the first half of the old route.
    let layout = w.doc.scope_layout_mut(scope);
    if let Some(via) = layout.routes.remove(&link.to_string()) {
        layout.routes.insert(
            InPortRef {
                node: nid,
                port: into,
            }
            .to_string(),
            via,
        );
    }
    Ok(vec![undo])
}

pub(super) fn set_mode(
    w: &mut Work,
    scope: &Scope,
    ids: &[NodeId],
    mode: NodeMode,
) -> Result<Inverse, EditError> {
    let mut inverse = Vec::new();
    for id in ids {
        let node = w.node_mut(scope, id)?;
        let prev = std::mem::replace(&mut node.mode, mode);
        inverse.push(EditOp::SetNodeMode {
            scope: scope.clone(),
            ids: vec![id.clone()],
            mode: prev,
        });
    }
    Ok(inverse)
}

pub(super) fn set_title(
    w: &mut Work,
    scope: &Scope,
    id: &NodeId,
    title: &Option<String>,
) -> Result<Inverse, EditError> {
    let prev = std::mem::replace(&mut w.node_mut(scope, id)?.title, title.clone());
    Ok(vec![EditOp::SetNodeTitle {
        scope: scope.clone(),
        id: id.clone(),
        title: prev,
    }])
}

/// `null` removes a prop.
pub(super) fn set_props(
    w: &mut Work,
    scope: &Scope,
    id: &NodeId,
    props: &BTreeMap<String, Value>,
) -> Result<Inverse, EditError> {
    let node = w.node_mut(scope, id)?;
    let mut prev = BTreeMap::new();
    for (k, v) in props {
        let old = if v.is_null() {
            node.props.remove(k)
        } else {
            node.props.insert(k.clone(), v.clone())
        };
        prev.entry(k.clone()).or_insert(old.unwrap_or(Value::Null));
    }
    Ok(vec![EditOp::SetNodeProps {
        scope: scope.clone(),
        id: id.clone(),
        props: prev,
    }])
}

/// Moves a node to another version of its type, running the declared migrations when the major grows.
pub(super) fn change_version(
    w: &mut Work,
    scope: &Scope,
    id: &NodeId,
    to: &NodeTypeRef,
) -> Result<Inverse, EditError> {
    let current = w.node(scope, id)?.ty.clone();
    let (
        NodeTypeRef::Plugin { plugin, .. },
        NodeTypeRef::Plugin {
            plugin: target_plugin,
            ..
        },
    ) = (&current, to)
    else {
        return Err(w.bad("only plugin node types have versions"));
    };
    if plugin != target_plugin {
        return Err(w.bad(format!(
            "cannot change {current} to a type of another plugin"
        )));
    }
    let spec = w
        .typer()
        .spec(to)
        .ok_or_else(|| EditError::UnknownNodeType { ty: to.clone() })?;
    let undo = w.snapshot(std::slice::from_ref(scope), scope.is_root());
    let plugin = plugin.clone();
    upgrade_node(&mut w.doc, scope, id, &plugin, &spec).map_err(|e| w.bad(e.to_string()))?;
    settle_node(&mut w.doc, w.specs, scope, id);
    Ok(vec![undo])
}

/// Another type in the place of a node. What has the same name in both stays; a value the new type does not take and a
/// wire of another kind go (a wire of another architecture stays and is reported, as after changing the model file).
pub(super) fn replace_node(
    w: &mut Work,
    scope: &Scope,
    id: &NodeId,
    ty: &NodeTypeRef,
) -> Result<Inverse, EditError> {
    let old = w.typer().declared_spec(w.node(scope, id)?);
    let new = w
        .typer()
        .spec(ty)
        .ok_or_else(|| EditError::UnknownNodeType { ty: ty.clone() })?;
    let undo = w.snapshot(std::slice::from_ref(scope), scope.is_root());

    move_inputs(&mut w.doc, scope, id, &|p| {
        new.input_port(p)
            .map(|_| p.clone())
            .or_else(|| new.renamed_input(p))
    });
    let used: Vec<PortName> = w
        .doc
        .consumers(scope, id)
        .into_iter()
        .map(|(_, p)| p)
        .chain(w.doc.interface.outputs.iter().map(|o| o.from.port.clone()))
        .collect();
    for port in used {
        if new.outputs.iter().any(|o| o.name == port) {
            continue;
        }
        let was = old.as_ref().map(|s| s.outputs.as_slice()).unwrap_or(&[]);
        // `Model` of `Model<flux1>` and of `Model<A>`.
        let kind = |o: &OutPortSpec| o.ty.to_string().split('<').next().map(str::to_owned);
        let is_same_kind =
            |o: &&OutPortSpec| was.iter().any(|w| w.name == port && kind(w) == kind(o));
        let mut same = new.outputs.iter().filter(is_same_kind);
        let only = same.next().filter(|_| same.next().is_none());
        let now = new
            .renamed_output(&port)
            .or_else(|| only.map(|o| o.name.clone()));
        if let Some(now) = now {
            rename_output(&mut w.doc, scope, id, &port, &now);
        }
    }

    let node = w.node_mut(scope, id)?;
    node.ty = ty.clone();
    node.inputs.retain(|port, input| {
        let (Input::Const { value }, Some(p)) = (input, new.input_port(port)) else {
            return true;
        };
        if let Some(now) = p.constraints.current_choice(value) {
            *value = now;
        }
        crate::check_const(p.ty.concrete(), p, value).is_ok()
    });
    let into = node.inputs.iter().filter_map(|(port, input)| match input {
        Input::Link { from } => Some((
            InPortRef {
                node: id.clone(),
                port: port.clone(),
            },
            from.clone(),
        )),
        Input::Const { .. } => None,
    });
    let into: Vec<(InPortRef, OutPortRef)> = into.collect();
    let out = w.doc.consumers(scope, id).into_iter().map(|(to, port)| {
        let node = id.clone();
        (to, OutPortRef { node, port })
    });
    for (to, from) in into.into_iter().chain(out.collect::<Vec<_>>()) {
        let fits = match w.typer().can_connect(scope, &from, &to) {
            Ok(Connectable::No(why)) => matches!(
                why,
                Mismatch::Arch { .. } | Mismatch::Binding { .. } | Mismatch::Bound { .. }
            ),
            // It comes back with the setting.
            Err(EditError::HiddenOutput { .. }) => true,
            other => other.is_ok(),
        };
        if !fits {
            unlink(w, scope, &to)?;
        }
    }
    if scope.is_root() {
        let has = |o: &InterfaceOutput| {
            &o.from.node != id || new.outputs.iter().any(|p| p.name == o.from.port)
        };
        w.doc.interface.outputs.retain(has);
    }
    Ok(vec![undo])
}

/// The parts of a list input of a node, and the node's title for messages.
fn parts_of(
    w: &Work,
    scope: &Scope,
    id: &NodeId,
    port: &PortName,
) -> Result<(Parts, String, u32), EditError> {
    let typer = w.typer();
    let (node, spec) = typer.node_spec(scope, id)?;
    spec.input_port(port)
        .and_then(|p| Some((Parts::of(node, p)?, spec.title.clone(), p.variadic?.min)))
        .ok_or_else(|| w.bad(format!("{id} has no variadic port {}", port.base())))
}

/// `values` adds `values.N` after the highest one stored; `values.4` adds exactly that empty part
/// (the positions before it exist too, filled or not).
pub(super) fn add_variadic(
    w: &mut Work,
    scope: &Scope,
    id: &NodeId,
    port: &PortName,
) -> Result<Inverse, EditError> {
    let (parts, title, _) = parts_of(w, scope, id, port)?;
    let base = port.base().to_owned();
    let stored = &w.node(scope, id)?.inputs;
    let used = stored
        .keys()
        .filter(|k| k.base() == base)
        .filter_map(PortName::variadic_index)
        .max()
        .map_or(0, |m| m.saturating_add(1));
    let name = match port.variadic_index() {
        Some(_) if stored.contains_key(port) => {
            return Err(w.bad(format!("{id} has {port} already")));
        }
        Some(_) => port.clone(),
        None => PortName::new(format!("{base}.{used}")),
    };
    let index = name.variadic_index().unwrap_or(u32::MAX);
    if !w.trusted && index >= parts.count() && parts.next().is_none_or(|n| index > n) {
        return Err(w.bad(match parts.next() {
            None => parts.full(&title),
            Some(n) => format!(
                "{id} has no {} yet, so {name} cannot be added",
                parts.port(n)
            ),
        }));
    }
    w.node_mut(scope, id)?
        .inputs
        .insert(name.clone(), Input::Const { value: Value::Null });
    Ok(vec![EditOp::ResetInput {
        scope: scope.clone(),
        to: InPortRef {
            node: id.clone(),
            port: name,
        },
    }])
}

/// Removes `name.N` and moves the higher instances (their routes and row heights) down by one. An
/// empty position below the highest one in use counts as a part, stored or not.
pub(super) fn remove_variadic(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
) -> Result<Inverse, EditError> {
    let (parts, title, min) = parts_of(w, scope, &to.node, &to.port)?;
    let Some(index) = to.port.variadic_index() else {
        return Err(w.bad(format!("{to} is not a variadic instance (name.N)")));
    };
    let base = to.port.base().to_owned();
    let used = w
        .node(scope, &to.node)?
        .inputs
        .keys()
        .filter(|k| k.base() == base)
        .filter_map(PortName::variadic_index)
        .max()
        .map_or(0, |m| m.saturating_add(1));
    if index >= used {
        return Err(w.bad(format!("{to} does not exist")));
    }
    if used <= min && !w.trusted {
        let least = parts.least();
        return Err(w.bad(format!("{title} needs at least {least}")));
    }
    let undo = w.snapshot(std::slice::from_ref(scope), scope.is_root());
    let moved = |name: &PortName| -> Option<PortName> {
        match name.variadic_index().filter(|_| name.base() == base) {
            Some(i) if i == index => None,
            Some(i) if i > index => Some(PortName::new(format!("{base}.{}", i - 1))),
            _ => Some(name.clone()),
        }
    };
    move_inputs(&mut w.doc, scope, &to.node, &moved);
    Ok(vec![undo])
}
