//! Node ops: add, remove (with reconnect), insert on a link, mode, title, props, version, variadics.

use super::links::replace_input;
use super::*;
use crate::migrate::upgrade_node;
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
            replace_input(w, scope, &to, None)?;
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
    let Some(Input::Link { from }) = w.node(scope, &link.node)?.inputs.get(&link.port).cloned()
    else {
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
            .filter(|p| p.variadic.is_none() && !p.const_only)
            .map(|p| (rank(p), p))
            .filter(|(c, _)| c.is_allowed())
            .min_by_key(|(c, p)| (c.rank(), p.name != from.port))
            .map(|(_, p)| p.name.clone())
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
    Ok(vec![undo])
}

fn variadic_spec(
    w: &Work,
    scope: &Scope,
    id: &NodeId,
    port: &PortName,
) -> Result<Variadic, EditError> {
    let typer = w.typer();
    let (_, spec) = typer.node_spec(scope, id)?;
    spec.input_port(port)
        .and_then(|p| p.variadic)
        .ok_or_else(|| w.bad(format!("{id} has no variadic port {}", port.base())))
}

pub(super) fn add_variadic(
    w: &mut Work,
    scope: &Scope,
    id: &NodeId,
    port: &PortName,
) -> Result<Inverse, EditError> {
    let rule = variadic_spec(w, scope, id, port)?;
    let base = port.base().to_owned();
    let node = w.node_mut(scope, id)?;
    let next = node
        .inputs
        .keys()
        .filter(|k| k.base() == base)
        .filter_map(PortName::variadic_index)
        .max()
        .map_or(0, |m| m + 1);
    if rule.max.is_some_and(|max| next >= max) {
        return Err(w.bad(format!("{base} already has its maximum of {} ports", next)));
    }
    let name = PortName::new(format!("{base}.{next}"));
    w.node_mut(scope, id)?
        .inputs
        .insert(name.clone(), Input::Const { value: Value::Null });
    Ok(vec![EditOp::RemoveVariadicPort {
        scope: scope.clone(),
        to: InPortRef {
            node: id.clone(),
            port: name,
        },
    }])
}

/// Removes `name.N` and renumbers the higher instances (and their routes) down by one.
pub(super) fn remove_variadic(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
) -> Result<Inverse, EditError> {
    let rule = variadic_spec(w, scope, &to.node, &to.port)?;
    let Some(index) = to.port.variadic_index() else {
        return Err(w.bad(format!("{to} is not a variadic instance (name.N)")));
    };
    let base = to.port.base().to_owned();
    let count = w
        .node(scope, &to.node)?
        .inputs
        .keys()
        .filter(|k| k.base() == base)
        .count() as u32;
    if !w.node(scope, &to.node)?.inputs.contains_key(&to.port) {
        return Err(w.bad(format!("{to} does not exist")));
    }
    if count <= rule.min {
        return Err(w.bad(format!("{base} needs at least {} ports", rule.min)));
    }
    let undo = w.snapshot(std::slice::from_ref(scope), false);
    let renamed = |name: &str| -> Option<String> {
        let (b, i) = name.split_once('.')?;
        let i: u32 = i.parse().ok()?;
        (b == base && i > index).then(|| format!("{b}.{}", i - 1))
    };
    let node = w.node_mut(scope, &to.node)?;
    node.inputs.remove(&to.port);
    let moved: Vec<PortName> = node
        .inputs
        .keys()
        .filter(|k| renamed(k.as_str()).is_some())
        .cloned()
        .collect();
    for k in moved {
        if let (Some(v), Some(n)) = (node.inputs.remove(&k), renamed(k.as_str())) {
            node.inputs.insert(PortName::new(n), v);
        }
    }
    let prefix = format!("{}:", to.node);
    let routes = &mut w.doc.scope_layout_mut(scope).routes;
    routes.remove(&to.to_string());
    let shifted: Vec<String> = routes
        .keys()
        .filter(|k| k.strip_prefix(&prefix).and_then(renamed).is_some())
        .cloned()
        .collect();
    for k in shifted {
        if let (Some(v), Some(n)) = (routes.remove(&k), k.strip_prefix(&prefix).and_then(renamed)) {
            routes.insert(format!("{prefix}{n}"), v);
        }
    }
    Ok(vec![undo])
}
