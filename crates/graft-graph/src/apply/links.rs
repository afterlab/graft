//! Links and constants: `connect`, `disconnect`, `set_input`, `reset_input`.

use super::*;
use crate::constant::check_const;
use serde_json::Value;

/// Refuses a link the type system or the graph shape does not allow (a no-op when trusted).
pub(super) fn check_link(
    w: &Work,
    scope: &Scope,
    from: &OutPortRef,
    to: &InPortRef,
) -> Result<(), EditError> {
    if w.trusted {
        return Ok(());
    }
    let typer = w.typer();
    if let Connectable::No(reason) = typer.can_connect(scope, from, to)? {
        let expected = match scope {
            Scope::Subgraph(id) if to.node.is_subgraph_outputs() => w
                .doc
                .subgraphs
                .get(id)
                .and_then(|s| s.outputs.iter().find(|o| o.name == to.port))
                .map(|o| o.ty.clone()),
            _ => {
                let (_, spec) = typer.node_spec(scope, &to.node)?;
                spec.input_port(&to.port).map(|p| p.ty.clone())
            }
        };
        if let (Some(found), Some(expected)) = (typer.output_type(scope, from), expected) {
            return Err(EditError::TypeMismatch {
                from: from.clone(),
                to: to.clone(),
                found: Box::new(found),
                expected: Box::new(expected),
                reason: Box::new(reason),
            });
        }
    }
    Ok(())
}

fn restore_input(scope: &Scope, to: &InPortRef, prev: Option<&Input>) -> EditOp {
    match prev {
        Some(Input::Link { from }) => EditOp::Connect {
            scope: scope.clone(),
            from: from.clone(),
            to: to.clone(),
        },
        Some(Input::Const { value }) => EditOp::SetInput {
            scope: scope.clone(),
            to: to.clone(),
            value: value.clone(),
        },
        None => EditOp::ResetInput {
            scope: scope.clone(),
            to: to.clone(),
        },
    }
}

/// The subgraph output `$out:<name>` of a scope.
fn output_mut<'w>(
    w: &'w mut Work,
    scope: &Scope,
    to: &InPortRef,
) -> Result<&'w mut SubgraphOutput, EditError> {
    w.scope_ok(scope)?;
    let sg = match scope {
        Scope::Subgraph(id) => w.doc.subgraphs.get_mut(id),
        Scope::Root => None,
    };
    sg.and_then(|s| s.outputs.iter_mut().find(|o| o.name == to.port))
        .ok_or_else(|| EditError::UnknownPort {
            node: to.node.clone(),
            port: to.port.clone(),
        })
}

/// Ends the link on an input. An empty part keeps its place in its list.
pub(super) fn unlink(w: &mut Work, scope: &Scope, to: &InPortRef) -> Result<Inverse, EditError> {
    replace_input(w, scope, to, crate::parts::left_behind(&to.port))
}

/// Refuses a part a full list has no room for (its place exists already when it was only emptied).
fn check_room(w: &Work, scope: &Scope, to: &InPortRef) -> Result<(), EditError> {
    if w.trusted || to.port.variadic_index().is_none() {
        return Ok(());
    }
    let typer = w.typer();
    let (node, spec) = typer.node_spec(scope, &to.node)?;
    let Some(parts) = spec.input_port(&to.port).and_then(|p| Parts::of(node, p)) else {
        return Ok(());
    };
    if node.inputs.contains_key(&to.port) || parts.first_free().is_some() {
        return Ok(());
    }
    Err(w.bad(parts.full(&spec.title)))
}

/// Sets or clears one input (a node's, or a subgraph output `$out:image`) and returns what restores
/// it, route included: a wire's reroutes belong to the link, so they go when the link goes.
pub(super) fn replace_input(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
    new: Option<Input>,
) -> Result<Inverse, EditError> {
    let keeps_link = matches!(new, Some(Input::Link { .. }));
    let prev = if to.node.is_subgraph_outputs() {
        let from = match new {
            Some(Input::Link { from }) => Some(from),
            _ => None,
        };
        std::mem::replace(&mut output_mut(w, scope, to)?.from, from)
            .map(|from| Input::Link { from })
    } else {
        let node = w.node_mut(scope, &to.node)?;
        match new {
            Some(input) => node.inputs.insert(to.port.clone(), input),
            None => node.inputs.remove(&to.port),
        }
    };
    let mut inverse = vec![restore_input(scope, to, prev.as_ref())];
    if !keeps_link
        && matches!(prev, Some(Input::Link { .. }))
        && let Some(via) = w.doc.scope_layout_mut(scope).routes.remove(&to.to_string())
    {
        inverse.push(EditOp::SetRoute {
            scope: scope.clone(),
            to: to.clone(),
            via,
        });
    }
    Ok(inverse)
}

pub(super) fn connect(
    w: &mut Work,
    scope: &Scope,
    from: &OutPortRef,
    to: &InPortRef,
) -> Result<Inverse, EditError> {
    if !to.node.is_subgraph_outputs() {
        w.node(scope, &to.node)?;
        check_room(w, scope, to)?;
    }
    check_link(w, scope, from, to)?;
    replace_input(w, scope, to, Some(Input::Link { from: from.clone() }))
}

pub(super) fn disconnect(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
) -> Result<Inverse, EditError> {
    if to.node.is_subgraph_outputs() {
        return replace_input(w, scope, to, None);
    }
    match w.node(scope, &to.node)?.inputs.get(&to.port) {
        Some(Input::Const { value }) if value.is_null() => Ok(Vec::new()),
        Some(Input::Const { .. }) => Err(w.bad(format!(
            "{to} is not connected; use reset_input to clear a constant"
        ))),
        Some(Input::Link { .. }) => unlink(w, scope, to),
        None => Ok(Vec::new()),
    }
}

pub(super) fn reset_input(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
) -> Result<Inverse, EditError> {
    if to.node.is_subgraph_outputs() {
        return replace_input(w, scope, to, None);
    }
    if w.node(scope, &to.node)?.inputs.contains_key(&to.port) {
        replace_input(w, scope, to, None)
    } else {
        Ok(Vec::new())
    }
}

pub(super) fn set_input(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
    value: &Value,
) -> Result<Inverse, EditError> {
    w.node(scope, &to.node)?;
    if !w.trusted {
        let typer = w.typer();
        let (_, spec) = typer.node_spec(scope, &to.node)?;
        let port = spec
            .input_port(&to.port)
            .ok_or_else(|| EditError::UnknownPort {
                node: to.node.clone(),
                port: to.port.clone(),
            })?;
        if port.link_only {
            return Err(EditError::LinkOnly { to: to.clone() });
        }
        check_room(w, scope, to)?;
        let ty = typer.typing(scope, &to.node).and_then(|t| {
            t.inputs
                .iter()
                .find(|(n, _)| n.as_str() == to.port.base())
                .and_then(|(_, t)| t.clone())
        });
        check_const(ty.as_ref(), port, value).map_err(|p| EditError::InvalidValue {
            to: to.clone(),
            reason: p.to_string(),
        })?;
    }
    replace_input(
        w,
        scope,
        to,
        Some(Input::Const {
            value: value.clone(),
        }),
    )
}
