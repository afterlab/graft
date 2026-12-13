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
        let (_, spec) = typer.node_spec(scope, &to.node)?;
        let expected = spec.input_port(&to.port).map(|p| p.ty.clone());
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

/// Sets or clears one input and returns what restores it, route included: a wire's reroutes
/// belong to the link, so they go when the link goes.
pub(super) fn replace_input(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
    new: Option<Input>,
) -> Result<Inverse, EditError> {
    let keeps_link = matches!(new, Some(Input::Link { .. }));
    let node = w.node_mut(scope, &to.node)?;
    let prev = match new {
        Some(input) => node.inputs.insert(to.port.clone(), input),
        None => node.inputs.remove(&to.port),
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
    w.node(scope, &to.node)?;
    check_link(w, scope, from, to)?;
    replace_input(w, scope, to, Some(Input::Link { from: from.clone() }))
}

pub(super) fn disconnect(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
) -> Result<Inverse, EditError> {
    match w.node(scope, &to.node)?.inputs.get(&to.port) {
        Some(Input::Const { .. }) => Err(w.bad(format!(
            "{to} is not connected; use reset_input to clear a constant"
        ))),
        Some(Input::Link { .. }) => replace_input(w, scope, to, None),
        None => Ok(Vec::new()),
    }
}

pub(super) fn reset_input(
    w: &mut Work,
    scope: &Scope,
    to: &InPortRef,
) -> Result<Inverse, EditError> {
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
