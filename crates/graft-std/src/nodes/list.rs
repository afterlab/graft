//! Switch, MakeList, ListIndex, ListLength: they route values (handles included) without reading them.

use super::*;
use crate::args::{int, out};

fn invalid(msg: String) -> NodeError {
    NodeError::Invalid(msg)
}

fn selected(a: &Args<'_>) -> Result<PortName, NodeError> {
    let index = a.int("index")?;
    if index < 0 {
        return Err(invalid(format!("index {index} is negative")));
    }
    Ok(PortName::new(format!("values.{index}")))
}

/// Only `values.<index>` is evaluated.
pub(super) fn switch_want(a: &Args<'_>) -> Vec<PortName> {
    selected(a).into_iter().collect()
}

pub(super) fn switch(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let port = selected(a)?;
    let value = a.get(port.as_str()).ok_or_else(|| {
        let index = a.int("index").unwrap_or_default();
        invalid(format!(
            "set to index {index}, but Index {index} is empty"
        ))
    })?;
    Ok(out("value", value.clone()))
}

pub(super) fn make_list(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    Ok(out(
        "list",
        RValue::List(
            a.variadic("items")
                .into_iter()
                .map(|(_, v)| v.clone())
                .collect(),
        ),
    ))
}

pub(super) fn list_index(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let items = a.list("list")?;
    let index = a.int("index")?;
    let at = if index < 0 {
        index + items.len() as i64
    } else {
        index
    };
    let item = usize::try_from(at)
        .ok()
        .and_then(|at| items.get(at))
        .ok_or_else(|| {
            invalid(format!(
                "index {index} is outside a list of {}",
                items.len()
            ))
        })?;
    Ok(out("item", item.clone()))
}

pub(super) fn list_length(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    Ok(out("length", int(a.list("list")?.len() as i64)))
}
