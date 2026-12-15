//! And, Or, Not, Xor, Clamp.

use super::*;
use crate::args::{int, out};

fn invalid(msg: String) -> NodeError {
    NodeError::Invalid(msg)
}

fn flag(b: bool) -> Outputs {
    out("result", RValue::Const(ConstValue::Bool(b)))
}

fn values(a: &Args<'_>) -> Result<Vec<bool>, NodeError> {
    a.variadic("values")
        .into_iter()
        .map(|(i, v)| match v {
            RValue::Const(ConstValue::Bool(b)) => Ok(*b),
            _ => Err(invalid(format!("Value {i} must be on or off"))),
        })
        .collect()
}

pub(super) fn and(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    Ok(flag(values(a)?.iter().all(|b| *b)))
}

pub(super) fn or(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    Ok(flag(values(a)?.iter().any(|b| *b)))
}

pub(super) fn not(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    Ok(flag(!a.bool("value")?))
}

pub(super) fn xor(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    Ok(flag(a.bool("a")? != a.bool("b")?))
}

pub(super) fn clamp(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let (x, lo, hi) = (a.float("value")?, a.float("min")?, a.float("max")?);
    if lo > hi {
        return Err(invalid(format!("min {lo} is above max {hi}")));
    }
    let r = x.clamp(lo, hi);
    if !r.is_finite() || r.abs() >= i64::MAX as f64 {
        return Err(invalid(format!("clamp of {x} is not a usable number")));
    }
    let mut outputs = out("float", RValue::Const(ConstValue::Float(r)));
    outputs.extend(out("int", int(r.trunc() as i64)));
    Ok(outputs)
}
