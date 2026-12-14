//! Math and Compare.

use super::*;
use crate::args::{int, out};
use std::cmp::Ordering;

fn invalid(msg: String) -> NodeError {
    NodeError::Invalid(msg)
}

pub(super) fn math(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let op = a.string("op")?;
    let (x, y) = (a.float("a")?, a.float("b")?);
    let result = match op {
        "add" => x + y,
        "sub" => x - y,
        "mul" => x * y,
        "div" | "mod" if y == 0.0 => return Err(invalid(format!("{op} by zero"))),
        "div" => x / y,
        "mod" => x - y * (x / y).floor(),
        "pow" => x.powf(y),
        "sign" => {
            if x == 0.0 {
                0.0
            } else {
                x.signum()
            }
        }
        "hypot" => x.hypot(y),
        "sin" => x.sin(),
        "cos" => x.cos(),
        "tan" => x.tan(),
        "atan2" => x.atan2(y),
        "sqrt" if x < 0.0 => return Err(invalid(format!("sqrt of {x}, which is negative"))),
        "sqrt" => x.sqrt(),
        "log" | "log2" | "log10" if x <= 0.0 => {
            return Err(invalid(format!("{op} of {x}, which is not above zero")));
        }
        "log" => x.ln(),
        "log2" => x.log2(),
        "log10" => x.log10(),
        "min" => x.min(y),
        "max" => x.max(y),
        "abs" => x.abs(),
        "floor" => x.floor(),
        "ceil" => x.ceil(),
        "round" => x.round(),
        other => return Err(invalid(format!("unknown operation {other}"))),
    };
    if !result.is_finite() {
        return Err(invalid(format!(
            "{op} of {x} and {y} is not a finite number"
        )));
    }
    if result.abs() >= i64::MAX as f64 {
        return Err(invalid(format!(
            "{op} of {x} and {y} is too large for an Int output"
        )));
    }
    let mut outputs = out("float", RValue::Const(ConstValue::Float(result)));
    outputs.extend(out("int", int(result.trunc() as i64)));
    Ok(outputs)
}

fn ordering(a: &RValue, b: &RValue) -> Result<Ordering, NodeError> {
    use ConstValue::*;
    let (RValue::Const(x), RValue::Const(y)) = (a, b) else {
        return Err(invalid(
            "Compare reads Int, Float and String values only".into(),
        ));
    };
    let float = |v: &ConstValue| match v {
        Int(i) => Some(*i as f64),
        Float(f) => Some(*f),
        _ => None,
    };
    match (x, y) {
        (Int(p), Int(q)) => Ok(p.cmp(q)),
        (String(p), String(q)) => Ok(p.cmp(q)),
        _ => match (float(x), float(y)) {
            (Some(p), Some(q)) => p
                .partial_cmp(&q)
                .ok_or_else(|| invalid("cannot compare NaN".into())),
            _ => Err(invalid(
                "Compare needs two Int or Float values, or two String values".into(),
            )),
        },
    }
}

pub(super) fn compare(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let (x, y) = (
        a.get("a").ok_or_else(|| invalid("a has no value".into()))?,
        a.get("b").ok_or_else(|| invalid("b has no value".into()))?,
    );
    let o = ordering(x, y)?;
    let result = match a.string("op")? {
        "eq" => o == Ordering::Equal,
        "ne" => o != Ordering::Equal,
        "lt" => o == Ordering::Less,
        "le" => o != Ordering::Greater,
        "gt" => o == Ordering::Greater,
        "ge" => o != Ordering::Less,
        other => return Err(invalid(format!("unknown comparison {other}"))),
    };
    Ok(out("result", RValue::Const(ConstValue::Bool(result))))
}
