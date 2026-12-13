//! Int, Float, String, Bool, Seed: constants that pass through (so a value can be linked from one).

use super::*;
use crate::args::out;

/// `value` to `value`, with an `Int` accepted where a `Float` is declared.
pub(super) fn identity(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let v = a
        .get("value")
        .ok_or_else(|| NodeError::Invalid("value has no value".into()))?;
    Ok(out("value", v.clone()))
}

pub(super) fn seed(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    a.seed("seed")?;
    Ok(out("seed", a.get("seed").expect("checked above").clone()))
}
