//! RandomChoice.

use super::*;
use crate::args::{out, text};
use crate::banks::parse_bank;
use crate::rng::{below, stream};

fn invalid(msg: String) -> NodeError {
    NodeError::Invalid(msg)
}

/// `count` entries of `bank` (parsed with the bank syntax) followed by `bank_file`, one stream per node.
pub(super) fn random_choice(ctx: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let mut entries = a.opt_string("bank")?.map(parse_bank).unwrap_or_default();
    match a.opt_file("bank_file")? {
        Some(f) => entries.extend(ctx.banks.file_entries(f)?.iter().cloned()),
        None if a.get("bank").is_none() => return Err(invalid("set bank or bank_file".into())),
        None => {}
    }
    let count = usize::try_from(a.int("count")?)
        .map_err(|_| invalid("count must not be negative".into()))?;
    let unique = a.bool("unique")?;
    if entries.is_empty() {
        return Err(invalid("the bank has no entries".into()));
    }
    if unique && count > entries.len() {
        return Err(invalid(format!(
            "count is {count} but the bank has {} entries and unique is set",
            entries.len()
        )));
    }
    let mut rng = stream("choice", a.seed("seed")?, ctx.node_path, 0);
    let mut chosen = Vec::with_capacity(count);
    let mut pool = entries;
    for _ in 0..count {
        let at = below(&mut rng, pool.len());
        chosen.push(if unique {
            pool.remove(at)
        } else {
            pool[at].clone()
        });
    }
    let first = chosen
        .first()
        .cloned()
        .ok_or_else(|| invalid("count must be at least 1".into()))?;
    let mut outputs = out("choice", text(first));
    outputs.extend(out(
        "choices",
        RValue::List(chosen.into_iter().map(text).collect()),
    ));
    Ok(outputs)
}
