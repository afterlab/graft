//! StringTemplate, StringConcat, Wildcard.

use super::*;
use crate::args::{out, text};
use crate::wildcard::expand_wildcards;

fn invalid(msg: String) -> NodeError {
    NodeError::Invalid(msg)
}

pub(super) fn concat(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    Ok(out(
        "text",
        text(
            a.variadic_strings("parts")?
                .join(a.opt_string("separator")?.unwrap_or("")),
        ),
    ))
}

/// `{0}` is `values.0`; a name from `names` (comma separated, position = value index) works too.
pub(super) fn template(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let names: Vec<&str> = a
        .opt_string("names")?
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .collect();
    let values: BTreeMap<u32, &str> = a
        .variadic("values")
        .into_iter()
        .map(|(i, v)| match v {
            RValue::Const(ConstValue::String(s)) => Ok((i, s.as_str())),
            _ => Err(invalid(format!("Value {i} of the template must be text"))),
        })
        .collect::<Result<_, _>>()?;
    let template = a.string("template")?;
    let mut out_text = String::new();
    let mut chars = template.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        match c {
            '{' if chars.peek().is_some_and(|(_, n)| *n == '{') => {
                chars.next();
                out_text.push('{');
            }
            '}' if chars.peek().is_some_and(|(_, n)| *n == '}') => {
                chars.next();
                out_text.push('}');
            }
            '{' => {
                let end = template[at..]
                    .find('}')
                    .ok_or_else(|| invalid("the template has a { with no closing }".into()))?
                    + at;
                let key = template[at + 1..end].trim();
                let index = key.parse::<u32>().ok().or_else(|| {
                    names
                        .iter()
                        .position(|n| !n.is_empty() && *n == key)
                        .map(|p| p as u32)
                });
                let index = index.ok_or_else(|| invalid(format!("the template names {{{key}}}, which is neither an index nor one of the names")))?;
                let value = values.get(&index).ok_or_else(|| {
                    invalid(match key.parse::<u32>() {
                        Ok(_) => format!("the template uses {{{key}}}, but that value is empty"),
                        Err(_) => format!(
                            "the template uses {{{key}}}, but that value (number {index}) is empty"
                        ),
                    })
                })?;
                out_text.push_str(value);
                while chars.next_if(|(i, _)| *i <= end).is_some() {}
            }
            '}' => {
                return Err(invalid(
                    "the template has a } with no opening { (write }} for a brace)".into(),
                ));
            }
            c => out_text.push(c),
        }
    }
    Ok(out("text", text(out_text)))
}

pub(super) fn wildcard(ctx: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let banks = |name: &str| ctx.banks.lookup(name);
    Ok(out(
        "text",
        text(expand_wildcards(
            a.string("text")?,
            a.seed("seed")?,
            ctx.node_path,
            &banks,
        )?),
    ))
}
