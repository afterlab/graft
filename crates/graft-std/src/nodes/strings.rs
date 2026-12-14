//! String and path nodes: StringReplace, RegexMatch, RegexExtract, Trim, Split, Join, Case, PathJoin,
//! PathStem, PathParent, PathExtension.

use super::*;
use crate::args::{out, text};
use regex::{Regex, RegexBuilder};

fn invalid(msg: String) -> NodeError {
    NodeError::Invalid(msg)
}

fn bool_value(b: bool) -> RValue {
    RValue::Const(ConstValue::Bool(b))
}

fn pattern(a: &Args<'_>) -> Result<Regex, NodeError> {
    let source = a.string("pattern")?;
    if source.is_empty() {
        return Err(invalid("pattern is empty".into()));
    }
    RegexBuilder::new(source)
        .case_insensitive(a.get("ignore_case").is_some() && a.bool("ignore_case")?)
        .build()
        .map_err(|e| invalid(format!("pattern is not a valid regular expression: {e}")))
}

pub(super) fn replace(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let (input, with) = (a.string("text")?, a.string("replacement")?);
    let count = a.int("count")?;
    let count =
        usize::try_from(count).map_err(|_| invalid(format!("count {count} is negative")))?;
    let result = if a.bool("regex")? {
        pattern(a)?.replacen(input, count, with).into_owned()
    } else {
        let find = a.string("pattern")?;
        if find.is_empty() {
            return Err(invalid("pattern is empty".into()));
        }
        if a.get("ignore_case").is_some() && a.bool("ignore_case")? {
            RegexBuilder::new(&regex::escape(find))
                .case_insensitive(true)
                .build()
                .map_err(|e| invalid(e.to_string()))?
                .replacen(input, count, regex::NoExpand(with))
                .into_owned()
        } else {
            input.replacen(find, with, if count == 0 { usize::MAX } else { count })
        }
    };
    Ok(out("text", text(result)))
}

/// Group 0 is the whole match, then the capture groups; a group that did not take part is empty.
pub(super) fn regex_match(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let caps = pattern(a)?.captures(a.string("text")?).map(|c| {
        c.iter()
            .map(|m| text(m.map_or("", |m| m.as_str())))
            .collect::<Vec<_>>()
    });
    let mut outputs = out("matched", bool_value(caps.is_some()));
    outputs.extend(out("groups", RValue::List(caps.unwrap_or_default())));
    Ok(outputs)
}

pub(super) fn regex_extract(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let re = pattern(a)?;
    let group = a.int("group")?;
    let group =
        usize::try_from(group).map_err(|_| invalid(format!("group {group} is negative")))?;
    if group >= re.captures_len() {
        return Err(invalid(format!(
            "group {group} does not exist: the pattern has {} capture groups",
            re.captures_len() - 1
        )));
    }
    let found: Vec<String> = re
        .captures_iter(a.string("text")?)
        .filter_map(|c| c.get(group).map(|m| m.as_str().to_owned()))
        .collect();
    let mut outputs = out("first", text(found.first().cloned().unwrap_or_default()));
    outputs.extend(out("found", bool_value(!found.is_empty())));
    outputs.extend(out(
        "matches",
        RValue::List(found.into_iter().map(text).collect()),
    ));
    Ok(outputs)
}

pub(super) fn trim(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let s = a.string("text")?;
    let chars = a.opt_string("chars")?.filter(|c| !c.is_empty());
    let drop = |c: char| chars.map_or_else(|| c.is_whitespace(), |set| set.contains(c));
    let r = match a.string("mode")? {
        "both" => s.trim_matches(drop),
        "start" => s.trim_start_matches(drop),
        "end" => s.trim_end_matches(drop),
        other => return Err(invalid(format!("unknown trim mode {other}"))),
    };
    Ok(out("text", text(r)))
}

pub(super) fn split(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let (s, sep) = (a.string("text")?, a.string("separator")?);
    if sep.is_empty() {
        return Err(invalid("separator is empty".into()));
    }
    let (trim, skip) = (a.bool("trim")?, a.bool("skip_empty")?);
    let parts = s
        .split(sep)
        .map(|p| if trim { p.trim() } else { p })
        .filter(|p| !(skip && p.is_empty()))
        .map(text)
        .collect();
    Ok(out("list", RValue::List(parts)))
}

pub(super) fn join(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let items = a.list("list")?;
    let parts = items
        .iter()
        .enumerate()
        .map(|(i, v)| match v {
            RValue::Const(ConstValue::String(s)) => Ok(s.as_str()),
            _ => Err(invalid(format!("list item {i} is not a String"))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(out("text", text(parts.join(a.string("separator")?))))
}

fn title(s: &str) -> String {
    let mut start = true;
    s.chars()
        .flat_map(|c| {
            let up = start && c.is_alphanumeric();
            start = c.is_whitespace();
            if up {
                c.to_uppercase().collect::<Vec<_>>()
            } else {
                c.to_lowercase().collect()
            }
        })
        .collect()
}

fn sentence(s: &str) -> String {
    let mut start = true;
    s.chars()
        .flat_map(|c| {
            let up = start && c.is_alphabetic();
            if up || c.is_alphabetic() {
                start = false;
            } else if matches!(c, '.' | '!' | '?' | '\n') {
                start = true;
            }
            if up {
                c.to_uppercase().collect::<Vec<_>>()
            } else {
                c.to_lowercase().collect()
            }
        })
        .collect()
}

pub(super) fn case(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let s = a.string("text")?;
    let r = match a.string("mode")? {
        "lower" => s.to_lowercase(),
        "upper" => s.to_uppercase(),
        "title" => title(s),
        "sentence" => sentence(s),
        other => return Err(invalid(format!("unknown case mode {other}"))),
    };
    Ok(out("text", text(r)))
}

/// Paths are plain text with `/` or `\` as separators, so a graph gives the same result on every system.
fn slashed(p: &str) -> String {
    p.replace('\\', "/")
}

pub(super) fn path_join(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let mut joined = String::new();
    for part in a.variadic_strings("parts")? {
        let part = slashed(part);
        if part.is_empty() {
            continue;
        }
        let absolute = part.starts_with('/') || part.as_bytes().get(1) == Some(&b':');
        if joined.is_empty() || absolute {
            joined = part;
        } else {
            if !joined.ends_with('/') {
                joined.push('/');
            }
            joined.push_str(&part);
        }
    }
    Ok(out("path", text(joined)))
}

fn path_part(
    a: &Args<'_>,
    get: fn(&std::path::Path) -> Option<String>,
) -> Result<Outputs, NodeError> {
    let p = slashed(a.string("path")?);
    Ok(out(
        "text",
        text(get(std::path::Path::new(&p)).unwrap_or_default()),
    ))
}

pub(super) fn path_stem(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    path_part(a, |p| {
        p.file_stem().map(|s| s.to_string_lossy().into_owned())
    })
}

pub(super) fn path_parent(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    path_part(a, |p| p.parent().map(|s| s.to_string_lossy().into_owned()))
}

pub(super) fn path_extension(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    path_part(a, |p| {
        p.extension().map(|s| s.to_string_lossy().into_owned())
    })
}

pub(super) fn path_name(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    path_part(a, |p| {
        p.file_name().map(|s| s.to_string_lossy().into_owned())
    })
}
