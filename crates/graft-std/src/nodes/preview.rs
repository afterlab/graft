//! PreviewText and PreviewAny (`docs/contracts/std-nodes.md`): output nodes that write a session-temp
//! file, so a graph of primitives previews its values without starting Python. PreviewAny describes a
//! worker value from its `ValueMeta`; the value itself never comes to the host.

use super::*;
use crate::args::out;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// Longest `value` written into a summary; longer values are cut (`truncated: true`).
const VALUE_LIMIT: usize = 64 * 1024;
const SUMMARY_ITEMS: usize = 8;

fn invalid(msg: impl Into<String>) -> NodeError {
    NodeError::Invalid(msg.into())
}

/// Writes `bytes` to `<temp>/<kind>-<content hash>.<ext>` (the job's preview folder) and returns it as a `File`.
fn write_preview(
    ctx: &RustCtx<'_>,
    kind: &str,
    ext: &str,
    bytes: &[u8],
) -> Result<RValue, NodeError> {
    let dir: PathBuf = ctx
        .temp_dir
        .ok_or_else(|| invalid("previews need a session folder"))?
        .to_path_buf();
    std::fs::create_dir_all(&dir)?;
    let sha = format!("{:x}", Sha256::digest(bytes));
    let path = dir.join(format!("{kind}-{}.{ext}", &sha[..16]));
    if !path.is_file() {
        graft_types::fs_util::write_atomic(&path, bytes)?;
    }
    Ok(RValue::Const(ConstValue::File(FileRef {
        path: path.to_string_lossy().into_owned(),
        sha256: Some(Sha256Id::new(sha)),
    })))
}

type Sha256Id = graft_types::Sha256;

pub(super) fn preview_text(ctx: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let text = a.opt_string("text")?.unwrap_or("");
    Ok(out(
        "file",
        write_preview(ctx, "text", "txt", text.as_bytes())?,
    ))
}

pub(super) fn preview_any(ctx: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let summary = match a.get("value") {
        Some(v) => describe(ctx, v),
        None => Described {
            ty: "Null".into(),
            summary: "nothing".into(),
            value: Some(Value::Null),
            meta: Value::Null,
            truncated: false,
        },
    };
    let doc = json!({
        "format": "graft.value", "version": 1, "type": summary.ty, "summary": summary.summary,
        "value": summary.value, "meta": summary.meta, "truncated": summary.truncated,
    });
    let bytes = serde_json::to_vec_pretty(&doc).map_err(|e| invalid(e.to_string()))?;
    Ok(out("file", write_preview(ctx, "value", "json", &bytes)?))
}

struct Described {
    ty: String,
    summary: String,
    value: Option<Value>,
    meta: Value,
    truncated: bool,
}

fn const_type(c: &ConstValue) -> String {
    match c {
        ConstValue::Null => "Null".into(),
        ConstValue::Bool(_) => "Bool".into(),
        ConstValue::Int(_) => "Int".into(),
        ConstValue::Float(_) => "Float".into(),
        ConstValue::String(_) => "String".into(),
        ConstValue::Seed(_) => "Seed".into(),
        ConstValue::ModelFile(m) => m.port_type().to_string(),
        ConstValue::File(_) => "File".into(),
        ConstValue::List(items) => {
            format!("List<{}>", items.first().map_or("T".into(), const_type))
        }
    }
}

fn type_of(v: &RValue) -> String {
    match v {
        RValue::Const(c) => const_type(c),
        RValue::Handle { ty, .. } => ty.to_string(),
        RValue::List(items) => format!("List<{}>", items.first().map_or("T".into(), type_of)),
    }
}

/// One line for a value: the scalar itself, a string's start, a list's first items, a worker value's
/// metadata.
fn short(ctx: &RustCtx<'_>, v: &RValue) -> String {
    match v {
        RValue::Const(ConstValue::String(s)) => {
            let head: String = s.chars().take(80).collect();
            if head.len() < s.len() {
                format!("{head:?}…")
            } else {
                format!("{head:?}")
            }
        }
        RValue::Const(ConstValue::ModelFile(m)) => m.name.clone(),
        RValue::Const(ConstValue::File(f)) => f
            .path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or_default()
            .to_owned(),
        RValue::Const(c) => serde_json::to_string(c).unwrap_or_default(),
        RValue::Handle { id, ty } => match ctx.describe.and_then(|d| d(*id)) {
            Some(meta) => format!("{ty} {}", serde_json::to_string(&meta).unwrap_or_default()),
            None => ty.to_string(),
        },
        RValue::List(items) => format!("[{} items]", items.len()),
    }
}

fn describe(ctx: &RustCtx<'_>, v: &RValue) -> Described {
    let ty = type_of(v);
    let (summary, meta) = match v {
        RValue::List(items) => {
            let shown: Vec<String> = items
                .iter()
                .take(SUMMARY_ITEMS)
                .map(|i| short(ctx, i))
                .collect();
            let more = if items.len() > SUMMARY_ITEMS {
                ", …"
            } else {
                ""
            };
            let metas: Vec<Value> = items.iter().filter_map(|i| handle_meta(ctx, i)).collect();
            (
                format!("{ty} ({} items): {}{more}", items.len(), shown.join(", ")),
                if metas.is_empty() {
                    Value::Null
                } else {
                    Value::Array(metas)
                },
            )
        }
        RValue::Handle { .. } => (short(ctx, v), handle_meta(ctx, v).unwrap_or(Value::Null)),
        RValue::Const(ConstValue::String(s)) => (
            format!("String ({} chars): {}", s.chars().count(), short(ctx, v)),
            Value::Null,
        ),
        RValue::Const(_) => (format!("{ty}: {}", short(ctx, v)), Value::Null),
    };
    let (value, truncated) = match v.to_const() {
        Some(c) => bounded(&c),
        None => (None, false),
    };
    Described {
        ty,
        summary,
        value,
        meta,
        truncated,
    }
}

fn handle_meta(ctx: &RustCtx<'_>, v: &RValue) -> Option<Value> {
    let RValue::Handle { id, .. } = v else {
        return None;
    };
    ctx.describe.and_then(|d| d(*id))
}

/// The constant as JSON, cut to [`VALUE_LIMIT`] bytes: a list keeps its first items, a string its start.
fn bounded(c: &ConstValue) -> (Option<Value>, bool) {
    let full = serde_json::to_value(c).unwrap_or(Value::Null);
    if full.to_string().len() <= VALUE_LIMIT {
        return (Some(full), false);
    }
    match full {
        Value::Array(items) => {
            let (mut kept, mut size) = (Vec::new(), 2);
            for item in items {
                size += item.to_string().len() + 1;
                if size > VALUE_LIMIT {
                    break;
                }
                kept.push(item);
            }
            (Some(Value::Array(kept)), true)
        }
        Value::String(s) => {
            let cut: String = s
                .chars()
                .scan(0, |n, ch| {
                    *n += ch.len_utf8();
                    (*n <= VALUE_LIMIT - 2).then_some(ch)
                })
                .collect();
            (Some(Value::String(cut)), true)
        }
        _ => (None, true),
    }
}
