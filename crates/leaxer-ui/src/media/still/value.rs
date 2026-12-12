//! Value summaries (contract §5.3, `application/vnd.leaxer.value+json`): the type, the one-line
//! summary, the value when it is constant-capable, and the `ValueMeta` as a key / value table.

use std::{fs::File, io::Read, path::Path};

use serde_json::Value;

const MAX_READ: u64 = 1 << 20;
/// Items of a list or object value shown.
pub const VALUE_ROWS: usize = 8;
/// Meta rows shown.
pub const META_ROWS: usize = 16;
/// A displayed value or meta cell is cut at this many characters.
const MAX_CELL_CHARS: usize = 160;
/// A scalar string is shown up to this many characters.
const MAX_SCALAR_CHARS: usize = 600;
const FORMAT: &str = "leaxer.value";

#[derive(Clone, Debug, Default)]
pub struct ValueData {
    pub ty: String,
    pub summary: String,
    /// A string, number or boolean value.
    pub scalar: Option<String>,
    /// Items of a list, or members of an object: (label, text).
    pub items: Vec<(String, String)>,
    pub items_more: usize,
    pub meta: Vec<(String, String)>,
    pub meta_more: usize,
    /// The producer cut the value (`truncated: true`).
    pub truncated: bool,
}

impl ValueData {
    /// Lines the value block needs (a scalar wraps at about this many characters per line).
    pub fn value_lines(&self) -> usize {
        match &self.scalar {
            Some(s) => s.lines().count().clamp(1, 4),
            None => self.items.len() + usize::from(self.items_more > 0),
        }
    }
}

fn cell(v: &Value) -> String {
    let text = match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let one_line = text.replace('\n', " ");
    if one_line.chars().count() > MAX_CELL_CHARS {
        let cut: String = one_line.chars().take(MAX_CELL_CHARS).collect();
        format!("{cut}\u{2026}")
    } else {
        one_line
    }
}

/// Flatten `v` into dotted keys; short scalar arrays stay on one line.
fn flatten(prefix: &str, v: &Value, out: &mut Vec<(String, String)>) {
    match v {
        Value::Object(map) => {
            for (k, child) in map {
                let key = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten(&key, child, out);
            }
        }
        Value::Array(items) if items.iter().any(|i| i.is_object()) => {
            for (i, child) in items.iter().enumerate() {
                flatten(&format!("{prefix}.{i}"), child, out);
            }
        }
        Value::Array(items) => {
            let joined = items.iter().map(cell).collect::<Vec<_>>().join(", ");
            out.push((
                prefix.to_owned(),
                cell(&Value::String(format!("[{joined}]"))),
            ));
        }
        Value::Null => {}
        other => out.push((prefix.to_owned(), cell(other))),
    }
}

pub fn parse(doc: &Value) -> Result<ValueData, String> {
    if doc.get("format").and_then(Value::as_str) != Some(FORMAT) {
        return Err("not a value summary (format is not leaxer.value)".into());
    }
    let text = |key| {
        doc.get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    let mut data = ValueData {
        ty: text("type"),
        summary: text("summary"),
        truncated: doc
            .get("truncated")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        ..ValueData::default()
    };
    match doc.get("value") {
        Some(Value::Array(items)) => {
            data.items = items
                .iter()
                .take(VALUE_ROWS)
                .enumerate()
                .map(|(i, v)| (i.to_string(), cell(v)))
                .collect();
            data.items_more = items.len().saturating_sub(VALUE_ROWS);
        }
        Some(Value::Object(map)) => {
            data.items = map
                .iter()
                .take(VALUE_ROWS)
                .map(|(k, v)| (k.clone(), cell(v)))
                .collect();
            data.items_more = map.len().saturating_sub(VALUE_ROWS);
        }
        Some(Value::String(s)) => data.scalar = Some(s.chars().take(MAX_SCALAR_CHARS).collect()),
        Some(Value::Null) | None => {}
        Some(other) => data.scalar = Some(other.to_string()),
    }
    if let Some(meta) = doc.get("meta").filter(|m| !m.is_null()) {
        let mut rows = Vec::new();
        flatten("", meta, &mut rows);
        data.meta_more = rows.len().saturating_sub(META_ROWS);
        rows.truncate(META_ROWS);
        data.meta = rows;
    }
    Ok(data)
}

pub fn load(path: &Path) -> Result<ValueData, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    file.take(MAX_READ)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    let doc: Value = serde_json::from_slice(&buf).map_err(|e| format!("not valid JSON: {e}"))?;
    parse(&doc)
}
