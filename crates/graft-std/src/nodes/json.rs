//! JSON value: one value out of JSON text by a dotted path (`data.0.url`).

use super::*;
use crate::args::{out, text};
use serde_json::Value;

/// The value at `path` (keys and list positions joined by dots; empty: the whole document).
pub fn lookup<'a>(doc: &'a Value, path: &str) -> Option<&'a Value> {
    let path = path.trim();
    if path.is_empty() {
        return Some(doc);
    }
    path.split('.').try_fold(doc, |v, seg| match v {
        Value::Object(m) => m.get(seg),
        Value::Array(items) => seg.parse::<usize>().ok().and_then(|i| items.get(i)),
        _ => None,
    })
}

/// Text as it is; anything else as compact JSON.
pub fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

pub(super) fn json_value(_: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let source = a.opt_string("text")?.unwrap_or("");
    let doc: Value = serde_json::from_str(source)
        .map_err(|e| NodeError::Invalid(format!("the text is not JSON: {e}")))?;
    let found = lookup(&doc, a.opt_string("path")?.unwrap_or(""));
    let mut outs = out("text", text(found.map(as_text).unwrap_or_default()));
    outs.insert(
        PortName::new("found"),
        RValue::Const(ConstValue::Bool(found.is_some())),
    );
    Ok(outs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn paths_reach_keys_and_list_items() {
        let doc =
            json!({"data": [{"url": "https://x/1.png", "n": 2}], "ok": true, "deviationId": "d1"});
        assert_eq!(
            lookup(&doc, "data.0.url").map(as_text).as_deref(),
            Some("https://x/1.png")
        );
        assert_eq!(lookup(&doc, "data.0.n").map(as_text).as_deref(), Some("2"));
        assert_eq!(lookup(&doc, "ok").map(as_text).as_deref(), Some("true"));
        // Objects come out as JSON (key order follows serde_json's features, so compare values).
        let item: serde_json::Value =
            serde_json::from_str(&lookup(&doc, "data.0").map(as_text).unwrap()).unwrap();
        assert_eq!(item, json!({"url": "https://x/1.png", "n": 2}));
        assert_eq!(
            lookup(&doc, "deviationId").map(as_text).as_deref(),
            Some("d1")
        );
        assert!(lookup(&doc, "data.1.url").is_none());
        assert!(lookup(&doc, "data.x").is_none());
        assert!(lookup(&doc, "missing").is_none());
        assert_eq!(lookup(&doc, ""), Some(&doc));
    }
}
