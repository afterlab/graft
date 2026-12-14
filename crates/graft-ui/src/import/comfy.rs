//! Recognising ComfyUI files: a workflow (UI format: "nodes" and "links"; API format: an object of
//! nodes with "class_type" and "inputs") as a .json file, pasted text, or the "workflow" / "prompt"
//! text chunks of a ComfyUI PNG. `comfy_graph` converts what is recognised here.

use serde_json::Value;
use std::collections::BTreeSet;

/// What a ComfyUI document holds: the format, the node class types in it and the document itself.
#[derive(Clone, Debug, PartialEq)]
pub struct ComfyDoc {
    pub api_format: bool,
    pub nodes: usize,
    pub class_types: BTreeSet<String>,
    pub value: Value,
}

/// The ComfyUI document in 'text', if it is one (a Graft graph or any other JSON is not).
pub fn recognise(text: &str) -> Option<ComfyDoc> {
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    let obj = v.as_object()?;
    if obj.contains_key("format") {
        return None;
    }
    if let (Some(nodes), Some(_)) = (obj.get("nodes").and_then(Value::as_array), obj.get("links")) {
        let class_types = nodes
            .iter()
            .filter_map(|n| n.get("type")?.as_str().map(str::to_owned))
            .collect();
        return Some(ComfyDoc {
            api_format: false,
            nodes: nodes.len(),
            class_types,
            value: v.clone(),
        });
    }
    let api: Vec<&str> = obj
        .values()
        .map(|n| {
            n.get("class_type")
                .and_then(Value::as_str)
                .filter(|_| n.get("inputs").is_some_and(Value::is_object))
        })
        .collect::<Option<_>>()?;
    if api.is_empty() {
        return None;
    }
    let (nodes, class_types) = (api.len(), api.into_iter().map(str::to_owned).collect());
    Some(ComfyDoc {
        api_format: true,
        nodes,
        class_types,
        value: v,
    })
}

/// The ComfyUI document of a file's text (a .json), read only when it is small enough.
pub fn recognise_file(path: &std::path::Path) -> Option<ComfyDoc> {
    const MAX: u64 = 32 << 20;
    if std::fs::metadata(path).ok()?.len() > MAX {
        return None;
    }
    recognise(&std::fs::read_to_string(path).ok()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        let ui = r#"{"last_node_id": 9, "nodes": [{"id": 1, "type": "KSampler"}, {"id": 2, "type": "CheckpointLoaderSimple"}, {"id": 3, "type": "Note"}, {"id": 4, "type": "FancyCustomNode"}], "links": [], "version": 0.4}"#;
        let doc = recognise(ui).unwrap();
        assert_eq!(
            (doc.api_format, doc.nodes, doc.class_types.len()),
            (false, 4, 4)
        );
        let api = r#"{"3": {"class_type": "KSampler", "inputs": {"seed": 1}}, "4": {"class_type": "CheckpointLoaderSimple", "inputs": {}}}"#;
        assert_eq!(recognise(api).unwrap().nodes, 2);
        assert!(recognise(r#"{"format": "graft.graph", "nodes": {}, "links": []}"#).is_none());
        assert!(recognise(r#"{"a": 1}"#).is_none());
        assert!(recognise("not json").is_none());
    }
}
