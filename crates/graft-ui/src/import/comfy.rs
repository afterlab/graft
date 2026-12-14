//! Recognising ComfyUI files: a workflow (UI format: "nodes" and "links"; API format: an object of
//! nodes with "class_type" and "inputs") as a .json file, pasted text, or the "workflow" / "prompt"
//! text chunks of a ComfyUI PNG. Graft does not convert them here (workflow conversion is its own
//! importer); it says what the file is and which of its node types Graft has, so the drop or open is
//! never silent.

use serde_json::Value;
use std::collections::BTreeSet;

/// What a ComfyUI document holds: the format and the node class types in it.
#[derive(Clone, Debug, PartialEq)]
pub struct ComfyDoc {
    pub api_format: bool,
    pub nodes: usize,
    pub class_types: BTreeSet<String>,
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
    (!api.is_empty()).then(|| ComfyDoc {
        api_format: true,
        nodes: api.len(),
        class_types: api.into_iter().map(str::to_owned).collect(),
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

/// What to tell the user about a ComfyUI document named 'what' ("cat.png", "the clipboard"):
/// 'known(class_type)' says whether a Graft node declares that ComfyUI class type.
pub fn explain(what: &str, doc: &ComfyDoc, known: impl Fn(&str) -> bool) -> String {
    let format = if doc.api_format {
        "API format"
    } else {
        "workflow"
    };
    let nodes = if doc.nodes == 1 {
        "1 node".to_owned()
    } else {
        format!("{} nodes", doc.nodes)
    };
    // UI-only types (notes, reroutes, groups) are not counted either way.
    let counted: Vec<&String> = doc
        .class_types
        .iter()
        .filter(|t| {
            !matches!(
                t.as_str(),
                "Note" | "MarkdownNote" | "Reroute" | "PrimitiveNode"
            )
        })
        .collect();
    let missing: Vec<&str> = counted
        .iter()
        .filter(|t| !known(t))
        .map(|t| t.as_str())
        .collect();
    let have = counted.len() - missing.len();
    let mut msg = format!(
        "{what} holds a ComfyUI {format} ({nodes}). Graft does not convert ComfyUI workflows yet: build it with Graft nodes (the node search finds ComfyUI names such as KSampler). {have} of its {} node types have a Graft node",
        counted.len()
    );
    if missing.is_empty() {
        msg.push('.');
    } else {
        let shown: Vec<&str> = missing.iter().take(6).copied().collect();
        let more = missing.len().saturating_sub(shown.len());
        msg.push_str(&format!(
            "; not yet: {}{}.",
            shown.join(", "),
            if more > 0 {
                format!(" and {more} more")
            } else {
                String::new()
            }
        ));
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats() {
        let ui = r#"{"last_node_id": 9, "nodes": [{"id": 1, "type": "KSampler"}, {"id": 2, "type": "CheckpointLoaderSimple"}, {"id": 3, "type": "Note"}, {"id": 4, "type": "FancyCustomNode"}], "links": [], "version": 0.4}"#;
        let doc = recognise(ui).unwrap();
        assert_eq!((doc.api_format, doc.nodes), (false, 4));
        let msg = explain("x.json", &doc, |t| {
            t == "KSampler" || t == "CheckpointLoaderSimple"
        });
        assert!(
            msg.contains("2 of its 3 node types") && msg.ends_with("not yet: FancyCustomNode."),
            "{msg}"
        );
        let api = r#"{"3": {"class_type": "KSampler", "inputs": {"seed": 1}}, "4": {"class_type": "CheckpointLoaderSimple", "inputs": {}}}"#;
        assert_eq!(recognise(api).unwrap().nodes, 2);
        assert!(recognise(r#"{"format": "graft.graph", "nodes": {}, "links": []}"#).is_none());
        assert!(recognise(r#"{"a": 1}"#).is_none());
        assert!(recognise("not json").is_none());
    }
}
