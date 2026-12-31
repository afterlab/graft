//! The short way of an edit in a text says what the long way says.

use super::*;
use crate::validate;
use serde_json::{Value, json};
use std::sync::Arc;

struct Specs;
impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin { name, .. } = ty else {
            return None;
        };
        let text = json!({"name": "text", "ty": "String", "widget": {"prompt": {}}});
        let (inputs, outputs) = match name.as_str() {
            "Encode" => (
                json!([text, {"name": "image", "ty": "Image"}, {"name": "size", "ty": "Int"}]),
                json!([{"name": "out", "ty": "String"}]),
            ),
            _ => (json!([{"name": "in", "ty": "String"}]), json!([])),
        };
        let spec = json!({"id": name, "version": "1.0", "title": name, "category": "x", "implementations": [],
            "inputs": inputs, "outputs": outputs, "names_in": ["text"],
            "references": {"shape": "slots", "picture": ["image"]}});
        Some(Arc::new(serde_json::from_value(spec).unwrap()))
    }
    fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
        None
    }
}

fn doc() -> GraphDoc {
    let encode =
        |text: &str| json!({"type": "x.y@1.0/Encode", "inputs": {"text": {"value": text}}});
    let nodes = json!({"a": encode("a pier"), "b": encode("@mira waits"), "empty": {"type": "x.y@1.0/Encode"},
        "c": {"type": "x.y@1.0/Show", "inputs": {"in": {"from": "a:out"}}}});
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes});
    GraphDoc::load(&doc.to_string()).unwrap()
}

fn mira() -> Value {
    json!({"id": format!("as_{:032x}", 1), "version": 1, "kind": "character",
        "files": [{"label": "face", "kind": "picture", "sha256": "f".repeat(64)}]})
}

fn set(node: &str, port: &str, value: Value) -> Value {
    json!({"op": "set_input", "scope": "root", "to": format!("{node}:{port}"), "value": value})
}

fn run(ops: Vec<Value>) -> (Session, GraphDoc, Applied) {
    let mut session = Session::new(doc(), Arc::new(Specs), Arc::new(NoModels)).0;
    let before = (*session.snapshot()).clone();
    let ops: Vec<EditOp> = ops
        .into_iter()
        .map(|op| serde_json::from_value(op).unwrap())
        .collect();
    let tx = Transaction {
        ops,
        ..Default::default()
    };
    let applied = session.apply(tx, Origin::Ui, None).unwrap();
    (session, before, applied)
}

#[test]
fn it_says_what_the_whole_workflow_says() {
    let bind = json!({"op": "bind_asset", "name": "mira", "id": format!("as_{:032x}", 1), "version": 1, "asset": mira()});
    let edits = [
        vec![set("a", "text", json!("a pier at night"))],
        vec![set("a", "text", json!(""))],
        vec![set("empty", "text", json!("r"))],
        vec![set("a", "text", json!("@mira on a pier")), bind],
    ];
    for ops in edits {
        let (session, before, applied) = run(ops.clone());
        let after = session.snapshot();
        let words = session
            .words_changed(&before)
            .unwrap_or_else(|| panic!("the short way: {ops:?}"));
        let changes = changes::diff(&before, &after, &Specs, &NoModels);
        assert_eq!(applied.changes, changes, "{ops:?}");
        let old = validate::validate(&before, &Specs, &NoModels).0;
        let new = validate::validate(&after, &Specs, &NoModels).0;
        let news: Vec<_> = new
            .iter()
            .filter(|d| d.severity >= Severity::Warning && !old.contains(d))
            .cloned()
            .collect();
        assert_eq!(applied.diagnostics, news, "{ops:?}");
        // What the window keeps: the old problems with those of these nodes exchanged.
        let mut kept: Vec<_> = old
            .into_iter()
            .filter(|d| !words.was.contains(d))
            .chain(words.is)
            .collect();
        let mut all = new;
        let key = |d: &Diagnostic| format!("{d:?}");
        kept.sort_by_key(key);
        all.sort_by_key(key);
        assert_eq!(kept, all, "{ops:?}");
    }
}

#[test]
fn other_edits_take_the_long_way() {
    let link = json!({"op": "connect", "scope": "root", "from": "a:out", "to": "b:text"});
    let edits = [
        vec![set("a", "size", json!(4))],
        vec![set("a", "text", json!("x")), set("b", "text", json!("y"))],
        vec![set("a", "text", json!("x")), set("a", "size", json!(4))],
        vec![link],
    ];
    for ops in edits {
        let (session, before, _) = run(ops.clone());
        assert_eq!(session.words_changed(&before), None, "{ops:?}");
    }
}
