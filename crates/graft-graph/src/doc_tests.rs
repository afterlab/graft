//! A document saved by a newer Graft opens and saves here without losing what this build does not know.

use crate::*;
use graft_types::*;
use serde_json::{Value, json};
use std::sync::Arc;

struct NoSpecs;

impl SpecSource for NoSpecs {
    fn spec(&self, _: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        None
    }
    fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
        None
    }
}

/// Every struct of the format, each with a field of its own that no build knows.
fn newer() -> Value {
    let more = |v: Value, name: &str| {
        let mut v = v;
        v[format!("x_{name}")] = json!({"of": name, "n": [1, 2.5, null]});
        v
    };
    let node = |name| more(json!({"type": "acme.demo@1.0/Blur", "inputs": {}}), name);
    let layout = |name| {
        more(
            json!({
                "nodes": {"n_a": more(json!({"pos": [1.0, 2.0]}), "node_layout")},
                "frames": {"f_one": more(json!({"rect": [0.0, 0.0, 9.0, 9.0], "title": "F", "color": "label1"}), "frame")},
                "notes": {"sn_one": more(json!({"rect": [0.0, 0.0, 9.0, 9.0], "text": "N", "color": "label1"}), "note")},
                "viewport": more(json!({"center": [0.0, 0.0], "zoom": 1.0}), "viewport")
            }),
            name,
        )
    };
    more(
        json!({
            "format": "graft.graph", "version": 1, "id": "d",
            "meta": more(json!({"title": "T", "recipe": more(json!({"slug": "s", "description": "", "publish": true}), "recipe")}), "meta"),
            "requires": more(json!({"plugins": {
                "acme.demo": more(json!({"source": "builtin", "version": "0.2.0"}), "pin"), "acme.more": "^0.1"}}), "requires"),
            "nodes": {"n_a": node("node")},
            "subgraphs": {"sg_one": more(json!({
                "title": "One", "nodes": {"n_a": node("inner_node")},
                "inputs": [more(json!({"name": "in", "type": "Int"}), "port")],
                "outputs": [more(json!({"name": "out", "type": "Int"}), "output")]}), "subgraph")},
            "interface": more(json!({
                "inputs": [more(json!({"name": "a", "type": "Int", "bind": []}), "field")],
                "outputs": [more(json!({"name": "b", "from": "n_a:image"}), "field_output")]}), "interface"),
            "banks": {"one": more(json!({"entries": ["x"]}), "bank"), "two": more(json!({"name": "two.txt"}), "bank_file")},
            "layout": {"root": layout("root_layout"), "sg_one": layout("layout")}
        }),
        "document",
    )
}

fn saved(doc: &GraphDoc) -> Value {
    serde_json::from_str(&doc.to_json_pretty()).expect("json")
}

#[test]
fn unknown_fields_survive_a_load_and_save_at_every_level() {
    let doc = GraphDoc::load(&newer().to_string()).expect("opens");
    assert_eq!(saved(&doc), newer());
}

/// An edit that replaces a frame, a note, a layout, the view, the recipe or a subgraph's sockets says nothing about
/// their unknown fields; undoing it, or deleting a subgraph and undoing that, brings all of them back.
#[test]
fn unknown_fields_survive_edits_and_undo() {
    let doc = GraphDoc::load(&newer().to_string()).expect("opens");
    let (mut session, _) = Session::new(doc, Arc::new(NoSpecs), Arc::new(sources::NoModels));
    let edit = |ops: Value, session: &mut Session| {
        let ops = serde_json::from_value(ops).expect("ops");
        let tx = Transaction {
            ops,
            label: None,
            coalesce: None,
        };
        session.apply(tx, Origin::Ui, None).expect("applied");
    };
    let ops = json!([
        {"op": "update_frame", "scope": "root", "id": "f_one", "frame": {"rect": [5.0, 0.0, 9.0, 9.0], "title": "G", "color": "label2"}},
        {"op": "update_note", "scope": "root", "id": "sn_one", "note": {"rect": [5.0, 0.0, 9.0, 9.0], "text": "M", "color": "label2"}},
        {"op": "set_node_layout", "scope": "root", "id": "n_a", "layout": {"pos": [5.0, 2.0]}},
        {"op": "set_subgraph_interface", "id": "sg_one", "inputs": [{"name": "first", "type": "Int"}],
         "outputs": [{"name": "out", "type": "Float"}], "renamed_inputs": {"in": "first"}}
    ]);
    edit(ops, &mut session);
    let mut wanted = newer();
    let root = &mut wanted["layout"]["root"];
    root["frames"]["f_one"]["rect"][0] = json!(5.0);
    root["frames"]["f_one"]["title"] = json!("G");
    root["frames"]["f_one"]["color"] = json!("label2");
    root["notes"]["sn_one"]["rect"][0] = json!(5.0);
    root["notes"]["sn_one"]["text"] = json!("M");
    root["notes"]["sn_one"]["color"] = json!("label2");
    root["nodes"]["n_a"]["pos"][0] = json!(5.0);
    let sg = &mut wanted["subgraphs"]["sg_one"];
    sg["inputs"][0]["name"] = json!("first");
    sg["outputs"][0]["type"] = json!("Float");
    assert_eq!(saved(&session.snapshot()), wanted);
    session.undo(Origin::Ui).expect("undone");
    assert_eq!(saved(&session.snapshot()), newer());
    session.redo(Origin::Ui).expect("redone");
    assert_eq!(saved(&session.snapshot()), wanted);
    session.undo(Origin::Ui).expect("undone");
    edit(
        json!([{"op": "remove_subgraph", "id": "sg_one"}]),
        &mut session,
    );
    session.undo(Origin::Ui).expect("undone");
    assert_eq!(saved(&session.snapshot()), newer());
    let view = json!([{"op": "set_viewport", "scope": "root", "viewport": {"center": [1.0, 0.0], "zoom": 2.0}}]);
    edit(view, &mut session);
    let mut wanted = newer();
    wanted["layout"]["root"]["viewport"]["center"][0] = json!(1.0);
    wanted["layout"]["root"]["viewport"]["zoom"] = json!(2.0);
    assert_eq!(saved(&session.snapshot()), wanted);
}

/// The version is read before the rest, so a newer document says that and not which field did not parse.
#[test]
fn a_newer_version_is_refused_as_that() {
    let mut doc = newer();
    doc["version"] = json!(2);
    doc["nodes"] = json!(["another shape"]);
    let said = GraphDoc::load(&doc.to_string()).unwrap_err().to_string();
    assert_eq!(
        said,
        "graph format version 2 is newer than this build supports (1)"
    );
    doc["format"] = json!("other");
    let said = GraphDoc::load(&doc.to_string()).unwrap_err().to_string();
    assert!(said.starts_with("not a Graft graph"), "{said}");
}
