//! `copy_subgraph` and `change_sockets`: what each does, its undo and redo, and taking it back after other edits.

use super::tests::{Desk, join, me, see, text, transaction};
use super::*;
use crate::EngineApi;
use graft_graph::GraphDoc;
use serde_json::{Value, json};

/// "Say" joins two texts and is called twice; `n_cut` inside has a value and a choice of its own.
fn desk(name: &str) -> Desk {
    let say = json!({"title": "Say", "inputs": [{"name": "a", "type": "String", "label": "First"}, {"name": "b", "type": "String", "default": "bee"}],
        "nodes": {"n_say": join(&["$in:a", "$in:b"]), "n_cut": {"type": "graft.std@1.0/Compare", "inputs": {"a": {"value": 1}, "b": {"value": 2}, "op": {"value": "ne"}}}},
        "outputs": [{"name": "out", "type": "String", "from": "n_say:text"}]});
    let call = |a: &str| json!({"type": "@sub/sg_say", "inputs": {"a": {"from": a}}});
    let nodes = json!({"n_a": text("a"), "n_one": call("n_a:value"), "n_two": call("n_a:value"),
        "n_see": see("n_one:out"), "n_look": see("n_two:out")});
    let d = Desk::open(name, nodes, json!({"sg_say": say}));
    d.by(Origin::Ui, json!([{"op": "set_node_layout", "scope": "sg_say", "id": "n_say", "layout": {"pos": [40.0, 50.0]}}]));
    d
}

fn sub(d: &Desk, id: &str) -> Value {
    serde_json::to_value(&d.graph().subgraphs[&SubgraphId::new(id)]).unwrap()
}

fn node(d: &Desk, scope: &str, id: &str) -> Value {
    let scope: Scope = scope.parse().unwrap();
    serde_json::to_value(d.graph().node(&scope, &NodeId::new(id)).unwrap()).unwrap()
}

fn names(sub: &Value, side: &str) -> Vec<String> {
    let all = sub[side].as_array().into_iter().flatten();
    all.map(|p| p["name"].as_str().unwrap().to_owned())
        .collect()
}

fn refused(d: &Desk, op: Value) -> String {
    let before = d.graph();
    let call = d
        .engine
        .edit_graph(d.doc.clone(), transaction(json!([op])), None, me());
    let why = d.wait(call).unwrap_err().to_string();
    assert_eq!(d.graph(), before, "a refused op changes nothing");
    why
}

/// One step, whose undo and redo lead to the same documents again.
fn one_step(d: &Desk, ops: Value) -> Applied {
    let before = d.graph();
    let done = d.by(me(), ops);
    let after = d.graph();
    assert_ne!(before, after);
    d.engine.step_history(&d.doc, false, None).unwrap().unwrap();
    assert_eq!(d.graph(), before, "undo");
    d.engine.step_history(&d.doc, true, None).unwrap().unwrap();
    assert_eq!(d.graph(), after, "redo");
    done
}

fn back(d: &Desk, edit: &str) -> Vec<String> {
    let call = d
        .engine
        .undo_edit(d.doc.clone(), edit.into(), None, me(), None, false);
    let kept = d.wait(call).unwrap().kept;
    kept.iter()
        .map(|k| format!("{}: {}", k.what, k.why))
        .collect()
}

fn problems(d: &Desk) -> Vec<String> {
    let all =
        graft_graph::document_problems(&d.graph(), &*d.engine.specs(), &*d.engine.model_types());
    let all = all
        .0
        .into_iter()
        .filter(|p| p.severity >= Severity::Warning);
    all.map(|p| format!("{} {:?}: {}", p.code, p.node, p.message))
        .collect()
}

#[test]
fn a_copy_belongs_to_one_call() {
    let d = desk("copy");
    let shared = sub(&d, "sg_say");
    let done = one_step(
        &d,
        json!([{"op": "copy_subgraph", "scope": "root", "id": "n_two"}]),
    );
    let new = done.id_map["#0:subgraph"].clone();
    assert_eq!(node(&d, "root", "n_two")["type"], format!("@sub/{new}"));
    assert_eq!(node(&d, "root", "n_one")["type"], "@sub/sg_say");
    assert_eq!(sub(&d, "sg_say"), shared, "the shared one stays as it was");
    let mut copy = sub(&d, &new);
    assert_eq!(copy["title"], "Say copy");
    copy["title"] = json!("Say");
    assert_eq!(copy, shared);
    let place = |id: &str| d.graph().layout.0[id].nodes[&NodeId::new("n_say")].pos;
    assert_eq!(place(&new), place("sg_say"));
    // The wires of the call stay, and an edit inside reaches only this one.
    assert_eq!(
        node(&d, "root", "n_two")["inputs"]["a"]["from"],
        "n_a:value"
    );
    d.by(
        me(),
        json!([{"op": "set_input", "scope": new, "to": "n_cut:op", "value": "lt"}]),
    );
    assert_eq!(sub(&d, "sg_say"), shared);
    assert_eq!(problems(&d), Vec::<String>::new());

    let next =
        json!([{"op": "copy_subgraph", "scope": "root", "id": "n_one", "subgraph": "sg_mine"}]);
    one_step(&d, next);
    assert_eq!(sub(&d, "sg_mine")["title"], "Say copy 2");
    for (op, why) in [
        (
            json!({"op": "copy_subgraph", "scope": "root", "id": "n_a"}),
            "not a call of a subgraph",
        ),
        (
            json!({"op": "copy_subgraph", "scope": "root", "id": "n_one", "subgraph": "sg_mine"}),
            "already exists",
        ),
        (
            json!({"op": "copy_subgraph", "scope": "root", "id": "n_one", "subgraph": "mine"}),
            "not a valid subgraph id",
        ),
        (
            json!({"op": "copy_subgraph", "scope": "root", "id": "nobody"}),
            "unknown node nobody",
        ),
    ] {
        let said = refused(&d, op);
        assert!(said.contains(why), "{said}");
    }
}

#[test]
fn sockets_are_added_with_the_type_and_value_of_the_port_inside() {
    let d = desk("add");
    let op = json!([{"op": "change_sockets", "id": "sg_say",
        "add_inputs": [{"name": "how", "to": "n_cut:op"}, {"name": "more", "to": "n_say:parts.2"}],
        "add_outputs": [{"name": "same", "from": "n_cut:result"}, {"name": "first", "from": "$in:a"}]}]);
    one_step(&d, op);
    let s = sub(&d, "sg_say");
    assert_eq!(names(&s, "inputs"), ["a", "b", "how", "more"]);
    assert_eq!(names(&s, "outputs"), ["out", "same", "first"]);
    let how = &s["inputs"][2];
    assert_eq!(
        (&how["type"], &how["default"]),
        (&json!("String"), &json!("ne"))
    );
    assert!(
        how["constraints"]["choices"]
            .as_array()
            .is_some_and(|c| !c.is_empty()),
        "{how}"
    );
    assert_eq!(s["outputs"][1]["type"], "Bool");
    assert_eq!(s["outputs"][2]["type"], "String");
    assert_eq!(s["nodes"]["n_cut"]["inputs"]["op"]["from"], "$in:how");
    assert_eq!(s["nodes"]["n_say"]["inputs"]["parts.2"]["from"], "$in:more");
}

#[test]
fn sockets_are_renamed_removed_and_ordered_with_what_is_on_them() {
    let d = desk("change");
    d.by(
        Origin::Ui,
        json!([{"op": "set_input", "scope": "root", "to": "n_one:b", "value": "mine"}]),
    );
    let op = json!([{"op": "change_sockets", "id": "sg_say", "rename_inputs": {"a": "b", "b": "a"},
        "rename_outputs": {"out": "joined"}, "add_outputs": [{"name": "was_a", "from": "$in:a"}],
        "order_inputs": ["b"], "order_outputs": ["was_a"]}]);
    one_step(&d, op);
    let s = sub(&d, "sg_say");
    assert_eq!(
        (names(&s, "inputs"), names(&s, "outputs")),
        (
            vec!["b".into(), "a".into()],
            vec!["was_a".into(), "joined".into()]
        )
    );
    assert!(
        s["inputs"][0].get("label").is_none_or(Value::is_null),
        "a label with the old name goes"
    );
    // Two names that change places keep their wires, and the new output is what `a` was before the op.
    assert_eq!(s["nodes"]["n_say"]["inputs"]["parts.0"]["from"], "$in:b");
    assert_eq!(s["outputs"][0]["from"], "$in:b");
    let one = node(&d, "root", "n_one");
    assert_eq!(
        (&one["inputs"]["b"]["from"], &one["inputs"]["a"]["value"]),
        (&json!("n_a:value"), &json!("mine"))
    );
    assert_eq!(
        node(&d, "root", "n_look")["inputs"]["value"]["from"],
        "n_two:joined"
    );

    // A name that goes and comes back in one op is another socket: nothing of the old one is left on it.
    let op = json!([{"op": "change_sockets", "id": "sg_say", "remove_inputs": ["a"], "add_inputs": [{"name": "a", "to": "n_cut:op"}]}]);
    one_step(&d, op);
    assert!(node(&d, "root", "n_one")["inputs"].get("a").is_none());
    assert_eq!(
        sub(&d, "sg_say")["nodes"]["n_cut"]["inputs"]["op"]["from"],
        "$in:a"
    );
    assert!(
        sub(&d, "sg_say")["nodes"]["n_say"]["inputs"]["parts.1"]
            .get("from")
            .is_none()
    );
}

#[test]
fn a_wrong_change_of_sockets_is_refused_in_words() {
    let d = desk("refused");
    for (fields, why) in [
        (
            json!({"rename_inputs": {"z": "y"}}),
            "there is no input z: the inputs are a, b",
        ),
        (
            json!({"remove_outputs": ["z"]}),
            "there is no output z: the outputs are out",
        ),
        (json!({"rename_inputs": {"a": "b"}}), "b already exists"),
        (
            json!({"rename_inputs": {"a": "c"}, "remove_inputs": ["a"]}),
            "both renamed and removed",
        ),
        (
            json!({"add_inputs": [{"name": "a", "to": "n_cut:op"}]}),
            "a already exists",
        ),
        (
            json!({"add_inputs": [{"name": "c", "to": "n_say:parts.0"}]}),
            "reads $in:a in",
        ),
        (
            json!({"add_inputs": [{"name": "c", "to": "n_cut:nothing"}]}),
            "has no port nothing",
        ),
        (
            json!({"add_inputs": [{"name": "c", "to": "nobody:x"}]}),
            "unknown node nobody",
        ),
        (
            json!({"add_inputs": [{"name": "c d", "to": "n_cut:op"}]}),
            "c d",
        ),
        (
            json!({"add_outputs": [{"name": "c", "from": "n_say:nothing"}]}),
            "has no port nothing",
        ),
        (json!({"order_inputs": ["b", "z"]}), "no z to put in order"),
        (json!({"order_inputs": ["b", "b"]}), "named twice"),
    ] {
        let mut op = json!({"op": "change_sockets", "id": "sg_say"});
        op.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let call = serde_json::from_value::<Vec<graft_graph::EditOp>>(json!([op.clone()]));
        let said = match call {
            Ok(_) => refused(&d, op),
            Err(e) => e.to_string(),
        };
        assert!(said.contains(why), "{fields}: {said}");
    }
    let said = refused(&d, json!({"op": "change_sockets", "id": "sg_say"}));
    assert!(said.contains("says nothing to change"), "{said}");
    let said = refused(
        &d,
        json!({"op": "change_sockets", "id": "sg_no", "remove_inputs": ["a"]}),
    );
    assert!(said.contains("unknown scope"), "{said}");
}

/// The two bodies of an If have the same sockets, and a Loop hands its states on by their names.
#[test]
fn flow_nodes_keep_working() {
    let port = |name: &str| json!({"name": name, "type": "String"});
    let body = |out: &str, inside: &str| {
        json!({"title": "Body", "inputs": [port(inside)],
        "nodes": {"n_in": join(&[&format!("$in:{inside}")]), "n_cut": {"type": "graft.std@1.0/Compare", "inputs": {"a": {"value": 1}, "b": {"value": 2}}}},
        "outputs": [{"name": out, "type": "String", "from": "n_in:text"}]})
    };
    let nodes = json!({"n_a": text("a"),
        "n_if": {"type": "graft.flow@1.0/If", "props": {"then": "sg_then", "else": "sg_else"}, "inputs": {"cond": {"value": true}, "x": {"from": "n_a:value"}}},
        "n_loop": {"type": "graft.flow@1.0/Loop", "props": {"body": "sg_loop"}, "inputs": {"count": {"value": 2}, "state_x": {"from": "n_a:value"}}},
        "n_see": see("n_if:y"), "n_end": see("n_loop:state_x")});
    let subs = json!({"sg_then": body("y", "x"), "sg_else": body("y", "x"), "sg_loop": body("state_x", "state_x")});
    let d = Desk::open("flow", nodes, subs);
    assert_eq!(problems(&d), Vec::<String>::new());
    one_step(
        &d,
        json!([{"op": "change_sockets", "id": "sg_then", "rename_inputs": {"x": "word"}, "rename_outputs": {"y": "z"},
        "add_inputs": [{"name": "how", "to": "n_cut:op"}], "order_inputs": ["how"]}]),
    );
    for id in ["sg_then", "sg_else"] {
        let s = sub(&d, id);
        assert_eq!(
            (names(&s, "inputs"), names(&s, "outputs")),
            (vec!["how".into(), "word".into()], vec!["z".into()]),
            "{id}"
        );
    }
    assert_eq!(
        node(&d, "root", "n_if")["inputs"]["word"]["from"],
        "n_a:value"
    );
    assert_eq!(
        node(&d, "root", "n_see")["inputs"]["value"]["from"],
        "n_if:z"
    );
    assert_eq!(problems(&d), Vec::<String>::new());

    one_step(
        &d,
        json!([{"op": "change_sockets", "id": "sg_loop", "rename_outputs": {"state_x": "state_text"}}]),
    );
    let s = sub(&d, "sg_loop");
    assert_eq!(
        (names(&s, "inputs"), names(&s, "outputs")),
        (vec!["state_text".into()], vec!["state_text".into()])
    );
    assert_eq!(
        node(&d, "root", "n_loop")["inputs"]["state_text"]["from"],
        "n_a:value"
    );
    assert_eq!(problems(&d), Vec::<String>::new());
    let said = refused(
        &d,
        json!({"op": "change_sockets", "id": "sg_loop", "rename_outputs": {"state_text": "text"}}),
    );
    assert!(said.contains("has to begin with state_"), "{said}");
}

#[test]
fn a_copy_is_taken_back_after_other_edits() {
    let d = desk("copy-back");
    let before = d.graph();
    let copy = |d: &Desk| {
        let ops =
            json!([{"op": "copy_subgraph", "scope": "root", "id": "n_two", "subgraph": "sg_own"}]);
        d.by(me(), ops).edit.unwrap()
    };
    let edit = copy(&d);
    d.by(
        Origin::Ui,
        json!([{"op": "set_input", "scope": "root", "to": "n_a:value", "value": "later"}]),
    );
    assert_eq!(back(&d, &edit), Vec::<String>::new());
    let mut want = before.clone();
    want.nodes.insert(
        NodeId::new("n_a"),
        d.graph().nodes[&NodeId::new("n_a")].clone(),
    );
    assert_eq!(d.graph(), want);

    // What was done inside the copy since is not lost, so the call keeps it.
    let edit = copy(&d);
    d.by(
        Origin::Ui,
        json!([{"op": "set_input", "scope": "sg_own", "to": "n_cut:op", "value": "lt"}]),
    );
    assert_eq!(
        back(&d, &edit),
        [
            "subgraph sg_own: it was changed since",
            "n_two: what it runs was changed since"
        ]
    );
    assert_eq!(node(&d, "root", "n_two")["type"], "@sub/sg_own");

    // The old one has other sockets by now: the wires of the call would not fit.
    d.engine.step_history(&d.doc, false, None).unwrap().unwrap();
    d.by(
        Origin::Ui,
        json!([{"op": "change_sockets", "id": "sg_say", "rename_inputs": {"a": "z"}}]),
    );
    let kept = back(&d, &edit);
    assert!(
        kept.contains(&"n_two: the subgraph it ran has other sockets now".to_owned()),
        "{kept:?}"
    );
    assert!(
        kept.iter()
            .any(|k| k.starts_with("subgraph sg_own: n_two uses it")),
        "{kept:?}"
    );
    assert_eq!(problems(&d), Vec::<String>::new());
}

#[test]
fn a_change_of_sockets_is_taken_back_after_other_edits() {
    let d = desk("sockets-back");
    let ops = json!([{"op": "change_sockets", "id": "sg_say", "add_inputs": [{"name": "how", "to": "n_cut:op"}], "rename_outputs": {"out": "joined"}}]);
    let before = sub(&d, "sg_say");
    let edit = d.by(me(), ops.clone()).edit.unwrap();
    d.by(
        Origin::Ui,
        json!([{"op": "set_input", "scope": "root", "to": "n_a:value", "value": "later"}]),
    );
    assert_eq!(back(&d, &edit), Vec::<String>::new());
    assert_eq!(sub(&d, "sg_say"), before);
    assert_eq!(
        node(&d, "root", "n_see")["inputs"]["value"]["from"],
        "n_one:out"
    );
    // One that is used since stays.
    let edit = d.by(me(), ops).edit.unwrap();
    d.by(
        Origin::Ui,
        json!([{"op": "set_input", "scope": "root", "to": "n_one:how", "value": "lt"}]),
    );
    let kept = back(&d, &edit);
    assert!(
        kept.contains(&"the inputs: n_one uses a new one".to_owned()),
        "{kept:?}"
    );
    assert_eq!(problems(&d), Vec::<String>::new());
}

/// A preview answers as the edit does and changes nothing, with the new ops too.
#[test]
fn both_can_be_tried_first() {
    let d = desk("tried");
    let before: GraphDoc = d.graph();
    let ops = json!([{"op": "copy_subgraph", "scope": "root", "id": "n_two", "subgraph": "sg_own"},
        {"op": "change_sockets", "id": "sg_own", "remove_inputs": ["b"]}]);
    let tried = d
        .wait(
            d.engine
                .preview_edit(d.doc.clone(), transaction(ops.clone()), None, me()),
        )
        .unwrap();
    assert_eq!(d.graph(), before);
    let done = d.by(me(), ops);
    assert_eq!((tried.changes, tried.id_map), (done.changes, done.id_map));
}
