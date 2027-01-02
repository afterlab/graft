//! Trying an edit, saying what one did, and taking back one that others came after.

use super::tests::{Desk, join, me, see, text, transaction};
use super::*;
use crate::{EngineApi, EngineEvent};
use graft_graph::{Kept, TurnEdits};
use serde_json::{Value, json};

fn desk(name: &str) -> Desk {
    let nodes = json!({
        "n_a": text("a"), "n_b": text("b"), "n_c": text("c"), "n_j": join(&["n_a:value", "n_b:value"]), "n_see": see("n_j:text"),
    });
    let d = Desk::open(name, nodes, json!({}));
    // Every node has a place: what is put back has it again.
    let places = (["n_a", "n_b", "n_c", "n_j", "n_see"].iter().enumerate())
        .map(|(i, id)| json!({"op": "set_node_layout", "scope": "root", "id": id, "layout": {"pos": [i as f32 * 300.0, 0.0]}}));
    d.by(Origin::Ui, places.collect());
    d
}

fn set(to: &str, value: &str) -> Value {
    json!({"op": "set_input", "scope": "root", "to": to, "value": value})
}

fn connect(from: &str, to: &str) -> Value {
    json!({"op": "connect", "scope": "root", "from": from, "to": to})
}

fn add(id: &str, from: &str) -> Value {
    json!({"op": "add_node", "scope": "root", "id": id, "type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": from}}, "pos": [0.0, 400.0]})
}

fn remove(id: &str) -> Value {
    json!({"op": "remove_nodes", "scope": "root", "ids": [id]})
}

fn edit(d: &Desk, ops: Value) -> String {
    d.by(me(), ops).edit.unwrap()
}

fn back(d: &Desk, edit: &str) -> Undone {
    let revision = d.revision();
    let tried = d
        .wait(
            d.engine
                .undo_edit(d.doc.clone(), edit.into(), None, me(), None, true),
        )
        .unwrap();
    assert_eq!(d.revision(), revision, "a preview changes nothing");
    let done = d
        .wait(d.engine.undo_edit(
            d.doc.clone(),
            edit.into(),
            Some(revision),
            me(),
            None,
            false,
        ))
        .unwrap();
    assert_eq!(
        (&tried.kept, &tried.applied.changes),
        (&done.kept, &done.applied.changes),
        "the preview said so"
    );
    assert_eq!(tried.applied.edit, None);
    done
}

fn kept(all: &[Kept]) -> Vec<String> {
    all.iter()
        .map(|k| format!("{}: {}", k.what, k.why))
        .collect()
}

fn nobody(d: &Desk) {
    for d in
        graft_graph::document_problems(&d.graph(), &*d.engine.specs(), &*d.engine.model_types()).0
    {
        assert!(d.code != "node.unknown" && d.code != "graph.cycle", "{d:?}");
    }
}

#[test]
fn a_preview_leaves_everything_alone() {
    let d = desk("preview");
    let events = d.engine.subscribe();
    let (graph, revision) = (d.graph(), d.revision());
    let steps = |d: &Desk| {
        d.engine
            .with_session(&d.doc, |s| (s.history().undo.len(), s.is_dirty()))
            .unwrap()
    };
    let before = steps(&d);
    let ops = json!([
        add("n_new", "n_c:value"),
        connect("n_new:text", "n_see:value"),
        remove("n_b")
    ]);
    let tried = d
        .wait(d.engine.preview_edit(
            d.doc.clone(),
            transaction(ops.clone()),
            Some(revision),
            me(),
        ))
        .unwrap();
    assert_eq!(
        (d.graph(), d.revision(), steps(&d)),
        (graph, revision, before)
    );
    while let Ok(e) = events.try_recv() {
        assert!(!matches!(e, EngineEvent::DocChanged { .. }), "{e:?}");
    }
    assert_eq!((tried.revision, &tried.edit), (revision, &None));
    let done = d.by(me(), ops);
    assert_eq!(done.revision, revision + 1);
    assert_eq!(
        (done.changes, done.summary, done.diagnostics),
        (tried.changes, tried.summary, tried.diagnostics)
    );
    // It is refused as the edit would be.
    let stale = d.wait(d.engine.preview_edit(
        d.doc.clone(),
        transaction(json!([remove("n_a")])),
        Some(0),
        me(),
    ));
    assert!(stale.unwrap_err().to_string().contains("the graph changed"));
    let wrong = d.wait(d.engine.preview_edit(
        d.doc.clone(),
        transaction(json!([remove("n_no")])),
        None,
        me(),
    ));
    assert!(wrong.unwrap_err().to_string().contains("unknown node n_no"));
}

/// What an edit is said to have changed is the difference it made, also when others came after it.
#[test]
fn the_changes_of_an_edit_are_its_effect() {
    let d = desk("diff");
    let before = d.graph();
    let id = edit(
        &d,
        json!([set("n_a:value", "x"), add("n_new", "n_c:value"), remove("n_b"),
        {"op": "set_node_title", "scope": "root", "id": "n_j", "title": "Joined"}]),
    );
    let want = Changes::between(&before, &d.graph());
    d.by(
        Origin::Ui,
        json!([set("n_a:value", "later"), remove("n_new")]),
    );
    let told = d
        .wait(d.engine.edit_changes(d.doc.clone(), id.clone()))
        .unwrap();
    assert_eq!(told.changes, want);
    assert_eq!((&told.edit, &told.origin, told.revision), (&id, &me(), 3));
    assert_eq!(want.nodes(), 4);
    let empty = Some(graft_graph::Input::Const { value: Value::Null });
    assert!(
        want.inputs_changed
            .iter()
            .any(|i| i.to.to_string() == "n_j:parts.1" && i.after == empty)
    );
    let no = d
        .wait(d.engine.edit_changes(d.doc.clone(), "e_nobody".into()))
        .unwrap_err();
    assert!(no.to_string().contains("no edit e_nobody"), "{no}");
}

#[test]
fn an_edit_goes_back_under_one_that_has_nothing_to_do_with_it() {
    let d = desk("other");
    let start = d.graph();
    let id = edit(
        &d,
        json!([set("n_a:value", "x"), {"op": "set_node_mode", "scope": "root", "ids": ["n_c"], "mode": "muted"}]),
    );
    d.by(Origin::Ui, json!([set("n_b:value", "mine")]));
    let done = back(&d, &id);
    assert!(done.kept.is_empty(), "{:?}", done.kept);
    let mut want = start.clone();
    want.nodes.get_mut(&NodeId::new("n_b")).unwrap().inputs =
        d.graph().nodes[&NodeId::new("n_b")].inputs.clone();
    assert_eq!(d.graph(), want);

    // It is an edit of its own: it can be taken back too, and the user's Undo goes over all of it.
    let again = back(&d, done.applied.edit.as_ref().unwrap());
    assert!(again.kept.is_empty());
    let value = |d: &Desk| {
        serde_json::to_value(&d.graph().nodes[&NodeId::new("n_a")]).unwrap()["inputs"]["value"]["value"].clone()
    };
    assert_eq!(value(&d), "x");
    for _ in 0..4 {
        d.engine.step_history(&d.doc, false, None).unwrap().unwrap();
    }
    assert_eq!(d.graph(), start);
    for _ in 0..4 {
        d.engine.step_history(&d.doc, true, None).unwrap().unwrap();
    }
    assert_eq!(value(&d), "x");
}

#[test]
fn what_the_user_changed_since_stays_and_is_named() {
    let d = desk("same");
    let id = edit(
        &d,
        json!([set("n_a:value", "x"), set("n_c:value", "y"),
        {"op": "set_node_title", "scope": "root", "id": "n_j", "title": "Agent"}]),
    );
    d.by(Origin::Ui, json!([set("n_a:value", "mine"), {"op": "set_node_title", "scope": "root", "id": "n_j", "title": "Mine"}]));
    let done = back(&d, &id);
    assert_eq!(
        kept(&done.kept),
        [
            "n_a:value: it was changed since",
            "title of n_j: it was changed since"
        ]
    );
    let graph = serde_json::to_value(d.graph()).unwrap();
    assert_eq!(graph["nodes"]["n_a"]["inputs"]["value"]["value"], "mine");
    assert_eq!(graph["nodes"]["n_c"]["inputs"]["value"]["value"], "c");
    assert_eq!(graph["nodes"]["n_j"]["title"], "Mine");
    // Nothing of it is left to take back: no new step.
    let revision = d.revision();
    d.by(Origin::Ui, json!([set("n_b:value", "z")]));
    let id = edit(&d, json!([set("n_b:value", "agent")]));
    d.by(Origin::Ui, json!([set("n_b:value", "mine too")]));
    let none = back(&d, &id);
    assert_eq!((none.applied.edit, d.revision()), (None, revision + 3));
    assert_eq!(kept(&none.kept), ["n_b:value: it was changed since"]);
}

#[test]
fn a_node_that_is_used_now_stays() {
    let d = desk("added");
    // Two nodes in a row, the second of them read by the user later: both stay, a third goes.
    let id = edit(
        &d,
        json!([
            add("n_x", "n_a:value"),
            add("n_y", "n_x:text"),
            add("n_z", "n_a:value")
        ]),
    );
    d.by(Origin::Ui, json!([connect("n_y:text", "n_see:value")]));
    let done = back(&d, &id);
    assert_eq!(
        kept(&done.kept),
        [
            "n_y: n_see:value reads it now",
            "n_x: n_y:parts.0 reads it now"
        ]
    );
    let has = |d: &Desk, id: &str| d.graph().nodes.contains_key(&NodeId::new(id));
    assert!(has(&d, "n_x") && has(&d, "n_y") && !has(&d, "n_z"));
    nobody(&d);

    // Changed, locked, and moved only.
    let id = edit(
        &d,
        json!([
            add("n_p", "n_a:value"),
            add("n_q", "n_a:value"),
            add("n_r", "n_a:value")
        ]),
    );
    d.by(Origin::Ui, json!([{"op": "set_node_title", "scope": "root", "id": "n_p", "title": "Mine"},
        {"op": "set_node_locked", "scope": "root", "ids": ["n_q"], "locked": true}, {"op": "move_nodes", "scope": "root", "ids": ["n_r"], "delta": [9.0, 9.0]}]));
    let done = back(&d, &id);
    assert_eq!(
        kept(&done.kept),
        ["n_p: it was changed since", "n_q: it is locked"]
    );
    assert!(has(&d, "n_p") && has(&d, "n_q") && !has(&d, "n_r"));
    let layout = d.graph().layout.0["root"].clone();
    assert!(
        layout.nodes.contains_key(&NodeId::new("n_p"))
            && !layout.nodes.contains_key(&NodeId::new("n_r"))
    );
}

#[test]
fn a_node_that_was_removed_comes_back_with_its_links() {
    let d = desk("removed");
    let start = d.graph();
    let id = edit(&d, json!([remove("n_j"), remove("n_b")]));
    d.by(Origin::Ui, json!([set("n_c:value", "mine")]));
    let done = back(&d, &id);
    assert!(done.kept.is_empty(), "{:?}", done.kept);
    let now = d.graph();
    for id in ["n_j", "n_b", "n_see"] {
        assert_eq!(
            now.nodes.get(&NodeId::new(id)),
            start.nodes.get(&NodeId::new(id))
        );
    }
    assert_eq!(now.layout, start.layout);

    // What one of its links came from is gone, what it fed reads something else, and another has its name.
    let id = edit(&d, json!([remove("n_j")]));
    d.by(
        Origin::Ui,
        json!([remove("n_a"), connect("n_c:value", "n_see:value")]),
    );
    let done = back(&d, &id);
    assert_eq!(
        kept(&done.kept),
        [
            "n_j:parts.0: n_a is gone",
            "n_see:value: it was changed since"
        ]
    );
    assert_eq!(d.graph().nodes[&NodeId::new("n_j")].inputs.len(), 1);
    nobody(&d);
    let id = edit(&d, json!([remove("n_j")]));
    d.by(Origin::Ui, json!([add("n_j", "n_c:value")]));
    assert_eq!(
        kept(&back(&d, &id).kept),
        ["n_j: another node has its id now"]
    );
    // The user took away what the edit had changed.
    let id = edit(&d, json!([set("n_b:value", "x")]));
    d.by(Origin::Ui, json!([remove("n_b")]));
    assert_eq!(kept(&back(&d, &id).kept), ["n_b: it is gone"]);
}

/// A link of before that would close a circle with what was wired since is not made.
#[test]
fn no_undo_makes_a_loop() {
    let d = desk("circle");
    d.by(
        Origin::Ui,
        json!([add("n_p", "n_a:value"), add("n_q", "n_p:text")]),
    );
    let id = edit(&d, json!([connect("n_b:value", "n_q:parts.0")]));
    d.by(Origin::Ui, json!([connect("n_q:text", "n_p:parts.0")]));
    let done = back(&d, &id);
    assert_eq!(
        kept(&done.kept),
        ["n_q:parts.0: its old link would make a loop now"]
    );
    nobody(&d);
}

#[test]
fn the_app_hears_of_it_as_of_any_edit() {
    let d = desk("events");
    let id = edit(&d, json!([set("n_a:value", "x")]));
    let events = d.engine.subscribe();
    back(&d, &id);
    let mut told = Vec::new();
    while let Ok(e) = events.try_recv() {
        if let EngineEvent::DocChanged {
            revision,
            origin,
            label,
            ..
        } = e
        {
            told.push((revision, origin, label.unwrap()));
        }
    }
    assert_eq!(told.len(), 1, "once, and not for the preview: {told:?}");
    assert_eq!((told[0].0, &told[0].1), (d.revision(), &me()));
    assert!(told[0].2.starts_with("Undo"), "{told:?}");
}

/// The parts of a list move up when one goes: they go back together or not at all.
#[test]
fn a_list_goes_back_as_one() {
    let d = desk("list");
    let inputs =
        |d: &Desk| serde_json::to_value(&d.graph().nodes[&NodeId::new("n_j")].inputs).unwrap();
    let start = inputs(&d);
    let drop = json!([{"op": "remove_variadic_port", "scope": "root", "to": "n_j:parts.0"}]);
    let id = edit(&d, drop.clone());
    d.by(Origin::Ui, json!([connect("n_c:value", "n_j:parts.1")]));
    let mixed = inputs(&d);
    assert_eq!(
        kept(&back(&d, &id).kept),
        ["n_j:parts: it was changed since"]
    );
    assert_eq!(inputs(&d), mixed);
    d.by(
        Origin::Ui,
        json!([
            connect("n_a:value", "n_j:parts.0"),
            connect("n_b:value", "n_j:parts.1")
        ]),
    );
    assert_eq!(inputs(&d), start);
    let id = edit(&d, drop);
    d.by(Origin::Ui, json!([set("n_c:value", "z")]));
    assert!(back(&d, &id).kept.is_empty());
    assert_eq!(inputs(&d), start);
}

#[test]
fn a_subgraph_goes_back_unless_it_is_used() {
    let d = desk("group");
    let start = d.graph();
    let collapse = json!([{"op": "collapse_to_subgraph", "scope": "root", "ids": ["n_j", "n_b"], "title": "Part", "call": "n_part", "subgraph": "sg_part"}]);
    let id = edit(&d, collapse.clone());
    d.by(Origin::Ui, json!([set("n_a:value", "mine")]));
    let done = back(&d, &id);
    assert!(done.kept.is_empty(), "{:?}", done.kept);
    let now = d.graph();
    assert!(now.subgraphs.is_empty() && !now.layout.0.contains_key("sg_part"));
    for id in ["n_j", "n_b", "n_see"] {
        assert_eq!(
            now.nodes.get(&NodeId::new(id)),
            start.nodes.get(&NodeId::new(id))
        );
    }
    // The user calls it once more: it stays for that.
    let id = edit(&d, collapse.clone());
    d.by(Origin::Ui, json!([{"op": "add_node", "scope": "root", "id": "n_more", "type": "@sub/sg_part", "inputs": {}}]));
    let done = back(&d, &id);
    assert!(
        kept(&done.kept).contains(&"subgraph sg_part: n_more uses it".to_owned()),
        "{:?}",
        done.kept
    );
    assert!(
        d.graph().nodes.contains_key(&NodeId::new("n_more"))
            && d.graph().nodes.contains_key(&NodeId::new("n_j"))
    );
    nobody(&d);
}

/// Sockets, the interface, frames and the workflow's own fields are places too.
#[test]
fn the_rest_of_a_workflow_goes_back_too() {
    let d = desk("rest");
    let start = d.graph();
    let frame =
        |title: &str| json!({"rect": [0.0, 0.0, 900.0, 300.0], "title": title, "color": "label3"});
    let id = edit(
        &d,
        json!([
            {"op": "expose_input", "input": {"name": "words", "type": "String", "bind": ["n_a:value"]}},
            {"op": "expose_output", "output": {"name": "said", "from": "n_j:text"}},
            {"op": "add_frame", "scope": "root", "id": "f_one", "frame": frame("One")},
            {"op": "add_frame", "scope": "root", "id": "f_two", "frame": frame("Two")},
            {"op": "move_nodes", "scope": "root", "ids": ["n_c"], "delta": [5.0, 5.0]},
            {"op": "set_meta", "meta": {"title": "Agent", "description": "words"}},
        ]),
    );
    d.by(Origin::Ui, json!([
        {"op": "update_frame", "scope": "root", "id": "f_two", "frame": frame("Mine")},
        {"op": "expose_input", "input": {"name": "more", "type": "String", "bind": ["n_b:value"]}},
        {"op": "set_meta", "meta": {"title": "Mine", "description": "words"}},
    ]));
    let done = back(&d, &id);
    assert_eq!(
        kept(&done.kept),
        ["f_two: it was changed since", "title: it was changed since"]
    );
    let now = d.graph();
    assert_eq!(
        (now.interface.inputs.len(), now.interface.outputs.len()),
        (1, 0)
    );
    assert_eq!(now.interface.inputs[0].port.name.as_str(), "more");
    assert_eq!(
        (now.meta.title.as_str(), now.meta.description.as_str()),
        ("Mine", "")
    );
    let (layout, was) = (&now.layout.0["root"], &start.layout.0["root"]);
    assert_eq!(layout.nodes, was.nodes);
    assert_eq!(layout.frames.len(), 1);
}

/// Whatever two people do to a graph: no undo leaves a link to nothing or a loop, and the last edit goes back exactly.
#[test]
fn no_undo_breaks_a_graph() {
    let mut seed = 7_u32;
    let mut pick = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % n
    };
    let links = |d: &Desk| {
        let graph = d.graph();
        for scope in graph.scopes() {
            let nodes = graph.scope_nodes(&scope).unwrap();
            for (id, node) in nodes {
                for input in node.inputs.values() {
                    if let graft_graph::Input::Link { from } = input {
                        let inner = from.node.is_subgraph_inputs();
                        assert!(inner || nodes.contains_key(&from.node), "{id} reads {from}");
                    }
                }
            }
        }
        nobody(d);
    };
    for round in 0..12 {
        let d = desk(&format!("random{round}"));
        let mut mine = Vec::new();
        for step in 0..40 {
            let graph = d.graph();
            let all: Vec<&NodeId> = graph.nodes.keys().collect();
            let text = |id: &NodeId| match graph.nodes[id]
                .inputs
                .contains_key(&graft_types::PortName::new("value"))
            {
                true => format!("{id}:value"),
                false => format!("{id}:text"),
            };
            let (one, two) = (all[pick(all.len())], all[pick(all.len())]);
            let op = match pick(7) {
                0 => add(&format!("n_r{step}"), &text(one)),
                1 if all.len() > 4 => remove(one.as_str()),
                2 => {
                    json!({"op": "collapse_to_subgraph", "scope": "root", "ids": [one], "title": "S", "call": format!("n_s{step}"), "subgraph": format!("sg_{step}")})
                }
                3 => {
                    json!({"op": "set_node_title", "scope": "root", "id": one, "title": format!("{step}")})
                }
                4 => {
                    json!({"op": "set_node_mode", "scope": "root", "ids": [one], "mode": "bypass"})
                }
                _ => connect(&text(one), &format!("{two}:parts.{}", pick(3))),
            };
            let before = d.graph();
            let who = match pick(2) {
                0 => me(),
                _ => Origin::Ui,
            };
            // Many make no sense; the ones that do are enough.
            let Ok(done) = d
                .engine
                .edit(&d.doc, transaction(json!([op])), None, who.clone())
            else {
                continue;
            };
            let Some(edit) = done.edit.filter(|_| who == me()) else {
                continue;
            };
            if pick(3) == 0 {
                let call = d
                    .engine
                    .undo_edit(d.doc.clone(), edit.clone(), None, me(), None, false);
                assert!(d.wait(call).unwrap().kept.is_empty());
                assert_eq!(d.graph(), before, "the last one goes back exactly");
            }
            mine.push(edit);
            links(&d);
            if pick(4) == 0 {
                let edit = mine[pick(mine.len())].clone();
                let call = d
                    .engine
                    .undo_edit(d.doc.clone(), edit, None, me(), None, false);
                d.wait(call).unwrap();
                links(&d);
            }
        }
        assert!(mine.len() > 3);
        while d
            .engine
            .step_history(&d.doc, false, None)
            .unwrap()
            .is_some()
        {}
        links(&d);
    }
}

#[test]
fn only_its_own_edits_and_only_once() {
    let d = desk("whose");
    let theirs = d
        .by(Origin::Ui, json!([set("n_a:value", "user")]))
        .edit
        .unwrap();
    let other = Origin::Mcp {
        client: "another".into(),
    };
    let foreign = d
        .by(other, json!([set("n_b:value", "other")]))
        .edit
        .unwrap();
    let mine = edit(&d, json!([set("n_c:value", "mine")]));
    let no = |edit: &str, base: Option<Revision>| {
        let call = d
            .engine
            .undo_edit(d.doc.clone(), edit.into(), base, me(), None, false);
        d.wait(call).unwrap_err().to_string()
    };
    for id in [&theirs, &foreign] {
        assert!(
            no(id, None).contains("is not an edit of yours"),
            "{}",
            no(id, None)
        );
    }
    assert!(no(&mine, Some(0)).contains("the graph changed"));
    d.engine.step_history(&d.doc, false, None).unwrap();
    assert_eq!(no(&mine, None), format!("{mine} was undone"));
    d.engine.step_history(&d.doc, true, None).unwrap();
    back(&d, &mine);
    // A second time there is nothing left of it, and nothing new is made.
    let revision = d.revision();
    let twice = back(&d, &mine);
    assert!(twice.kept.is_empty() && twice.applied.edit.is_none() && d.revision() == revision);
}

/// What an assistant takes back in its turn is part of the turn: one step with its edits, and no later edit of another.
#[test]
fn taking_back_is_part_of_the_turn() {
    let d = desk("turn");
    let (first, second) = (CoalesceKey::turn("1"), CoalesceKey::turn("2"));
    let by = |turn: &CoalesceKey, ops: Value| {
        let mut tx = transaction(ops);
        tx.coalesce = Some(turn.clone());
        d.engine.edit(&d.doc, tx, None, me()).unwrap().edit.unwrap()
    };
    let undo = |turn: &CoalesceKey, edit: &str| {
        let call = d.engine.undo_edit(
            d.doc.clone(),
            edit.into(),
            None,
            me(),
            Some(turn.clone()),
            false,
        );
        d.wait(call).unwrap().applied.edit.unwrap()
    };
    let old = by(&first, json!([set("n_a:value", "one")]));
    let before = d.graph();
    let new = by(&second, json!([set("n_b:value", "two")]));
    assert_eq!(undo(&second, &old), new, "one step has one id");
    assert_eq!(d.engine.turn_edits(&d.doc, &second), TurnEdits::Newest);
    assert_eq!(d.engine.turn_edits(&d.doc, &first), TurnEdits::Older);
    assert!(d.engine.undo_turn(&d.doc, &second).unwrap().is_some());
    assert_eq!(d.graph(), before, "the whole turn goes with one undo");
    assert!(d.engine.redo_turn(&d.doc, &second).unwrap().is_some());

    // Its own edit of the same turn, and the way back to every revision.
    let (third, start) = (CoalesceKey::turn("3"), d.revision());
    let now = d.graph();
    let edit = by(&third, json!([set("n_c:value", "three"), remove("n_see")]));
    let after = d.graph();
    assert_eq!(undo(&third, &edit), edit);
    assert_eq!(d.graph(), now);
    let at = |revision| {
        d.engine
            .with_session(&d.doc, |s| s.at(revision))
            .unwrap()
            .unwrap()
    };
    assert_eq!((at(start), at(start + 1)), (now.clone(), after));
    d.engine.undo_turn(&d.doc, &third).unwrap();
    assert_eq!(d.graph(), now);
}
