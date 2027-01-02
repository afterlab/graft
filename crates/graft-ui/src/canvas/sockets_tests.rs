//! The sockets of a subgraph on its inputs and outputs cards and on the cards that call it, driven in a test
//! window.

use super::model::Side::{Input, Output};
use super::project::{INPUTS_ID, OUTPUTS_ID};
use super::sockets::SubSocket;
use super::stage::Stage;
use gpui_kit::{KeyUpEvent, Keystroke, TestAppContext};
use graft_graph::{GraphDoc, Scope};
use graft_types::{NodeId, PortName, SubgraphId};
use serde_json::{Value, json};

/// "Join" with one input, called twice; inside, the second part and a number are free.
fn doc() -> GraphDoc {
    let call = json!({"type": "@sub/sg_join", "inputs": {"first": {"from": "n_a:value"}}});
    serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {
            "n_a": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a"}}},
            "n_one": call, "n_two": call,
            "n_read": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "n_one:text"}}},
        },
        "subgraphs": {"sg_join": {"title": "Join",
            "inputs": [{"name": "first", "type": "String"}],
            "outputs": [{"name": "text", "type": "String", "from": "n_join:text"}],
            "nodes": {
                "n_join": {"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": "$in:first"}}},
                "n_other": {"type": "graft.std@1.0/Compare", "inputs": {}},
            }}},
        "layout": {
            "root": {"nodes": {"n_a": {"pos": [0, 0]}, "n_one": {"pos": [400, 0]}, "n_two": {"pos": [400, 400]}, "n_read": {"pos": [800, 0]}}},
            "sg_join": {"nodes": {"$in": {"pos": [0, 0]}, "n_join": {"pos": [400, 0]}, "n_other": {"pos": [400, 400]}, "$out": {"pos": [800, 0]}}},
        },
    })).unwrap()
}

fn join() -> SubgraphId {
    SubgraphId::new("sg_join")
}

/// The window with the inside of "Join" on screen.
fn inside(cx: &mut TestAppContext) -> Stage<'_> {
    let mut stage = Stage::open(doc(), None, cx);
    stage.act(|v, _, cx| {
        v.editor.open_scope(Scope::Subgraph(join()));
        v.refresh(cx);
    });
    stage.look([500.0, 250.0], 1.0);
    stage
}

fn interface(stage: &Stage) -> Value {
    serde_json::to_value(&stage.doc().subgraphs[&join()]).unwrap()
}

fn names(stage: &Stage, side: &str) -> Vec<String> {
    interface(stage)[side].as_array().into_iter().flatten().map(|p| p["name"].as_str().unwrap().to_owned()).collect()
}

fn inner(stage: &Stage, node: &str) -> Value {
    serde_json::to_value(&stage.doc().subgraphs[&join()].nodes[&NodeId::new(node)].inputs).unwrap()
}

#[gpui_kit::test]
fn both_cards_end_with_a_plus_row(cx: &mut TestAppContext) {
    let stage = inside(cx);
    assert_eq!(stage.rows(INPUTS_ID, Output), ["first", "+"]);
    assert_eq!(stage.rows(OUTPUTS_ID, Input), ["text", "+"]);
}

/// A wire dragged from an input to the inputs card, and from an output to the outputs card, makes the socket.
#[gpui_kit::test]
fn a_wire_dropped_on_a_card_makes_the_socket(cx: &mut TestAppContext) {
    let mut stage = inside(cx);
    let before = stage.doc();
    let (from, to) = (stage.row("n_other", Input, "op"), stage.row(INPUTS_ID, Output, "+"));
    let (a, b) = (stage.dot(from), stage.line(to));
    stage.drag(a, b);
    assert_eq!(names(&stage, "inputs"), ["first", "op"]);
    assert_eq!(inner(&stage, "n_other")["op"], json!({"from": "$in:op"}));
    let port = &interface(&stage)["inputs"][1];
    assert_eq!((&port["type"], &port["default"]), (&json!("String"), &json!("eq")));
    assert!(port["constraints"]["choices"].as_array().is_some_and(|c| c.len() == 6), "the call card shows the same list: {port}");
    stage.undo();
    assert_eq!(stage.doc(), before, "one step");

    let (from, to) = (stage.row("n_other", Output, "result"), stage.row(OUTPUTS_ID, Input, "+"));
    let (a, b) = (stage.dot(from), stage.line(to));
    stage.drag(a, b);
    assert_eq!(names(&stage, "outputs"), ["text", "result"]);
    assert_eq!(interface(&stage)["outputs"][1]["from"], json!("n_other:result"));
    assert_eq!(stage.rows(OUTPUTS_ID, Input), ["text", "result", "+"]);
    stage.undo();
    assert_eq!(stage.doc(), before);

    // The other way round: from the "+" row to the input.
    let (from, to) = (stage.row(INPUTS_ID, Output, "+"), stage.row("n_other", Input, "a"));
    let (a, b) = (stage.dot(from), stage.dot(to));
    stage.drag(a, b);
    assert_eq!(names(&stage, "inputs"), ["first", "a"]);
    assert_eq!(inner(&stage, "n_other")["a"], json!({"from": "$in:a"}));
}

/// One socket feeds several inner ports, and the wires of both cards can be drawn, replaced and taken off.
#[gpui_kit::test]
fn the_cards_wires_work_like_any_nodes(cx: &mut TestAppContext) {
    let mut stage = inside(cx);
    let (first, part) = (stage.row(INPUTS_ID, Output, "first"), stage.row("n_join", Input, "parts.1"));
    let (a, b) = (stage.dot(first), stage.dot(part));
    stage.drag(a, b);
    assert_eq!(inner(&stage, "n_join"), json!({"parts.0": {"from": "$in:first"}, "parts.1": {"from": "$in:first"}}));

    // Off: pulled out of the outputs card and dropped on the empty canvas.
    let text = stage.dot(stage.row(OUTPUTS_ID, Input, "text"));
    let empty = gpui_kit::point(text.x - gpui_kit::px(60.0), text.y + gpui_kit::px(300.0));
    stage.drag(text, empty);
    assert!(interface(&stage)["outputs"][0].get("from").is_none(), "{}", interface(&stage)["outputs"][0]);
    assert_eq!(names(&stage, "outputs"), ["text"], "the socket stays");
    stage.act(|v, window, cx| v.close_palette(window, cx));

    // On again, from the node to the card and by replacing from the card itself.
    let from = stage.dot(stage.row("n_join", Output, "text"));
    stage.drag(from, text);
    assert_eq!(interface(&stage)["outputs"][0]["from"], json!("n_join:text"));
    let first = stage.dot(stage.row(INPUTS_ID, Output, "first"));
    stage.drag(first, text);
    assert_eq!(interface(&stage)["outputs"][0]["from"], json!("$in:first"), "a wire from card to card");
}

/// The click on the "+" row lists the free ports and the types.
#[gpui_kit::test]
fn the_plus_row_lists_free_ports_and_types(cx: &mut TestAppContext) {
    let mut stage = inside(cx);
    let plus = stage.line(stage.row(INPUTS_ID, Output, "+"));
    stage.click(plus);
    let listed = stage.act(|v, _, _| {
        assert!(v.context.is_some(), "the menu is open");
        let c = v.choices(&join(), true);
        c.nodes.iter().map(|n| (n.title.clone(), n.ports.iter().map(|p| (p.label.clone(), p.needed)).collect::<Vec<_>>())).collect::<Vec<_>>()
    });
    let compare = &listed.iter().find(|(t, _)| t == "Compare").unwrap().1;
    assert_eq!(compare.iter().filter(|(_, needed)| *needed).count(), 2, "a and b need a value: {compare:?}");
    assert!(listed.iter().any(|(t, ports)| t == "String Concat" && ports.len() == 2), "the first free part and the separator: {listed:?}");
    stage.act(|v, _, cx| v.add_socket_of_type(true, 1, cx));
    assert_eq!(names(&stage, "inputs"), ["first", "integer"]);
    assert_eq!(interface(&stage)["inputs"][1]["type"], json!("Int"));
    let before = stage.doc();
    stage.act(|v, _, cx| {
        v.load_choices(Some(&join()));
        let c = v.choices[1].as_ref().unwrap();
        let n = c.nodes.iter().position(|n| n.title == "String Concat").unwrap();
        v.add_socket_for(true, n as u16, 0, cx);
    });
    assert_eq!(inner(&stage, "n_join")["parts.1"], json!({"from": "$in:part"}));
    stage.undo();
    assert_eq!(stage.doc(), before);
}

/// A socket in use asks first and says who loses a wire; Escape keeps it, Enter removes it, one undo
/// restores it.
#[gpui_kit::test]
fn removing_a_socket_in_use_asks_first(cx: &mut TestAppContext) {
    let mut stage = inside(cx);
    let before = stage.doc();
    let row = stage.row(INPUTS_ID, Output, "first");
    let line = stage.line(row);
    stage.hover(line);
    let cross = stage.cross(row);
    stage.click(cross);
    stage.settle();
    let asked = |stage: &mut Stage| stage.cx.update(|window, cx| crate::dialog::asked(window, cx));
    let (title, losses) = asked(&mut stage).expect("a question");
    assert_eq!(title, "Remove the input First?");
    assert_eq!(losses.len(), 4, "{losses:?}");
    assert_eq!(losses.iter().filter(|l| l.starts_with("Join in ") && l.ends_with("loses 1 wire")).count(), 2, "{losses:?}");
    assert_eq!(losses[2], "Inside the subgraph, 1 wire goes");
    assert_eq!(stage.doc(), before, "nothing happened yet");
    stage.cx.simulate_keystrokes("escape");
    stage.settle();
    assert!(asked(&mut stage).is_none());
    assert_eq!(stage.doc(), before);

    stage.hover(line);
    stage.click(cross);
    stage.settle();
    // The keyboard is on Remove; a button is pressed when the key comes up.
    stage.cx.simulate_keystrokes("enter");
    stage.cx.simulate_event(KeyUpEvent { keystroke: Keystroke::parse("enter").unwrap() });
    stage.settle();
    assert_eq!(names(&stage, "inputs"), Vec::<String>::new());
    let root = stage.doc();
    for call in ["n_one", "n_two"] {
        assert!(root.nodes[&NodeId::new(call)].inputs.is_empty(), "{call}");
    }
    stage.undo();
    assert_eq!(stage.doc(), before, "one undo brings everything back");
}

/// Alt+I steps through the sockets, Alt+Up and Alt+Down move one, F2 renames it, Delete removes it.
#[gpui_kit::test]
fn the_keyboard_reaches_every_socket(cx: &mut TestAppContext) {
    let mut stage = inside(cx);
    stage.act(|v, window, cx| {
        v.load_choices(Some(&join()));
        v.add_socket_of_type(true, 1, cx);
        v.socket = None;
        window.focus(&v.focus, cx);
    });
    assert_eq!(names(&stage, "inputs"), ["first", "integer"]);
    let lit = |stage: &Stage| stage.view.read_with(stage.cx, |v, _| v.socket.as_ref().map(|s| (s.input, s.name.to_string())));
    let mut seen = Vec::new();
    for _ in 0..5 {
        stage.cx.simulate_keystrokes("alt-i");
        stage.settle();
        seen.push(lit(&stage).unwrap());
    }
    let want = [(true, "first"), (true, "integer"), (true, "+"), (false, "text"), (false, "+")].map(|(i, n)| (i, n.to_owned()));
    assert_eq!(seen, want);
    stage.cx.simulate_keystrokes("alt-i alt-down");
    stage.settle();
    assert_eq!(names(&stage, "inputs"), ["integer", "first"]);
    assert_eq!(lit(&stage), Some((true, "first".to_owned())), "it stays lit");
    stage.cx.simulate_keystrokes("alt-up alt-down alt-i alt-i");
    stage.settle();
    assert_eq!(lit(&stage), Some((false, "text".to_owned())));
    stage.act(|v, _, _| v.socket = Some(SubSocket { sg: join(), input: true, name: PortName::new("integer") }));
    stage.cx.simulate_keystrokes("delete");
    stage.settle();
    assert_eq!(names(&stage, "inputs"), ["first"], "nothing was wired to it: it goes at once");
}

/// The card that calls the subgraph has the same commands; every call follows.
#[gpui_kit::test]
fn the_call_card_changes_the_sockets_too(cx: &mut TestAppContext) {
    let mut stage = Stage::open(doc(), None, cx);
    stage.look([500.0, 300.0], 1.0);
    let row = stage.row("n_one", Input, "first");
    let items = stage.act(|v, _, _| v.socket_items(row).len());
    assert_eq!(items, 5, "rename, control, up, down, remove");
    let socket = SubSocket { sg: join(), input: true, name: PortName::new("first") };
    stage.act(|v, _, cx| v.rename_socket(&socket, "Opening line".into(), cx));
    for call in ["n_one", "n_two"] {
        assert_eq!(stage.rows(call, Input), ["opening_line"], "{call}");
        let inputs = serde_json::to_value(&stage.doc().nodes[&NodeId::new(call)].inputs).unwrap();
        assert_eq!(inputs, json!({"opening_line": {"from": "n_a:value"}}), "{call}");
    }
}

/// A subgraph a Retry runs keeps the sockets Retry needs, and the notice says why.
#[gpui_kit::test]
fn a_socket_a_flow_node_needs_is_refused_with_the_reason(cx: &mut TestAppContext) {
    let doc = serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {"n_retry": {"type": "graft.flow@1.0/Retry", "props": {"body": "sg_join"}, "inputs": {}}},
        "subgraphs": {"sg_join": {"title": "Try",
            "inputs": [{"name": "attempt", "type": "Int"}, {"name": "seed", "type": "Seed"}],
            "outputs": [{"name": "accept", "type": "Bool"}], "nodes": {}}}})).unwrap();
    let mut stage = Stage::open(doc, None, cx);
    let before = stage.doc();
    let socket = SubSocket { sg: join(), input: false, name: PortName::new("accept") };
    stage.act(|v, window, cx| v.remove_socket(socket, window, cx));
    assert_eq!(stage.doc(), before);
    let said = stage.view.read_with(stage.cx, |v, _| v.notice.clone().unwrap_or_default().to_string());
    assert!(said.contains("Retry reads this output"), "{said}");
}
