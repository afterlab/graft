//! The control of a subgraph input, set in a drawn window: from a blank String input to a dropdown with named
//! options, and every later change of them.

use super::model::{Side, Value};
use super::project::{INPUTS_ID, OUTPUTS_ID};
use super::socket_control::Shown;
use super::sockets::SubSocket;
use super::stage::Stage;
use gpui_kit::{ClipboardItem, TestAppContext};
use graft_graph::{GraphDoc, Scope};
use graft_types::{NodeId, PortName, SubgraphId};
use serde_json::{Value as Json, json};

/// "Pick" with one String input, called twice.
fn doc() -> GraphDoc {
    let call = |v: Json| json!({"type": "@sub/sg_pick", "inputs": v});
    serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {"n_one": call(json!({"text": {"value": "Bo"}})), "n_two": call(json!({}))},
        "subgraphs": {"sg_pick": {"title": "Pick",
            "inputs": [{"name": "text", "type": "String", "default": ""}],
            "outputs": [{"name": "text", "type": "String", "from": "n_join:text"}],
            "nodes": {"n_join": {"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": "$in:text"}}}}}},
        "layout": {"root": {"nodes": {"n_one": {"pos": [0, 0]}, "n_two": {"pos": [400, 0]}}},
            "sg_pick": {"nodes": {"$in": {"pos": [0, 0]}, "n_join": {"pos": [400, 0]}, "$out": {"pos": [800, 0]}}}},
    })).unwrap()
}

fn pick() -> SubgraphId {
    SubgraphId::new("sg_pick")
}

fn port(stage: &Stage) -> Json {
    serde_json::to_value(&stage.doc().subgraphs[&pick()].inputs[0]).unwrap()
}

fn open(stage: &mut Stage) {
    let name = stage.doc().subgraphs[&pick()].inputs[0].name.clone();
    stage.act(|v, window, cx| v.open_control(SubSocket { sg: pick(), input: true, name }, window, cx));
}

fn keys(stage: &mut Stage, keys: &str) {
    stage.cx.simulate_keystrokes(keys);
    stage.settle();
}

fn typed(stage: &mut Stage, text: &str) {
    stage.cx.simulate_input(text);
    stage.settle();
}

fn notes(stage: &mut Stage) -> Result<Vec<String>, String> {
    stage.act(|v, _, cx| v.control_notes(cx))
}

fn value(stage: &Stage, node: &str) -> Value {
    stage.view.read_with(stage.cx, |v, _| {
        let graph = v.shared.graph.borrow();
        graph.nodes[graph.find(node).unwrap() as usize].inputs[0].value.clone()
    })
}

/// A dropdown typed from nothing: the options one after the other, Enter between them, Ctrl+Enter at the end.
fn three(stage: &mut Stage) {
    open(stage);
    stage.act(|v, window, cx| v.show_as(Shown::Dropdown, window, cx));
    typed(stage, "Ada");
    keys(stage, "enter");
    typed(stage, "Bo");
    keys(stage, "enter");
    typed(stage, "Random");
    keys(stage, "ctrl-enter");
}

#[gpui_kit::test]
fn a_dropdown_is_typed_in_the_window(cx: &mut TestAppContext) {
    let mut stage = Stage::open(doc(), None, cx);
    stage.look([300.0, 100.0], 1.0);
    let before = stage.doc();
    three(&mut stage);
    assert_eq!(port(&stage), json!({"name": "text", "type": "String", "default": "Ada", "widget": {"select": {}}, "constraints": {"choices": ["Ada", "Bo", "Random"]}}));
    // Every call shows it at once, with the value it has or the default.
    assert_eq!((value(&stage, "n_one"), value(&stage, "n_two")), (Value::Choice(1), Value::Choice(0)));
    let after = stage.doc();
    stage.undo();
    assert_eq!(stage.doc(), before, "one step");
    stage.redo();
    assert_eq!(stage.doc(), after);
    // Looking at it and applying nothing adds no step.
    open(&mut stage);
    keys(&mut stage, "ctrl-enter");
    stage.undo();
    assert_eq!(stage.doc(), before);
}

#[gpui_kit::test]
fn it_opens_from_the_socket_and_from_the_call_card(cx: &mut TestAppContext) {
    let mut stage = Stage::open(doc(), None, cx);
    let row = stage.row("n_one", Side::Input, "text");
    let offers = |stage: &mut Stage, row| stage.act(|v, _, _| v.text_socket(row).is_some() && v.socket_items(row).iter().any(|c| c.label() == "Text or Dropdown…"));
    assert!(offers(&mut stage, row));
    stage.act(|v, _, cx| {
        v.editor.open_scope(Scope::Subgraph(pick()));
        v.refresh(cx);
    });
    let row = stage.row(INPUTS_ID, Side::Output, "text");
    assert!(offers(&mut stage, row));
    let out = stage.row(OUTPUTS_ID, Side::Input, "text");
    assert!(!offers(&mut stage, out), "an output has no control");
}

#[gpui_kit::test]
fn mistakes_are_said_while_typing(cx: &mut TestAppContext) {
    let mut stage = Stage::open(doc(), None, cx);
    let before = stage.doc();
    open(&mut stage);
    stage.act(|v, window, cx| v.show_as(Shown::Dropdown, window, cx));
    assert_eq!(notes(&mut stage), Err("Option 1 has no name.".into()));
    typed(&mut stage, "Ada");
    keys(&mut stage, "enter");
    typed(&mut stage, "Ada");
    assert_eq!(notes(&mut stage), Err("There are two options called “Ada”.".into()));
    keys(&mut stage, "ctrl-enter");
    assert_eq!(stage.doc(), before, "nothing is applied");
    typed(&mut stage, "m");
    assert!(notes(&mut stage).is_ok());
    // Options were typed: Escape asks, and Discard closes.
    keys(&mut stage, "escape");
    assert!(stage.view.read_with(stage.cx, |v, _| v.control.as_ref().is_some_and(|d| d.held.is_asking())));
    let discard = stage.cx.debug_bounds("socket-control-discard-typed").expect("Discard").center();
    stage.cx.simulate_click(discard, Default::default());
    stage.settle();
    assert!(stage.view.read_with(stage.cx, |v, _| v.control.is_none()));
    assert_eq!(stage.doc(), before);
}

#[gpui_kit::test]
fn removing_and_renaming_say_what_changes_first(cx: &mut TestAppContext) {
    let mut stage = Stage::open(doc(), None, cx);
    three(&mut stage);
    let before = stage.doc();
    open(&mut stage);
    // "Ada", the default, goes; the first one left takes over.
    stage.act(|v, window, cx| v.remove_option(0, window, cx));
    let said = notes(&mut stage).unwrap();
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(said[0].ends_with("uses the default: “Ada” becomes “Bo”."), "{said:?}");
    // "Bo" is renamed: the call that has it follows.
    stage.act(|v, window, cx| {
        v.add_option(None, window, cx);
        v.remove_option(2, window, cx);
        v.remove_option(1, window, cx);
    });
    keys(&mut stage, "end");
    typed(&mut stage, ", the \"second\" 零");
    let said = notes(&mut stage).unwrap();
    assert!(said.iter().any(|l| l.contains("has “Bo”: it follows to “Bo, the \"second\" 零”.")), "{said:?}");
    keys(&mut stage, "ctrl-enter");
    assert_eq!(port(&stage)["constraints"]["choices"], json!(["Bo, the \"second\" 零"]));
    assert_eq!(stage.doc().nodes[&NodeId::new("n_one")].inputs[&PortName::new("text")], serde_json::from_value(json!({"value": "Bo, the \"second\" 零"})).unwrap());
    stage.undo();
    assert_eq!(stage.doc(), before);
    // "Bo" is removed while a call has it.
    open(&mut stage);
    stage.act(|v, window, cx| v.remove_option(1, window, cx));
    let said = notes(&mut stage).unwrap();
    assert!(said[0].ends_with("has “Bo”: it becomes the default, “Ada”."), "{said:?}");
    keys(&mut stage, "ctrl-enter");
    assert_eq!(value(&stage, "n_one"), Value::Choice(0));
}

#[gpui_kit::test]
fn options_are_put_in_order_and_given_a_default(cx: &mut TestAppContext) {
    let mut stage = Stage::open(doc(), None, cx);
    three(&mut stage);
    open(&mut stage);
    stage.act(|v, window, cx| {
        v.remove_option(0, window, cx);
        v.default_option(1, cx);
    });
    keys(&mut stage, "alt-down");
    keys(&mut stage, "ctrl-enter");
    assert_eq!((&port(&stage)["default"], &port(&stage)["constraints"]["choices"]), (&json!("Random"), &json!(["Random", "Bo"])));
    assert_eq!(value(&stage, "n_one"), Value::Choice(1), "the order changes no value");
}

#[gpui_kit::test]
fn a_pasted_list_is_one_option_per_line(cx: &mut TestAppContext) {
    let mut stage = Stage::open(doc(), None, cx);
    open(&mut stage);
    stage.act(|v, window, cx| v.show_as(Shown::Dropdown, window, cx));
    stage.cx.write_to_clipboard(ClipboardItem::new_string("Ada, \"the first\"\r\n\r\nBo\tB\n名前\n".into()));
    keys(&mut stage, "ctrl-v");
    keys(&mut stage, "ctrl-enter");
    assert_eq!(port(&stage)["constraints"]["choices"], json!(["Ada, \"the first\"", "Bo B", "名前"]));
}

/// A value that is none of the options is shown as what it is, and nothing but a pick replaces it.
#[gpui_kit::test]
fn an_unknown_value_is_shown_as_such(cx: &mut TestAppContext) {
    let mut d = doc();
    d.nodes.get_mut(&NodeId::new("n_one")).unwrap().inputs.insert(PortName::new("text"), serde_json::from_value(json!({"value": "Zoe"})).unwrap());
    let mut stage = Stage::open(d, None, cx);
    stage.look([300.0, 100.0], 1.0);
    open(&mut stage);
    stage.act(|v, window, cx| v.show_as(Shown::Dropdown, window, cx));
    typed(&mut stage, "Ada");
    let said = notes(&mut stage).unwrap();
    assert!(said.iter().any(|l| l.contains("has “Zoe”, which is not an option: it stays until you pick one.")), "{said:?}");
    keys(&mut stage, "ctrl-enter");
    stage.look([300.0, 100.0], 2.0);
    assert_eq!(value(&stage, "n_one"), Value::Text("Zoe".into()));
    let shown = stage.view.read_with(stage.cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let row = &graph.nodes[graph.find("n_one").unwrap() as usize].inputs[0];
        row.value.display(row.widget.as_ref()).to_string()
    });
    assert_eq!(shown, "Zoe (not an option)");
    assert_eq!(stage.doc().nodes[&NodeId::new("n_one")].inputs[&PortName::new("text")], serde_json::from_value(json!({"value": "Zoe"})).unwrap());
}
