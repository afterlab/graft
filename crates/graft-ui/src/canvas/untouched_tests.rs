//! Looking at a workflow never changes it: every widget kind is drawn in gpui's test window over
//! values a one-line field, a rounded number or an option list cannot show, and the document must
//! stay as it was loaded until somebody types.

use std::path::PathBuf;

use gpui_kit::component::Root;
use gpui_kit::component::select::SelectEvent;
use gpui_kit::component::slider::{SliderEvent, SliderValue};
use gpui_kit::{AppContext as _, ClipboardItem, Entity, TestAppContext, VisualTestContext, px, size};
use graft_graph::{EditOp, GraphDoc, Input, Origin, Scope, Transaction};
use graft_types::{InPortRef, NodeId, NoteId, PortName, SubgraphId};
use serde_json::{Value as Json, json};

use super::controls::number::Spot;
use super::controls::{Key, WidgetSet, WidgetState, tall_text};
use super::model::Value;
use super::view::{CanvasOptions, CanvasView};
use super::viewport::Viewport;

/// Line breaks of both kinds, a blank line, a tab, U+2028 and a line break at the end.
const LINES: &str = "[Ada]\nAda - red\r\n\r\n[Bo]\tBo\u{2028}green\n";

/// A colour as data of a test workflow (put together, since the interface itself has no raw colours).
const COLOUR: &str = concat!("#", "ff3b30aa");

/// A window that holds every test node at 100 %.
const WINDOW: (f32, f32) = (2600.0, 2400.0);

/// A folder of its own for one test, removed at the end.
pub(super) struct Dir(pub(super) PathBuf);

impl Dir {
    pub(super) fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-untouched-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temporary folder");
        Dir(dir)
    }

    pub(super) fn write(&self, name: &str, json: &Json) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, json.to_string()).expect("written");
        path
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// One input of a test node: what its port declares and the constant the document holds.
pub(super) struct Case {
    name: &'static str,
    ty: &'static str,
    widget: Json,
    constraints: Json,
    value: Json,
}

pub(super) fn case(name: &'static str, ty: &'static str, widget: Json, constraints: Json, value: Json) -> Case {
    Case { name, ty, widget, constraints, value }
}

/// Every widget kind with values its control cannot show as they are.
fn cases() -> Vec<Case> {
    let none = || json!({});
    let range = |min: f64, max: f64, step: f64| json!({"min": min, "max": max, "step": step});
    let cols = json!([{"name": "lora", "cell": {"model": {"kind": "lora"}}}, {"name": "weight", "cell": {"number": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 1.0}}}]);
    vec![
        case("text", "String", json!({"text": {}}), none(), json!(LINES)),
        case("text by type", "String", Json::Null, none(), json!("one\ntwo")),
        case("text with a tab", "String", Json::Null, none(), json!("one\ttwo")),
        case("text declared multiline", "String", json!({"text": {}}), json!({"multiline": true}), json!(LINES)),
        case("prompt", "String", json!({"prompt": {}}), json!({"multiline": true}), json!(LINES)),
        case("prompt by type", "String", Json::Null, json!({"multiline": true}), json!(LINES)),
        case("number, long decimals", "Float", json!({"number": {}}), range(0.0, 10.0, 0.01), json!(0.123456789)),
        case("number by type, long decimals", "Float", Json::Null, none(), json!(7.123456789)),
        case("number out of range", "Float", json!({"number": {}}), range(0.0, 10.0, 0.01), json!(5000.5)),
        case("whole number out of range", "Int", json!({"number": {}}), range(0.0, 10.0, 1.0), json!(5000)),
        case("whole number with a fraction", "Int", json!({"number": {}}), none(), json!(7.6)),
        case("slider, long decimals", "Float", json!({"slider": {}}), range(0.0, 1.0, 0.01), json!(0.123456789)),
        case("slider, one decimal", "Float", json!({"slider": {}}), range(0.0, 1.0, 0.1), json!(0.1)),
        case("slider out of range", "Float", json!({"slider": {}}), range(0.0, 1.0, 0.01), json!(3.5)),
        case("select, unknown choice", "String", json!({"select": {}}), json!({"choices": ["a", "b"]}), json!("gone")),
        case("select, choice with a line break", "String", json!({"select": {}}), json!({"choices": ["a", "b\nc"]}), json!("b\nc")),
        case("toggle", "Bool", json!({"toggle": {}}), none(), json!("yes")),
        case("seed", "Seed", json!({"seed": {}}), none(), json!({"mode": "random", "value": 9007199254740991_u64, "start": 3})),
        case("seed out of range", "Seed", json!({"seed": {}}), none(), json!({"mode": "fixed", "value": 1152921504606846976_u64})),
        case("seed as a bare number", "Seed", json!({"seed": {}}), none(), json!(9223372036854775807_u64)),
        case("colour by name", "String", json!({"color": {}}), none(), json!("tomato\t")),
        case("colour with a line break", "String", json!({"color": {}}), none(), json!(format!("{COLOUR}\n"))),
        case("file", "File<application/octet-stream>", json!({"file": {"extensions": ["bin"]}}), none(), json!({"path": "in/a\tb\nc.bin", "sha256": "00"})),
        case("image file", "File<image/png>", json!({"file": {"extensions": ["png"]}}), none(), json!({"path": "in/a\tb\nc.png", "sha256": "00"})),
        case("mask", "File<image/png>", json!({"mask_painter": {}}), none(), json!({"path": "in/a\nmask.png"})),
        case("curve", "String", json!({"curve": {}}), none(), json!("{\n\t\"master\": [[0, 0.1234567891], [1, 1]]\n}")),
        case("pose", "String", json!({"pose": {}}), none(), json!("{\n\t\"people\": []\n}")),
        case("boxes", "String", json!({"bbox": {"single": false}}), none(), json!("0.123456789,0.2,0.3,0.4;\n0.5,0.5,0.6,0.6")),
        case("points", "String", json!({"points": {}}), none(), json!("0.123456789,0.2;\n0.5,0.5")),
        case("crop", "Int", json!({"crop": {}}), range(0.0, 100.0, 8.0), json!(12345)),
        case("model", "ModelFile<lora>", json!({"model": {"kind": "lora"}}), none(), json!({"name": "a\tb\nc.safetensors", "sha256": null, "kind": "lora"})),
        case("rows out of range", "String", json!({"repeat_rows": {"columns": cols.clone()}}), none(), json!("[{\"lora\": null, \"weight\": 7.123456789}, {\"lora\": null}]")),
        case("rows", "String", json!({"repeat_rows": {"columns": cols}}), none(), json!("[\n\t{\"lora\": null, \"weight\": 0.123456789}\n]")),
    ]
}

/// A development manifest with one node type per case, and a document with one node of each.
pub(super) fn files(dir: &Dir, cases: &[Case]) -> (PathBuf, PathBuf) {
    let (mut specs, mut nodes, mut places) = (Vec::new(), json!({}), json!({}));
    for (i, c) in cases.iter().enumerate() {
        let mut port = json!({"name": "v", "ty": c.ty, "optional": true, "constraints": c.constraints});
        if !c.widget.is_null() {
            port["widget"] = c.widget.clone();
        }
        specs.push(json!({"id": format!("Case{i}"), "version": "1.0", "title": c.name, "category": "test", "inputs": [port], "outputs": [], "implementations": []}));
        nodes[format!("n{i}")] = json!({"type": format!("test.cases@1.0/Case{i}"), "inputs": {"v": {"value": c.value}}});
        places[format!("n{i}")] = json!({"pos": [(i % 6) * 320, (i / 6) * 320]});
    }
    let manifest = json!({
        "manifest_version": graft_types::MANIFEST_VERSION, "name": "test.cases", "version": "0.1.0", "title": "Cases",
        "license": "", "sdk": "*", "nodes": specs, "manifest_hash": "",
    });
    let doc = json!({
        "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000001", "meta": {"title": "Cases"},
        "nodes": nodes, "layout": {"root": {"nodes": places}},
    });
    (dir.write("manifest.json", &manifest), dir.write("cases.graft", &doc))
}

/// The canvas over a graph file in a test window that shows all of it at 100 %.
pub(super) fn open<'a>(graph: PathBuf, manifest: PathBuf, widgets: WidgetSet, cx: &'a mut TestAppContext) -> (Entity<CanvasView>, &'a mut VisualTestContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
    });
    let mut canvas = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let options = CanvasOptions { graph: Some(graph), manifests: vec![manifest], zoom: Some(1.0), widgets, ..CanvasOptions::default() };
        let view = cx.new(|cx| CanvasView::with_engine(options, None, cx));
        canvas = Some(view.clone());
        Root::new(view, window, cx)
    });
    cx.simulate_resize(size(px(WINDOW.0), px(WINDOW.1)));
    let canvas = canvas.expect("the window made its canvas");
    // The resize settles first: it moves the view with the window's centre.
    frames(&canvas, cx);
    look(&canvas, 1.0, cx);
    (canvas, cx)
}

/// Shows the whole scope at this zoom for a few frames.
pub(super) fn look(canvas: &Entity<CanvasView>, zoom: f32, cx: &mut VisualTestContext) {
    canvas.update(cx, |v, _| {
        let centre = v.content_bounds().map(|b| b.center()).unwrap_or_default();
        v.viewport = Viewport { center: centre, zoom };
        v.pending_fit = false;
    });
    frames(canvas, cx);
}

pub(super) fn frames(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) {
    for _ in 0..4 {
        canvas.update(cx, |_, cx| cx.notify());
        cx.run_until_parked();
    }
}

pub(super) fn doc(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> GraphDoc {
    canvas.read_with(cx, |v, _| (*v.editor.doc()).clone())
}

/// What a document constant holds.
pub(super) fn constant(doc: &GraphDoc, scope: &Scope, node: &str, port: &str) -> Json {
    match doc.node(scope, &NodeId::new(node)).and_then(|n| n.inputs.get(&PortName::new(port))) {
        Some(Input::Const { value }) => value.clone(),
        other => panic!("{node}.{port} holds no constant: {other:?}"),
    }
}

/// The cases whose constant is no longer what the file holds.
fn changed(cases: &[Case], now: &GraphDoc) -> Vec<String> {
    let value = |i: usize| constant(now, &Scope::Root, &format!("n{i}"), "v");
    cases.iter().enumerate().filter(|(i, c)| value(*i) != c.value).map(|(i, c)| format!("{}: {} became {}", c.name, c.value, value(i))).collect()
}

/// No edit, no undo entry, no "unsaved" mark.
fn assert_untouched(canvas: &Entity<CanvasView>, loaded: &GraphDoc, cx: &mut VisualTestContext) {
    canvas.read_with(cx, |v, _| {
        assert_eq!(*v.editor.doc(), *loaded);
        assert_eq!(v.editor.history().undo.len(), 0, "an undo entry nobody made");
        assert!(!v.editor.is_dirty(), "marked unsaved after only looking");
    });
}

fn looking_changes_nothing(name: &str, set: WidgetSet, cx: &mut TestAppContext) {
    let dir = Dir::new(name);
    let cases = cases();
    let (manifest, graph) = files(&dir, &cases);
    let (canvas, cx) = open(graph, manifest, set, cx);
    assert_eq!(changed(&cases, &doc(&canvas, cx)), Vec::<String>::new(), "drawing the cards edited the document");
}

#[gpui_kit::test]
fn drawing_a_card_edits_nothing(cx: &mut TestAppContext) {
    looking_changes_nothing("rem", WidgetSet::Rem, cx);
}

#[gpui_kit::test]
fn drawing_the_kit_controls_edits_nothing(cx: &mut TestAppContext) {
    looking_changes_nothing("kit", WidgetSet::Kit, cx);
}

/// The cases of these names only.
fn pick(names: &[&str]) -> Vec<Case> {
    let found: Vec<Case> = cases().into_iter().filter(|c| names.contains(&c.name)).collect();
    assert_eq!(found.len(), names.len());
    found
}

fn open_cases<'a>(name: &str, cases: &[Case], cx: &'a mut TestAppContext) -> (Dir, Entity<CanvasView>, &'a mut VisualTestContext) {
    let dir = Dir::new(name);
    let (manifest, graph) = files(&dir, cases);
    let (canvas, cx) = open(graph, manifest, WidgetSet::Rem, cx);
    (dir, canvas, cx)
}

/// The row of input `port` of `node` in the scope on screen.
pub(super) fn key(canvas: &Entity<CanvasView>, node: &str, port: &str, cx: &mut VisualTestContext) -> Key {
    canvas.read_with(cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let ix = graph.find(node).expect("the node is on screen");
        let input = graph.nodes[ix as usize].inputs.iter().position(|r| r.port.name.as_ref() == port).expect("the input has a row");
        (ix, input as u16)
    })
}

/// Puts the cursor into a field, at a byte of its text.
pub(super) fn put_cursor(canvas: &Entity<CanvasView>, key: Key, at: usize, cx: &mut VisualTestContext) {
    canvas.update_in(cx, |v, window, cx| v.widgets.focus(key, window, cx));
    frames(canvas, cx);
    let state = canvas.read_with(cx, |v, _| v.widgets.state(key));
    cx.update(|_, cx| match state {
        Some(WidgetState::Input(s)) => s.update(cx, |s, cx| s.set_selected_range(at..at, cx)),
        Some(WidgetState::Area(s)) => s.update(cx, |s, cx| s.set_selected_range(at..at, cx)),
        _ => panic!("the row has no text field"),
    });
    frames(canvas, cx);
}

pub(super) fn leave_field(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) {
    canvas.update_in(cx, |v, window, cx| window.focus(&v.focus, cx));
    frames(canvas, cx);
}

/// The text a row's field shows.
pub(super) fn shown(canvas: &Entity<CanvasView>, key: Key, cx: &mut VisualTestContext) -> String {
    let state = canvas.read_with(cx, |v, _| v.widgets.state(key));
    cx.update(|_, cx| match state {
        Some(WidgetState::Input(s)) => s.read(cx).value().to_string(),
        Some(WidgetState::Area(s)) => s.read(cx).value().to_string(),
        _ => panic!("the row has no text field"),
    })
}

pub(super) fn undo_entries(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> usize {
    canvas.read_with(cx, |v, _| v.editor.history().undo.len())
}

/// An edit from outside the canvas (an agent).
pub(super) fn agent_sets(canvas: &Entity<CanvasView>, node: &str, port: &str, value: Json, cx: &mut VisualTestContext) {
    canvas.update(cx, |v, cx| {
        let to = InPortRef { node: NodeId::new(node), port: PortName::new(port) };
        let op = EditOp::SetInput { scope: v.editor.scope().clone(), to, value };
        let tx = Transaction { ops: vec![op], label: None, coalesce: None };
        v.editor.with(|s| s.apply(tx, Origin::Mcp { client: "test".into() }, None)).expect("the edit applies");
        cx.notify();
    });
    frames(canvas, cx);
}

/// Focus, blur, every level of detail and a node dragged out of view and back: no edit.
#[gpui_kit::test]
fn focus_and_zoom_edit_nothing(cx: &mut TestAppContext) {
    let cases = cases();
    let (_dir, canvas, cx) = open_cases("focus", &cases, cx);
    let loaded = doc(&canvas, cx);
    for i in 0..cases.len() {
        let at = key(&canvas, &format!("n{i}"), "v", cx);
        canvas.update_in(cx, |v, window, cx| v.widgets.focus(at, window, cx));
        frames(&canvas, cx);
        leave_field(&canvas, cx);
    }
    for zoom in [0.5, 0.1, 2.0, 0.6, 1.0] {
        look(&canvas, zoom, cx);
    }
    assert_untouched(&canvas, &loaded, cx);
}

/// Opens the field of a number without cells; what it holds then.
pub(super) fn open_number(canvas: &Entity<CanvasView>, at: Key, cx: &mut VisualTestContext) -> String {
    canvas.update_in(cx, |v, window, cx| v.edit_number(Spot::slider(at), window, cx));
    frames(canvas, cx);
    number_text(canvas, cx).expect("the field is open")
}

/// The text of the open number field.
pub(super) fn number_text(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> Option<String> {
    canvas.read_with(cx, |v, cx| v.actions.numbers.text(cx))
}

/// Opens the field of every number on screen and closes it again in every way, with the view zoomed meanwhile:
/// nothing is written, whatever the document holds and however it is shown.
fn looking_at_numbers_edits_nothing(name: &str, set: WidgetSet, cx: &mut TestAppContext) {
    let dir = Dir::new(name);
    let (manifest, graph) = files(&dir, &cases());
    let (canvas, cx) = open(graph, manifest, set, cx);
    let loaded = doc(&canvas, cx);
    let spots = canvas.read_with(cx, |v, _| v.number_spots());
    // The kit draws its own fields for all but sliders and cells.
    let fields = if set == WidgetSet::Rem { 9 } else { 0 };
    assert_eq!(spots.len(), 3 + 3 + fields, "three sliders, three number cells, and the numbers without a slider");
    for spot in spots {
        for way in ["enter", "escape", "tab", "shift-tab", "left enter", "ctrl-a enter", "ctrl-enter", "leave", "zoom", "far"] {
            look(&canvas, 1.0, cx);
            canvas.update_in(cx, |v, window, cx| v.edit_number(spot, window, cx));
            frames(&canvas, cx);
            assert!(number_text(&canvas, cx).is_some(), "{spot:?} opens");
            match way {
                "leave" => leave_field(&canvas, cx),
                "zoom" | "far" => {
                    for zoom in if way == "zoom" { [0.6, 2.0] } else { [0.45, 0.1] } {
                        look(&canvas, zoom, cx);
                    }
                    leave_field(&canvas, cx);
                }
                keys => {
                    cx.simulate_keystrokes(keys);
                    frames(&canvas, cx);
                    leave_field(&canvas, cx);
                }
            }
            assert_eq!(number_text(&canvas, cx), None, "{way} closes it");
            assert_untouched(&canvas, &loaded, cx);
        }
    }
}

#[gpui_kit::test]
fn looking_at_a_number_edits_nothing(cx: &mut TestAppContext) {
    looking_at_numbers_edits_nothing("numbers", WidgetSet::Rem, cx);
}

#[gpui_kit::test]
fn looking_at_a_number_of_the_kit_edits_nothing(cx: &mut TestAppContext) {
    looking_at_numbers_edits_nothing("numbers-kit", WidgetSet::Kit, cx);
}

/// A slider's number starts from all its digits, and one more typed digit changes that digit only. A value that
/// was changed elsewhere meanwhile shows in the open field, and is not written back by it.
#[gpui_kit::test]
fn a_slider_number_keeps_its_digits(cx: &mut TestAppContext) {
    let cases = pick(&["slider, long decimals", "slider out of range"]);
    let (_dir, canvas, cx) = open_cases("slider-digits", &cases, cx);
    let value = |node: &str, cx: &mut VisualTestContext| constant(&doc(&canvas, cx), &Scope::Root, node, "v");
    let open = |node: &str, cx: &mut VisualTestContext| {
        let spot = Spot::slider(key(&canvas, node, "v", cx));
        canvas.update_in(cx, |v, window, cx| v.edit_number(spot, window, cx));
        frames(&canvas, cx);
        number_text(&canvas, cx).expect("the field is open")
    };
    assert_eq!(open("n0", cx), "0.123456789");
    cx.simulate_keystrokes("end");
    cx.simulate_input("1");
    cx.simulate_keystrokes("enter");
    frames(&canvas, cx);
    assert_eq!((value("n0", cx), undo_entries(&canvas, cx)), (json!(0.1234567891), 1));

    open("n0", cx);
    agent_sets(&canvas, "n0", "v", json!(0.987654321), cx);
    assert_eq!(number_text(&canvas, cx).as_deref(), Some("0.987654321"), "the open field follows");
    cx.simulate_keystrokes("enter");
    frames(&canvas, cx);
    assert_eq!((value("n0", cx), undo_entries(&canvas, cx)), (json!(0.987654321), 2));

    // Typed text stays while the value changes elsewhere, and is what is kept.
    open("n0", cx);
    cx.simulate_input("0.5");
    agent_sets(&canvas, "n0", "v", json!(0.25), cx);
    assert_eq!(number_text(&canvas, cx).as_deref(), Some("0.5"));
    cx.simulate_keystrokes("enter");
    frames(&canvas, cx);
    assert_eq!(value("n0", cx), json!(0.5));

    // A document past the limit shows the limit and keeps its own value until the limit itself is typed.
    assert_eq!(open("n1", cx), "1.00");
    cx.simulate_keystrokes("enter");
    frames(&canvas, cx);
    assert_eq!(value("n1", cx), json!(3.5));
    open("n1", cx);
    cx.simulate_input("1");
    cx.simulate_keystrokes("enter");
    frames(&canvas, cx);
    assert_eq!(value("n1", cx), json!(1.0));
}

/// A default with several lines stays a default: a new node's card writes no constant.
#[gpui_kit::test]
fn a_default_with_lines_is_not_written(cx: &mut TestAppContext) {
    let dir = Dir::new("default");
    let cases = pick(&["text declared multiline"]);
    let (manifest, graph) = files(&dir, &cases);
    let read = |p: &PathBuf| serde_json::from_str::<Json>(&std::fs::read_to_string(p).expect("read")).expect("json");
    let (mut m, mut g) = (read(&manifest), read(&graph));
    m["nodes"][0]["inputs"][0]["default"] = json!(LINES);
    g["nodes"]["n0"]["inputs"] = json!({});
    let (canvas, cx) = open(dir.write("cases.graft", &g), dir.write("manifest.json", &m), WidgetSet::Rem, cx);
    let loaded = doc(&canvas, cx);
    let at = key(&canvas, "n0", "v", cx);
    assert_eq!(shown(&canvas, at, cx), LINES);
    put_cursor(&canvas, at, 0, cx);
    leave_field(&canvas, cx);
    assert_untouched(&canvas, &loaded, cx);
}

/// Typing in the middle of a text changes that place only, as one undo step.
#[gpui_kit::test]
fn typing_keeps_the_rest_of_the_text(cx: &mut TestAppContext) {
    let names = ["text", "text declared multiline", "prompt", "prompt by type", "file", "boxes", "points"];
    let cases = pick(&names);
    let (_dir, canvas, cx) = open_cases("typing", &cases, cx);
    let loaded = doc(&canvas, cx);
    for (i, c) in cases.iter().enumerate() {
        let text = c.value.get("path").unwrap_or(&c.value).as_str().expect("a text").to_owned();
        let at = key(&canvas, &format!("n{i}"), "v", cx);
        // Behind the first line break: typing there must leave every other character alone.
        let cursor = text.find('\n').expect("a line break") + 1;
        put_cursor(&canvas, at, cursor, cx);
        cx.simulate_input("x");
        frames(&canvas, cx);
        cx.simulate_input("y");
        frames(&canvas, cx);
        leave_field(&canvas, cx);
        let want = format!("{}xy{}", &text[..cursor], &text[cursor..]);
        let now = constant(&doc(&canvas, cx), &Scope::Root, &format!("n{i}"), "v");
        assert_eq!(now.get("path").unwrap_or(&now), &json!(want), "{}", c.name);
        assert_eq!(undo_entries(&canvas, cx), 1, "{}: one visit is one step", c.name);
        let edited = doc(&canvas, cx);
        assert_eq!(GraphDoc::load(&edited.to_json_pretty()).expect("loads"), edited, "{}: saved and opened again", c.name);
        canvas.update(cx, |v, cx| v.undo(cx));
        frames(&canvas, cx);
        assert_eq!(doc(&canvas, cx), loaded, "{}: undo brings the text back", c.name);
        assert_eq!(shown(&canvas, at, cx), text, "{}: and the field shows it", c.name);
    }
}

/// Several lines pasted into a one-line String keep their line breaks, and the row grows.
#[gpui_kit::test]
fn pasted_lines_stay_lines(cx: &mut TestAppContext) {
    let mut cases = pick(&["text by type"]);
    cases[0].value = json!("start end");
    let (_dir, canvas, cx) = open_cases("paste", &cases, cx);
    let at = key(&canvas, "n0", "v", cx);
    let tall = |cx: &mut VisualTestContext| {
        canvas.read_with(cx, |v, _| {
            let graph = v.shared.graph.borrow();
            let row = &graph.nodes[at.0 as usize].inputs[at.1 as usize];
            tall_text(row.widget.as_ref().expect("a field"), &row.value)
        })
    };
    let value = |cx: &mut VisualTestContext| constant(&doc(&canvas, cx), &Scope::Root, "n0", "v");

    put_cursor(&canvas, at, 6, cx);
    cx.write_to_clipboard(ClipboardItem::new_string("one \n".into()));
    cx.simulate_keystrokes("secondary-v");
    frames(&canvas, cx);
    assert_eq!(value(cx), json!("start one end"), "one line with a line break at its end is one line");
    assert!(!tall(cx));

    cx.write_to_clipboard(ClipboardItem::new_string("a\r\nb\tc\n".into()));
    cx.simulate_keystrokes("secondary-v");
    frames(&canvas, cx);
    assert_eq!(value(cx), json!("start one a\r\nb\tc\nend"));
    assert!(tall(cx), "the row shows several lines now");
    cx.simulate_input("z");
    frames(&canvas, cx);
    assert_eq!(value(cx), json!("start one a\r\nb\tc\nzend"), "typing goes on behind the paste");
}

/// An undo or an agent's edit while the cursor is in a field is not typed back by the field.
#[gpui_kit::test]
fn a_focused_field_follows_the_document(cx: &mut TestAppContext) {
    let cases = pick(&["text", "prompt", "number, long decimals", "seed"]);
    let (_dir, canvas, cx) = open_cases("follow", &cases, cx);
    let edits = [json!("two\nlines"), json!("other\nlines"), json!(0.987654321), json!({"mode": "random", "value": 5})];
    for (i, next) in edits.into_iter().enumerate() {
        let node = format!("n{i}");
        let at = key(&canvas, &node, "v", cx);
        if i < 2 {
            put_cursor(&canvas, at, 0, cx);
        } else {
            open_number(&canvas, at, cx);
        }
        let before = undo_entries(&canvas, cx);
        agent_sets(&canvas, &node, "v", next.clone(), cx);
        assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, &node, "v"), next);
        assert_eq!(undo_entries(&canvas, cx), before + 1, "{}: only the agent's edit", cases[i].name);
        canvas.update(cx, |v, cx| v.undo(cx));
        frames(&canvas, cx);
        assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, &node, "v"), cases[i].value, "undo holds with the cursor in the field");
    }
    let at = key(&canvas, "n0", "v", cx);
    assert_eq!(shown(&canvas, at, cx), LINES);
}

/// A seed row shows the seed of the last run; that is no edit, with or without the cursor in it.
#[gpui_kit::test]
fn a_shown_run_seed_is_not_written(cx: &mut TestAppContext) {
    let cases = pick(&["seed"]);
    let (_dir, canvas, cx) = open_cases("seed", &cases, cx);
    let loaded = doc(&canvas, cx);
    let at = key(&canvas, "n0", "v", cx);
    open_number(&canvas, at, cx);
    canvas.update(cx, |v, cx| {
        v.shared.graph.borrow_mut().nodes[at.0 as usize].inputs[at.1 as usize].value = Value::Int(77);
        cx.notify();
    });
    frames(&canvas, cx);
    assert_eq!(number_text(&canvas, cx).as_deref(), Some("77"));
    leave_field(&canvas, cx);
    assert_untouched(&canvas, &loaded, cx);
}

/// A number field shows the digits it holds, keeps the ones typed and holds typed numbers in range.
#[gpui_kit::test]
fn typed_numbers_keep_their_digits(cx: &mut TestAppContext) {
    let cases = pick(&["number, long decimals", "number out of range"]);
    let (_dir, canvas, cx) = open_cases("digits", &cases, cx);
    let value = |node: &str, cx: &mut VisualTestContext| constant(&doc(&canvas, cx), &Scope::Root, node, "v");
    let at = key(&canvas, "n0", "v", cx);
    assert_eq!(open_number(&canvas, at, cx), "0.123456789");
    cx.simulate_keystrokes("end");
    cx.simulate_input("1");
    frames(&canvas, cx);
    leave_field(&canvas, cx);
    assert_eq!(value("n0", cx), json!(0.1234567891));

    let at = key(&canvas, "n1", "v", cx);
    open_number(&canvas, at, cx);
    cx.simulate_input("7");
    cx.simulate_keystrokes("enter");
    frames(&canvas, cx);
    assert_eq!(value("n1", cx), json!(7.0));
    open_number(&canvas, at, cx);
    cx.simulate_input("700");
    frames(&canvas, cx);
    leave_field(&canvas, cx);
    assert_eq!((value("n1", cx), open_number(&canvas, at, cx)), (json!(10.0), "10.00".to_owned()));
}

/// A value the document refuses is reported once and stays out.
#[gpui_kit::test]
fn a_refused_value_stays_out(cx: &mut TestAppContext) {
    let mut cases = pick(&["colour with a line break"]);
    cases[0].value = json!(COLOUR);
    let (_dir, canvas, cx) = open_cases("refused", &cases, cx);
    let loaded = doc(&canvas, cx);
    let at = key(&canvas, "n0", "v", cx);
    put_cursor(&canvas, at, COLOUR.len(), cx);
    cx.simulate_input("z");
    frames(&canvas, cx);
    let notices = canvas.read_with(cx, |v, _| v.notice_seq);
    assert!(notices > 0, "the refusal is shown");
    frames(&canvas, cx);
    leave_field(&canvas, cx);
    assert_eq!(canvas.read_with(cx, |v, _| v.notice_seq), notices, "and not again");
    assert_untouched(&canvas, &loaded, cx);
}

/// The kit's slider and select write what the user picks (and only then: see the test above).
#[gpui_kit::test]
fn the_kit_controls_still_write_a_pick(cx: &mut TestAppContext) {
    let dir = Dir::new("pick");
    let cases = pick(&["slider, long decimals", "select, choice with a line break"]);
    let (manifest, graph) = files(&dir, &cases);
    let (canvas, cx) = open(graph, manifest, WidgetSet::Kit, cx);
    let keys = [key(&canvas, "n0", "v", cx), key(&canvas, "n1", "v", cx)];
    let states = canvas.read_with(cx, |v, _| keys.map(|k| v.widgets.state(k)));
    cx.update(|window, cx| {
        let [Some(WidgetState::Slider(slider)), Some(WidgetState::Select(select))] = states else { panic!("the kit's own controls") };
        slider.update(cx, |s, cx| {
            s.set_value(0.5, window, cx);
            cx.emit(SliderEvent::Change(SliderValue::Single(0.5)));
        });
        select.update(cx, |s, cx| {
            s.set_selected_index(Some(gpui_kit::component::IndexPath::new(0)), window, cx);
            cx.emit(SelectEvent::Confirm(Some("a".into())));
        });
    });
    frames(&canvas, cx);
    let now = doc(&canvas, cx);
    assert_eq!(constant(&now, &Scope::Root, "n0", "v"), json!(0.5));
    assert_eq!(constant(&now, &Scope::Root, "n1", "v"), json!("a"));
}

/// Opening and closing the title field or a note's editor saves nothing, whatever the text holds and
/// whoever changed it meanwhile.
#[gpui_kit::test]
fn titles_and_notes_are_saved_only_when_typed(cx: &mut TestAppContext) {
    let dir = Dir::new("titles");
    let cases = pick(&["toggle"]);
    let (manifest, graph) = files(&dir, &cases);
    let mut g: Json = serde_json::from_str(&std::fs::read_to_string(&graph).expect("read")).expect("json");
    g["nodes"]["n0"]["title"] = json!(" Two\nlines ");
    g["layout"]["root"]["notes"] = json!({"note1": {"rect": [0, 400, 240, 160], "text": LINES, "color": "label1"}});
    g["layout"]["root"]["frames"] = json!({"f1": {"rect": [-40, -80, 500, 300], "title": "Frame\ntitle", "color": "label1"}});
    let (canvas, cx) = open(dir.write("cases.graft", &g), manifest, WidgetSet::Rem, cx);
    let loaded = doc(&canvas, cx);
    canvas.update(cx, |v, cx| v.select_all(cx));
    canvas.update_in(cx, |v, window, cx| v.open_rename(window, cx));
    frames(&canvas, cx);
    assert!(canvas.read_with(cx, |v, _| v.rename.is_some()), "the title field is open");
    cx.simulate_keystrokes("enter");
    frames(&canvas, cx);
    assert!(canvas.read_with(cx, |v, _| v.rename.is_none()), "enter closes it");
    canvas.update_in(cx, |v, window, cx| v.open_frame_rename(0, window, cx));
    frames(&canvas, cx);
    cx.simulate_keystrokes("enter");
    frames(&canvas, cx);

    let note = NoteId::new("note1");
    canvas.update_in(cx, |v, window, cx| v.open_note_editor(&note, window, cx));
    frames(&canvas, cx);
    canvas.update_in(cx, |v, window, cx| v.close_note_editor(true, window, cx));
    frames(&canvas, cx);
    assert_untouched(&canvas, &loaded, cx);

    // Typed in, a note keeps the rest of its text.
    canvas.update_in(cx, |v, window, cx| v.open_note_editor(&note, window, cx));
    frames(&canvas, cx);
    cx.simulate_input("x");
    canvas.update_in(cx, |v, window, cx| v.close_note_editor(true, window, cx));
    frames(&canvas, cx);
    let now = doc(&canvas, cx);
    let text = &now.scope_layout(&Scope::Root).expect("a layout").notes[&note].text;
    assert_eq!(*text, format!("x{LINES}"));
}

/// A picker inside a subgraph: looked at from both scopes and at every zoom, its choice changed,
/// saved and opened again, the lookup texts are the ones that were loaded.
#[gpui_kit::test]
fn a_picker_keeps_its_lookup_texts(cx: &mut TestAppContext) {
    let dir = Dir::new("picker");
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins/graft-utils/graft-plugin.json");
    let presets = "[Ada]\nAda - red coat\n\n[Bo]\nBo - green hat";
    let fallback = "Ada - red coat\nBo - green hat";
    let body = json!({
        "title": "Picker",
        "inputs": [{"name": "who", "label": "Who", "type": "String", "default": "Any", "widget": {"select": {}}, "constraints": {"choices": ["Any", "Ada", "Bo"]}}],
        "outputs": [{"name": "line", "type": "String", "from": "n_pick:text"}],
        "nodes": {
            "n_lookup": {"type": "graft.utils@1.0/TagSelector", "inputs": {"trigger_word": {"from": "$in:who"}, "presets": {"value": presets}, "default_value": {"value": fallback}}},
            "n_pick": {"type": "graft.utils@1.0/DynamicString", "inputs": {"text_list": {"from": "n_lookup:text"}, "seed": {"value": {"mode": "fixed", "value": 3}}}},
        },
    });
    let graph = dir.write(
        "picker.graft",
        &json!({
            "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000002", "meta": {"title": "Picker"},
            "nodes": {"n_call": {"type": "@sub/sg_picker", "inputs": {"who": {"value": "Bo"}}}},
            "subgraphs": {"sg_picker": body},
        }),
    );
    let inside = Scope::Subgraph(SubgraphId::new("sg_picker"));
    let texts = |canvas: &Entity<CanvasView>, cx: &mut VisualTestContext| {
        let now = doc(canvas, cx);
        ["presets", "default_value"].map(|port| constant(&now, &inside, "n_lookup", port))
    };
    let walk = |canvas: &Entity<CanvasView>, cx: &mut VisualTestContext| {
        for scope in [inside.clone(), Scope::Root, inside.clone()] {
            canvas.update(cx, |v, cx| v.show_scope(scope, cx));
            for zoom in [1.0, 0.5, 0.1, 1.5] {
                look(canvas, zoom, cx);
            }
        }
        let at = key(canvas, "n_lookup", "presets", cx);
        assert_eq!(shown(canvas, at, cx), presets);
        put_cursor(canvas, at, 0, cx);
        leave_field(canvas, cx);
    };
    let path = graph.clone();
    let (canvas, cx) = open(graph, manifest.clone(), WidgetSet::Rem, cx);
    let loaded = doc(&canvas, cx);
    walk(&canvas, cx);
    assert_untouched(&canvas, &loaded, cx);

    // Another choice on the call node, then save and open the file again.
    canvas.update(cx, |v, cx| v.show_scope(Scope::Root, cx));
    look(&canvas, 1.0, cx);
    let at = key(&canvas, "n_call", "who", cx);
    canvas.update_in(cx, |v, window, cx| v.set_value(at, Value::Choice(1), window, cx));
    walk(&canvas, cx);
    assert_eq!(undo_entries(&canvas, cx), 1, "the choice is the only edit");
    assert_eq!(texts(&canvas, cx), [json!(presets), json!(fallback)]);
    let saved = canvas.read_with(cx, |v, _| v.editor.doc().to_json_pretty());
    std::fs::write(&path, saved).expect("saved");

    let mut next = cx.cx.clone();
    let (canvas, cx) = open(path, manifest, WidgetSet::Rem, &mut next);
    let reopened = doc(&canvas, cx);
    walk(&canvas, cx);
    assert_untouched(&canvas, &reopened, cx);
    assert_eq!(texts(&canvas, cx), [json!(presets), json!(fallback)]);
    assert_eq!(constant(&reopened, &Scope::Root, "n_call", "who"), json!("Ada"));
}
