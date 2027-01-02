//! The workflow changes while somebody has a hand on it: an agent, another program or a run that ends edits it, and a drag, a
//! menu or an open list goes on with what it was about.

use super::controls::{Key, WidgetSet};
use super::geometry;
use super::gesture::Gesture;
use super::hit::Hit;
use super::model::{CanvasGraph, Side, Value};
use super::stage::Stage;
use super::untouched_tests::{self as cards, Case, Dir, case};
use super::view::CanvasView;
use gpui_kit::{Bounds, Entity, Modifiers, MouseButton, Pixels, Point, TestAppContext, VisualTestContext, point, px};
use graft_engine::{JobId, NodeRunState, RunEvent};
use graft_graph::{EditOp, GraphDoc, Origin, Scope, Transaction};
use graft_types::NodeId;
use serde_json::{Value as Json, json};

/// Two of everything: what is named `a` stands before what is named `b`, in the workflow and in every list of the canvas.
fn twice() -> GraphDoc {
    let concat = |from: &str| json!({"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": from}}});
    let frame = |rect: [i32; 4], title: &str| json!({"rect": rect, "title": title, "color": "label1"});
    serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {
            "a0": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a"}}}, "a1": concat("a0:value"), "a2": concat("a0:value"),
            "b0": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "b"}}}, "b1": concat("b0:value"), "b2": concat("b0:value"),
        },
        "layout": {"root": {
            "nodes": {
                "a0": {"pos": [0, 0]}, "a1": {"pos": [400, 0]}, "a2": {"pos": [800, 0]},
                "b0": {"pos": [0, 400]}, "b1": {"pos": [400, 400]}, "b2": {"pos": [800, 400]},
            },
            "reroutes": {"ra": [720.0, -60.0], "rb": [720.0, 340.0]},
            "routes": {"a2:parts.0": ["ra"], "b2:parts.0": ["rb"]},
            "frames": {"fa": frame([-400, 0, 300, 200], "A"), "fb": frame([-400, 400, 300, 200], "B"), "fc": frame([-400, 800, 300, 200], "C")},
        }},
    })).unwrap()
}

/// What another client of the engine does.
pub(super) fn outside(v: &mut CanvasView, ops: Json) {
    let ops = ops.as_array().unwrap().iter().map(|op| serde_json::from_value::<EditOp>(op.clone()).expect("an edit")).collect();
    let tx = Transaction { ops, label: None, coalesce: None };
    v.editor.with(|s| s.apply(tx, Origin::Mcp { client: "test".into() }, None)).expect("the edit applies");
}

fn without(nodes: &[&str], frames: &[&str], reroutes: &[&str]) -> Json {
    let root = json!("root");
    let mut ops = Vec::new();
    for (op, ids) in [("remove_reroutes", reroutes), ("remove_frames", frames), ("remove_nodes", nodes)] {
        if !ids.is_empty() {
            ops.push(json!({"op": op, "scope": root, "ids": ids}));
        }
    }
    ops.into()
}

fn all_a() -> Json {
    without(&["a0", "a1", "a2"], &["fa"], &["ra"])
}

fn open(cx: &mut TestAppContext) -> Stage<'_> {
    let mut stage = Stage::open(twice(), None, cx);
    stage.look([300.0, 250.0], 1.0);
    stage
}

fn happens(stage: &mut Stage, ops: &Json) {
    stage.act(|v, _, _| outside(v, ops.clone()));
}

fn at(stage: &Stage, f: impl Fn(&CanvasGraph) -> Point<f32>) -> Point<Pixels> {
    stage.view.read_with(stage.cx, |v, _| v.viewport.to_screen(f(&v.shared.graph.borrow()), v.shared.bounds.get().unwrap()))
}

/// A point that is looked up on the canvas.
type Place = fn(&CanvasGraph) -> Point<f32>;

fn card(g: &CanvasGraph, id: &str) -> Bounds<f32> {
    geometry::node_bounds(&g.nodes[g.find(id).expect("the card") as usize])
}

fn press(stage: &mut Stage, from: Point<Pixels>, by: Point<Pixels>) {
    stage.hover(from);
    stage.cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
    stage.cx.simulate_mouse_move(from + point(by.x / 2.0, by.y / 2.0), Some(MouseButton::Left), Modifiers::default());
    stage.cx.run_until_parked();
}

fn release(stage: &mut Stage, from: Point<Pixels>, by: Point<Pixels>) {
    stage.cx.simulate_mouse_move(from + by, Some(MouseButton::Left), Modifiers::default());
    stage.cx.run_until_parked();
    stage.cx.simulate_mouse_up(from + by, MouseButton::Left, Modifiers::default());
    stage.settle();
}

fn parts(doc: &GraphDoc) -> Json {
    let doc = serde_json::to_value(doc).unwrap();
    json!({"nodes": doc["nodes"], "layout": doc["layout"]})
}

fn busy(stage: &Stage) -> &'static str {
    stage.view.read_with(stage.cx, |v, _| v.gesture.name())
}

/// One drag: where it begins, how far it goes, and what it has hold of.
struct Drag {
    name: &'static str,
    from: Place,
    by: Place,
    own: Json,
}

fn header(g: &CanvasGraph, id: &str) -> Point<f32> {
    card(g, id).origin + point(60.0, 12.0)
}

fn dot(g: &CanvasGraph, id: &str, side: Side, port: &str) -> Point<f32> {
    let node = &g.nodes[g.find(id).unwrap() as usize];
    let (_, i, _) = node.ports().find(|(s, _, p)| *s == side && p.name.as_ref() == port).expect("the row");
    geometry::socket_anchor(node, side, i)
}

fn drags() -> Vec<Drag> {
    let far = |_: &CanvasGraph| point(75.0, 100.0);
    vec![
        Drag { name: "move", from: |g| header(g, "b1"), by: far, own: without(&["b1"], &[], &[]) },
        Drag { name: "move", from: |g| g.reroutes[g.find_reroute("rb").unwrap() as usize].pos, by: far, own: without(&[], &[], &["rb"]) },
        Drag { name: "move", from: |g| g.frames[g.find_frame("fb").unwrap() as usize].bounds.origin + point(40.0, 10.0), by: far, own: without(&[], &["fb"], &[]) },
        Drag { name: "resize", from: |g| g.frames[g.find_frame("fb").unwrap() as usize].bounds.bottom_right(), by: far, own: without(&[], &["fb"], &[]) },
        Drag { name: "resize", from: |g| card(g, "b2").bottom_right() - point(2.0, 2.0), by: far, own: without(&["b2"], &[], &[]) },
        // A new wire, from an output into another card, and one that is taken off its input.
        Drag { name: "wire", from: |g| dot(g, "b1", Side::Output, "text"), by: |g| dot(g, "b2", Side::Input, "parts.0") - dot(g, "b1", Side::Output, "text"), own: without(&["b1"], &[], &[]) },
        Drag { name: "wire", from: |g| dot(g, "b1", Side::Input, "parts.0"), by: |_| point(-80.0, 200.0), own: json!([{"op": "disconnect", "scope": "root", "to": "b1:parts.0"}]) },
    ]
}

/// A drag with `ops` made by somebody else in the middle of it, and the workflow after it.
fn dragged(drag: &Drag, ops: Option<&Json>, cx: &mut TestAppContext) -> (Json, &'static str) {
    let mut stage = open(cx);
    let (from, by) = stage.view.read_with(stage.cx, |v, _| {
        let g = v.shared.graph.borrow();
        ((drag.from)(&g), (drag.by)(&g))
    });
    let from = at(&stage, |_| from);
    let by = point(px(by.x), px(by.y));
    press(&mut stage, from, by);
    assert_eq!(busy(&stage), drag.name, "the press took hold");
    if let Some(ops) = ops {
        happens(&mut stage, ops);
    }
    let held = busy(&stage);
    release(&mut stage, from, by);
    (parts(&stage.doc()), held)
}

#[gpui_kit::test]
fn a_drag_goes_on_with_what_it_has_hold_of(cx: &mut TestAppContext) {
    for (n, drag) in drags().iter().enumerate() {
        let (alone, _) = dragged(drag, None, cx);
        assert_ne!(alone, parts(&twice()), "drag {n} changes something");
        let (outside, held) = dragged(drag, Some(&all_a()), cx);
        assert_eq!(held, drag.name, "drag {n} goes on");
        // The same as the two edits one after the other.
        let mut stage = open(cx);
        happens(&mut stage, &all_a());
        let gone = parts(&stage.doc());
        for (id, node) in gone["nodes"].as_object().unwrap() {
            assert_eq!(outside["layout"]["root"]["nodes"][id], alone["layout"]["root"]["nodes"][id], "drag {n}: {id}");
            assert_eq!(outside["nodes"][id], alone["nodes"][id], "drag {n}: {id}, which was {node}");
        }
        assert_eq!(outside["nodes"].as_object().unwrap().len(), 3);
        for (kind, id) in [("frames", "fb"), ("reroutes", "rb"), ("routes", "b2:parts.0")] {
            assert_eq!(outside["layout"]["root"][kind][id], alone["layout"]["root"][kind][id], "drag {n}: {id}");
        }
    }
}

#[gpui_kit::test]
fn a_drag_ends_when_what_it_has_hold_of_is_gone(cx: &mut TestAppContext) {
    for (n, drag) in drags().iter().enumerate() {
        let (after, held) = dragged(drag, Some(&drag.own), cx);
        assert_eq!(held, "idle", "drag {n} has nothing left to hold");
        let mut stage = open(cx);
        happens(&mut stage, &drag.own);
        assert_eq!(after, parts(&stage.doc()), "drag {n} changes nothing any more");
    }
}

#[gpui_kit::test]
fn of_several_dragged_nodes_the_others_go_on(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    stage.act(|v, _, cx| v.select_all(cx));
    let from = at(&stage, |g| header(g, "b1"));
    let by = point(px(75.0), px(100.0));
    press(&mut stage, from, by);
    happens(&mut stage, &without(&["a0", "b2"], &[], &[]));
    assert_eq!(busy(&stage), "move");
    release(&mut stage, from, by);
    let doc = parts(&stage.doc());
    for (id, was) in [("a1", [400.0, 0.0]), ("a2", [800.0, 0.0]), ("b0", [0.0, 400.0]), ("b1", [400.0, 400.0])] {
        let pos: [f32; 2] = serde_json::from_value(doc["layout"]["root"]["nodes"][id]["pos"].clone()).unwrap();
        assert_eq!([pos[0] - was[0], pos[1] - was[1]], [75.0, 100.0], "{id}");
    }
}

#[gpui_kit::test]
fn a_press_selects_the_node_it_was_on(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let on = at(&stage, |g| header(g, "b1"));
    for (ops, selected) in [(all_a(), vec!["b1"]), (without(&["b1"], &[], &[]), vec![])] {
        stage.hover(on);
        stage.cx.simulate_mouse_down(on, MouseButton::Left, Modifiers::default());
        happens(&mut stage, &ops);
        stage.cx.simulate_mouse_up(on, MouseButton::Left, Modifiers::default());
        stage.settle();
        let ids: Vec<String> = stage.view.read_with(stage.cx, |v, _| v.selected_nodes().iter().map(|id| id.to_string()).collect());
        assert_eq!(ids, selected);
    }
}

#[gpui_kit::test]
fn a_drag_ends_with_the_workflow_it_was_in(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let from = at(&stage, |g| header(g, "b2"));
    let by = point(px(75.0), px(100.0));
    press(&mut stage, from, by);
    // Another client closes the only workflow: a blank one takes its place.
    stage.act(|v, _, cx| {
        let uid = v.active_uid();
        v.close_forced(&[uid], cx);
    });
    assert_eq!(busy(&stage), "idle");
    release(&mut stage, from, by);
    assert!(stage.doc().nodes.is_empty());
}

#[gpui_kit::test]
fn a_drag_stays_where_it_is_when_a_run_ends(cx: &mut TestAppContext) {
    let by = point(px(75.0), px(100.0));
    for id in ["b1", "b2"] {
        let mut stage = open(cx);
        let resize = id == "b2";
        let from = at(&stage, |g| if resize { card(g, id).bottom_right() - point(2.0, 2.0) } else { header(g, id) });
        press(&mut stage, from, by);
        stage.cx.simulate_mouse_move(from + by, Some(MouseButton::Left), Modifiers::default());
        stage.cx.run_until_parked();
        let shown = |stage: &Stage| stage.view.read_with(stage.cx, |v, _| card(&v.shared.graph.borrow(), id));
        let held = shown(&stage);
        stage.act(|v, _, cx| v.refresh(cx));
        assert_eq!(shown(&stage), held, "{id} stays under the pointer");
        // Let go with no further move.
        stage.cx.simulate_mouse_up(from + by, MouseButton::Left, Modifiers::default());
        stage.settle();
        assert_eq!(shown(&stage), held, "{id} is where it was let go");
    }
}

/// A card that a picture pushed down stays down while another is in the hand.
#[gpui_kit::test]
fn the_cards_around_a_drag_stay_where_they_are(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let (width, height) = (256, 256);
    let picture = RunEvent::NodePreview { job: JobId("j".into()), node: "a0".into(), step: 1, width, height, rgb: vec![0; (width * height * 3) as usize] };
    stage.act(|v, _, cx| v.on_run_event(&picture, None, cx));
    stage.act(|v, _, cx| v.on_run_event(&RunEvent::NodeState { job: JobId("j".into()), node: "a0".into(), state: NodeRunState::Done { ms: 1 } }, None, cx));
    let below = |stage: &Stage| stage.view.read_with(stage.cx, |v, _| card(&v.shared.graph.borrow(), "b0"));
    let was = below(&stage);
    assert!(was.origin.y > 400.0, "the picture pushes it down: {was:?}");
    let from = at(&stage, |g| header(g, "b2"));
    press(&mut stage, from, point(px(75.0), px(100.0)));
    stage.act(|v, _, cx| v.refresh(cx));
    assert_eq!(below(&stage), was);
}

// ----- values that are held -----

fn open_cards<'a>(dir: &Dir, cases: &[Case], cx: &'a mut TestAppContext) -> (Entity<CanvasView>, &'a mut VisualTestContext) {
    let (manifest, graph) = cards::files(dir, cases);
    cards::open(graph, manifest, WidgetSet::Rem, cx)
}

fn slider() -> Case {
    case("s", "Float", json!({"slider": {}}), json!({"min": 0.0, "max": 1.0, "step": 0.01}), json!(0.1))
}

fn curve() -> Case {
    case("c", "String", json!({"curve": {}}), json!({}), json!("{\"master\": [[0, 0], [1, 1]]}"))
}

fn value(canvas: &Entity<CanvasView>, node: &str, cx: &mut VisualTestContext) -> Option<Json> {
    let doc = cards::doc(canvas, cx);
    doc.nodes.contains_key(&NodeId::new(node)).then(|| cards::constant(&doc, &Scope::Root, node, "v"))
}

/// Holds the slider or curve of n1, `during` happens, and the hand moves on (or not) and lets go: n1 and n2 after it.
fn held(name: &str, of: fn() -> Case, moves_on: bool, during: impl Fn(&mut CanvasView, &mut gpui_kit::Context<CanvasView>), cx: &mut TestAppContext) -> (Option<Json>, Option<Json>, bool) {
    let dir = Dir::new(name);
    let (canvas, cx) = open_cards(&dir, &[of(), of(), of()], cx);
    let key = cards::key(&canvas, "n1", "v", cx);
    let track = canvas.read_with(cx, |v, _| v.actions.tracks.borrow().get(&key).copied()).expect("a track");
    let on = |f: f32| point(track.origin.x + track.size.width * f, track.origin.y + track.size.height * 0.3);
    cx.simulate_mouse_move(on(0.2), None, Modifiers::default());
    cx.simulate_mouse_down(on(0.2), MouseButton::Left, Modifiers::default());
    cx.simulate_mouse_move(on(0.7), Some(MouseButton::Left), Modifiers::default());
    cx.run_until_parked();
    canvas.update(cx, |v, cx| {
        assert!(!matches!(v.gesture, Gesture::Idle), "the press took hold");
        during(v, cx);
        cx.notify();
    });
    if moves_on {
        // Before the next frame: where the tracks are is what the last one said.
        canvas.update(cx, |v, cx| v.refresh(cx));
        cx.simulate_mouse_move(on(0.7), Some(MouseButton::Left), Modifiers::default());
    }
    cx.run_until_parked();
    let holds = canvas.read_with(cx, |v, _| !matches!(v.gesture, Gesture::Idle));
    cx.simulate_mouse_up(on(0.7), MouseButton::Left, Modifiers::default());
    cards::frames(&canvas, cx);
    (value(&canvas, "n1", cx), value(&canvas, "n2", cx), holds)
}

#[gpui_kit::test]
fn a_held_value_goes_into_its_own_node(cx: &mut TestAppContext) {
    for (name, of) in [("slider", slider as fn() -> Case), ("curve", curve)] {
        let (set, other, _) = held(&format!("{name}-alone"), of, true, |_, _| {}, cx);
        assert_ne!(set, other, "{name}");
        for moves_on in [true, false] {
            let after = held(&format!("{name}-before"), of, moves_on, |v, _| outside(v, without(&["n0"], &[], &[])), cx);
            assert_eq!(after, (set.clone(), other.clone(), true), "{name}, {moves_on}");
        }
        let after = held(&format!("{name}-own"), of, true, |v, _| outside(v, without(&["n1"], &[], &[])), cx);
        assert_eq!(after, (None, other.clone(), false), "{name}");
    }
}

#[gpui_kit::test]
fn a_held_value_survives_the_end_of_a_run(cx: &mut TestAppContext) {
    for (name, of) in [("slider", slider as fn() -> Case), ("curve", curve)] {
        let alone = held(&format!("{name}-still"), of, false, |_, _| {}, cx);
        let after = held(&format!("{name}-run"), of, false, |v, cx| v.refresh(cx), cx);
        assert_eq!(after, alone, "{name}");
    }
}

#[gpui_kit::test]
fn a_curve_keeps_the_channel_that_was_chosen(cx: &mut TestAppContext) {
    let rgb = || case("c", "String", json!({"curve": {"channels": "rgb"}}), json!({}), json!("{}"));
    let dir = Dir::new("channel");
    let (canvas, cx) = open_cards(&dir, &[rgb(), rgb(), rgb()], cx);
    let key = cards::key(&canvas, "n1", "v", cx);
    canvas.update(cx, |v, _| {
        v.actions.curve_channel.borrow_mut().insert(key, 2);
        outside(v, without(&["n0"], &[], &[]));
    });
    cards::frames(&canvas, cx);
    let key = cards::key(&canvas, "n1", "v", cx);
    assert_eq!(canvas.read_with(cx, |v, _| v.actions.curve_channel.borrow().clone()), [(key, 2)].into());
}

// ----- what a run brings -----

fn seed() -> Case {
    case("seed", "Seed", json!({"seed": {}}), json!({}), json!({"mode": "random", "value": 3}))
}

#[gpui_kit::test]
fn the_seed_of_a_run_shows_without_looking_at_the_workflow_anew(cx: &mut TestAppContext) {
    let dir = Dir::new("seeds");
    let (canvas, cx) = open_cards(&dir, &[seed(), slider()], cx);
    let key = cards::key(&canvas, "n0", "v", cx);
    let before = canvas.read_with(cx, |v, _| v.projections);
    let uid = canvas.read_with(cx, |v, _| v.active_uid());
    canvas.update(cx, |v, cx| v.take_run_info(uid, [("n1".to_owned(), json!({"freed": 1}))], [("n0".to_owned(), 4711)], cx));
    cards::frames(&canvas, cx);
    canvas.read_with(cx, |v, _| {
        assert_eq!(v.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].value, Value::Int(4711));
        assert!(v.node_run("n1").is_some_and(|r| r.info.is_some()), "and the hover card has what it tells");
        assert_eq!(v.projections, before, "the workflow was not projected again");
    });
    // It stays when something else does project it.
    canvas.update(cx, |v, cx| v.refresh(cx));
    assert_eq!(canvas.read_with(cx, |v, _| v.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].value.clone()), Value::Int(4711));
    assert_eq!(value(&canvas, "n0", cx), Some(json!({"mode": "random", "value": 3})), "the document keeps its own");
}

#[gpui_kit::test]
fn what_the_pointer_rests_on_stays_lit(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let on = at(&stage, |g| header(g, "b1"));
    stage.hover(on);
    let lit = |stage: &Stage| stage.view.read_with(stage.cx, |v, _| v.hover.node.map(|ix| v.shared.graph.borrow().nodes[ix as usize].id.to_string()));
    assert_eq!(lit(&stage).as_deref(), Some("b1"));
    stage.act(|v, _, cx| v.refresh(cx));
    assert_eq!(lit(&stage).as_deref(), Some("b1"));
    happens(&mut stage, &all_a());
    assert_eq!(lit(&stage).as_deref(), Some("b1"), "by another number");
    happens(&mut stage, &without(&["b1"], &[], &[]));
    assert_eq!(lit(&stage), None);
}

// ----- menus -----

/// Right-clicks there; the menu that opens.
fn menu(stage: &mut Stage, on: Point<Pixels>) -> usize {
    stage.hover(on);
    stage.cx.simulate_mouse_down(on, MouseButton::Right, Modifiers::default());
    stage.cx.simulate_mouse_up(on, MouseButton::Right, Modifiers::default());
    stage.settle();
    stage.view.read_with(stage.cx, |v, _| v.context.as_ref().expect("a menu").levels[0].items.len())
}

fn is_open(stage: &Stage) -> bool {
    stage.view.read_with(stage.cx, |v, _| v.context.is_some())
}

/// Every row of the menu of a card, a wire, a reroute and a frame is pressed after others went: nothing is changed by it.
#[gpui_kit::test]
fn a_menu_acts_on_nothing_once_the_workflow_has_other_parts(cx: &mut TestAppContext) {
    let places: [(&str, Place); 5] = [
        ("a card", |g| header(g, "b1")),
        ("a row", |g| dot(g, "b1", Side::Input, "parts.0") + point(40.0, 0.0)),
        ("a wire", |g| {
            let (a, b) = (dot(g, "b0", Side::Output, "value"), dot(g, "b1", Side::Input, "parts.0"));
            point((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)
        }),
        ("a reroute", |g| g.reroutes[g.find_reroute("rb").unwrap() as usize].pos),
        ("a frame", |g| g.frames[g.find_frame("fb").unwrap() as usize].bounds.origin + point(40.0, 10.0)),
    ];
    let mut wrong = Vec::new();
    for (name, place) in places {
        let rows = {
            let mut stage = open(cx);
            let on = at(&stage, place);
            if name == "a wire" {
                let bounds = stage.view.read_with(stage.cx, |v, _| v.shared.bounds.get().unwrap());
                assert!(stage.view.read_with(stage.cx, |v, _| matches!(v.hit_at(on, bounds), Hit::Wire(_))), "a wire is there");
            }
            menu(&mut stage, on)
        };
        for row in 0..rows {
            let mut stage = open(cx);
            let on = at(&stage, place);
            menu(&mut stage, on);
            let command = stage.view.read_with(stage.cx, |v, _| v.context.as_ref().unwrap().levels[0].items[row]);
            happens(&mut stage, &without(&["a1"], &["fa"], &["ra"]));
            let after = parts(&stage.doc());
            let open = is_open(&stage);
            stage.act(|v, window, cx| v.run_row(0, row, window, cx));
            if parts(&stage.doc()) != after {
                wrong.push(format!("{name}: {command:?} changed something"));
            } else if open {
                wrong.push(format!("{name}: {command:?} was still there"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[gpui_kit::test]
fn a_menu_stays_while_the_parts_are_the_same(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let on = at(&stage, |g| header(g, "b1"));
    menu(&mut stage, on);
    stage.act(|v, _, cx| v.refresh(cx));
    assert!(is_open(&stage));
    happens(&mut stage, &json!([{"op": "set_input", "scope": "root", "to": "a0:value", "value": "other"}]));
    assert!(is_open(&stage), "a value is no part");
    happens(&mut stage, &json!([{"op": "disconnect", "scope": "root", "to": "a1:parts.0"}]));
    assert!(!is_open(&stage), "a wire is");
    // The canvas has the keyboard again.
    stage.cx.simulate_keystrokes("ctrl-a");
    stage.settle();
    assert_eq!(stage.view.read_with(stage.cx, |v, _| v.selected_nodes().len()), 6);
}

/// Add Node names the node types by their place in the catalog.
#[gpui_kit::test]
fn a_menu_closes_when_the_node_types_are_others(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let on = at(&stage, |_| point(200.0, 250.0));
    menu(&mut stage, on);
    stage.act(|v, _, cx| v.take_catalog(v.editor.catalog().clone(), cx));
    assert!(!is_open(&stage));
}

/// The fix a menu offers is the one it applies, also when a run has failed meanwhile with a fix of its own.
#[gpui_kit::test]
fn a_menu_with_a_fix_closes_when_the_node_has_another(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let fail = |message: &str, value: &str| {
        let fix = json!({"ops": [{"op": "set_input", "scope": "root", "to": "b0:value", "value": value}], "label": message});
        RunEvent::JobFinished {
            job: JobId(message.into()),
            status: graft_engine::JobStatus::Failed,
            outputs: Vec::new(),
            error: Some(serde_json::from_value(json!({"node": "b0", "kind": "invalid_input", "message": message, "fix": fix})).expect("an error")),
        }
    };
    stage.act(|v, _, cx| v.on_run_event(&fail("one", "1"), None, cx));
    let on = at(&stage, |g| header(g, "b0"));
    menu(&mut stage, on);
    stage.act(|v, _, cx| v.on_run_event(&fail("two", "2"), None, cx));
    let before = parts(&stage.doc());
    stage.act(|v, window, cx| v.run_row(0, 0, window, cx));
    assert_eq!(parts(&stage.doc()), before);
    assert!(!is_open(&stage));
}

// ----- option lists -----

fn select() -> Case {
    case("s", "String", json!({"select": {}}), json!({"choices": ["a", "b"]}), json!("a"))
}

/// Opens the list of n1, `ops` happen, and the second option is picked with the keyboard.
fn picked(name: &str, ops: Json, cx: &mut TestAppContext) -> (bool, Option<Key>, [Option<Json>; 3]) {
    let dir = Dir::new(name);
    let (canvas, cx) = open_cards(&dir, &[select(), select(), select()], cx);
    let key = cards::key(&canvas, "n1", "v", cx);
    canvas.update_in(cx, |v, window, cx| v.toggle_menu(key, window, cx));
    cards::frames(&canvas, cx);
    canvas.update(cx, |v, cx| {
        outside(v, ops);
        cx.notify();
    });
    cards::frames(&canvas, cx);
    let (open, lit) = canvas.read_with(cx, |v, _| (v.menu.is_some(), v.actions.menu_open.get()));
    cx.simulate_keystrokes("down enter");
    cards::frames(&canvas, cx);
    if !open {
        // The canvas has the keyboard again.
        cx.simulate_keystrokes("ctrl-a");
        cards::frames(&canvas, cx);
        assert!(!canvas.read_with(cx, |v, _| v.selected_nodes().is_empty()));
    }
    (open, lit, ["n0", "n1", "n2"].map(|n| value(&canvas, n, cx)))
}

#[gpui_kit::test]
fn an_open_list_follows_its_row_or_closes(cx: &mut TestAppContext) {
    let (a, b) = (Some(json!("a")), Some(json!("b")));
    assert_eq!(picked("list-before", without(&["n0"], &[], &[]), cx), (true, Some((0, 0)), [None, b, a.clone()]));
    assert_eq!(picked("list-own", without(&["n1"], &[], &[]), cx), (false, None, [a.clone(), None, a.clone()]));
    assert_eq!(picked("list-all", without(&["n0", "n1"], &[], &[]), cx), (false, None, [None, None, a]));
}

// ----- data on the wires -----

#[gpui_kit::test]
fn a_copy_shows_no_dashes_of_the_other_workflow(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let job = JobId("j".into());
    stage.act(|v, _, cx| {
        v.on_run_event(&RunEvent::JobStarted { job: job.clone() }, None, cx);
        v.on_run_event(&RunEvent::NodeState { job: job.clone(), node: "a1".into(), state: NodeRunState::Done { ms: 1 } }, None, cx);
        v.on_run_event(&RunEvent::NodeState { job: job.clone(), node: "b1".into(), state: NodeRunState::Running { step: 0, total: 0, activity: String::new() } }, None, cx);
    });
    let flowing = |stage: &Stage| stage.view.read_with(stage.cx, |v, _| v.living.flowing().len());
    assert_eq!(flowing(&stage), 1);
    let first = stage.view.read_with(stage.cx, |v, _| v.flows.active);
    stage.act(|v, _, cx| v.open_workflow(twice(), None, cx));
    assert_eq!(flowing(&stage), 0, "the copy is at rest");
    stage.act(|v, _, cx| v.activate_workflow(first, cx));
    assert_eq!(flowing(&stage), 1, "and the other one still runs");
}
