//! Editing on the cards, as a person does it: with the pointer, the wheel and the keyboard.

use gpui_kit::{Bounds, Entity, Modifiers, Pixels, Point, ScrollDelta, ScrollEvent, TestAppContext, TouchPhase, VisualTestContext, point, px, size};
use graft_graph::Scope;
use serde_json::{Value as Json, json};

use super::controls::{Key, WidgetSet};
use super::geometry;
use super::controls::{WidgetState, number::Spot};
use super::field_keys::Field;
use super::untouched_tests::{Case, Dir, case, constant, doc, files, frames, key, leave_field, look, number_text, open, put_cursor, undo_entries};
use super::view::CanvasView;

/// The canvas over one node per case, in a window of this size.
fn canvas<'a>(name: &str, cases: Vec<Case>, window: (f32, f32), cx: &'a mut TestAppContext) -> (Entity<CanvasView>, &'a mut VisualTestContext) {
    let dir = Dir::new(name);
    let (manifest, graph) = files(&dir, &cases);
    let (canvas, cx) = open(graph, manifest, WidgetSet::Rem, cx);
    cx.simulate_resize(size(px(window.0), px(window.1)));
    frames(&canvas, cx);
    look(&canvas, 1.0, cx);
    (canvas, cx)
}

/// Where the control of a row is on screen.
fn control(canvas: &Entity<CanvasView>, at: Key, cx: &mut VisualTestContext) -> Bounds<Pixels> {
    canvas.read_with(cx, |v, _| {
        let graph = v.shared.graph.borrow();
        v.viewport.rect_to_screen(geometry::control_rect(&graph.nodes[at.0 as usize], at.1 as usize), v.shared.bounds.get().expect("drawn"))
    })
}

fn wheel(at: Point<Pixels>, lines: f32, modifiers: Modifiers, cx: &mut VisualTestContext) {
    cx.simulate_event(ScrollEvent { position: at, delta: ScrollDelta::Lines(point(0.0, lines)), modifiers, touch_phase: TouchPhase::Moved, source: Default::default() });
}

/// The frames after a wheel notch, once its zoom has eased in.
fn eased(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) {
    cx.executor().advance_clock(std::time::Duration::from_millis(200));
    frames(canvas, cx);
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("choice {i}")).collect()
}

#[gpui_kit::test]
fn a_dropdown_of_200_choices_scrolls_and_leaves_the_canvas_alone(cx: &mut TestAppContext) {
    let choices = case("choice", "String", Json::Null, json!({"choices": names(200)}), json!("choice 3"));
    let (canvas, cx) = canvas("dropdown", vec![choices], (1000.0, 700.0), cx);
    let at = key(&canvas, "n0", "v", cx);
    let trigger = control(&canvas, at, cx).center();
    let view = canvas.read_with(cx, |v, _| v.viewport);
    cx.simulate_click(trigger, Modifiers::default());
    frames(&canvas, cx);
    let list = cx.debug_bounds("pick-list").expect("the list is open");
    assert!(list.top() >= px(0.0) && list.bottom() <= px(700.0), "{list:?}");
    for _ in 0..200 {
        wheel(list.center(), -3.0, Modifiers::default(), cx);
    }
    frames(&canvas, cx);
    assert_eq!(canvas.read_with(cx, |v, _| v.viewport), view, "the wheel over the list is not the canvas'");
    let last = cx.debug_bounds("pick-row-199").expect("the wheel reaches the last choice");
    assert!(last.bottom() <= list.bottom());
    cx.simulate_click(last.center(), Modifiers::default());
    frames(&canvas, cx);
    assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, "n0", "v"), json!("choice 199"));
    // By keyboard, back to the first one; and one undo takes it back.
    cx.simulate_click(trigger, Modifiers::default());
    frames(&canvas, cx);
    assert!(cx.debug_bounds("pick-row-199").is_some(), "it opens on the choice in use");
    cx.simulate_keystrokes("home enter");
    frames(&canvas, cx);
    assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, "n0", "v"), json!("choice 0"));
    cx.simulate_keystrokes("ctrl-z");
    frames(&canvas, cx);
    assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, "n0", "v"), json!("choice 199"), "the canvas has the keyboard again");
}

/// Find Node and Add Node over long lists: the wheel and the keys reach the last row, and only rows in view are built.
#[gpui_kit::test]
fn the_node_search_reaches_its_last_row(cx: &mut TestAppContext) {
    let cases = (0..200).map(|_| case("toggle", "Boolean", Json::Null, json!({}), json!(true))).collect();
    let (canvas, cx) = canvas("search", cases, (1000.0, 700.0), cx);
    let find = |cx: &mut VisualTestContext| {
        canvas.update_in(cx, |v, window, cx| v.open_find(window, cx));
        frames(&canvas, cx);
        assert!(cx.debug_bounds("palette-row-0").is_some() && cx.debug_bounds("palette-row-60").is_none());
    };
    find(cx);
    let first = cx.debug_bounds("palette-row-0").expect("a row").center();
    let view = canvas.read_with(cx, |v, _| v.viewport);
    for _ in 0..300 {
        wheel(first, -3.0, Modifiers::default(), cx);
    }
    frames(&canvas, cx);
    assert!(cx.debug_bounds("palette-row-199").is_some_and(|r| r.bottom() < px(700.0)));
    assert_eq!(canvas.read_with(cx, |v, _| v.viewport), view);
    canvas.update_in(cx, |v, window, cx| v.close_palette(window, cx));
    for keys in ["up".to_owned(), "pagedown ".repeat(30)] {
        find(cx);
        cx.simulate_keystrokes(keys.trim());
        frames(&canvas, cx);
        assert_eq!(canvas.read_with(cx, |v, _| v.palette.as_ref().map(|p| p.highlight)), Some(199));
        assert!(cx.debug_bounds("palette-row-199").is_some_and(|r| r.bottom() < px(700.0)));
        canvas.update_in(cx, |v, window, cx| v.close_palette(window, cx));
    }
}

const LONG: &str = "a wide shot of a harbour at dawn, fishing boats, low mist over the water, gulls, warm light on wet stone, long shadows, (film grain:1.2), a lone figure at the end of the pier looking out over the sea while the first ferry of the day leaves the port and the town behind it is still asleep under its red roofs, soft colours, natural light, high detail, calm mood, wide lens, slight haze on the horizon, thin clouds, reflections of the lamps on the quay, ropes, nets and crates in the foreground, a dog asleep on a coil of rope, the smell of salt, quiet";

fn prompt(text: &str) -> Case {
    case("prompt", "String", json!({"prompt": {}}), json!({"multiline": true}), json!(text))
}

fn text_state(canvas: &Entity<CanvasView>, at: Key, cx: &mut VisualTestContext) -> Entity<gpui_kit::component::input::TextareaState> {
    match canvas.read_with(cx, |v, _| v.widgets.state(at)) {
        Some(WidgetState::Area(s)) => s,
        _ => panic!("no text of several lines"),
    }
}

fn secondary(cx: &mut VisualTestContext) -> Modifiers {
    cx.update(|_, cx| Modifiers::secondary_key(cx))
}

fn view(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> super::viewport::Viewport {
    canvas.read_with(cx, |v, _| v.viewport)
}

fn move_to(canvas: &Entity<CanvasView>, at: Point<Pixels>, cx: &mut VisualTestContext) {
    cx.simulate_mouse_move(at, None, Modifiers::default());
    frames(canvas, cx);
}

/// Waits until a card would have opened, and says where it is.
fn rest(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> Option<Bounds<Pixels>> {
    cx.executor().advance_clock(graft_tokens::timing::HOVER_CARD_DELAY * 2);
    cx.run_until_parked();
    cx.update(|window, _| window.refresh());
    frames(canvas, cx);
    cx.debug_bounds("hover-card")
}

fn on_screen(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext, of: impl Fn(&super::model::CanvasNode) -> Bounds<f32>, ix: usize) -> Bounds<Pixels> {
    canvas.read_with(cx, |v, _| v.viewport.rect_to_screen(of(&v.shared.graph.borrow().nodes[ix]), v.shared.bounds.get().expect("drawn")))
}

/// The hover card: never over its own node or in the way of the next one, and gone when something else happens.
#[gpui_kit::test]
fn the_hover_card_stays_out_of_the_way(cx: &mut TestAppContext) {
    let cases = vec![case("one", "Bool", Json::Null, json!({}), json!(true)), case("two", "Bool", Json::Null, json!({}), json!(true))];
    let (canvas, cx) = canvas("card", cases, (1000.0, 700.0), cx);
    canvas.update(cx, |v, cx| {
        let mut graph = v.shared.graph.borrow_mut();
        for node in &mut graph.nodes {
            node.summary = "What this node does.".into();
        }
        drop(graph);
        cx.notify();
    });
    frames(&canvas, cx);
    let node = |ix, cx: &mut VisualTestContext| on_screen(&canvas, cx, geometry::node_bounds, ix);
    let info = |ix, cx: &mut VisualTestContext| on_screen(&canvas, cx, |n| geometry::info_rect(n).expect("an info icon"), ix).center();
    let title = |ix, cx: &mut VisualTestContext| node(ix, cx).origin + point(px(60.0), px(12.0));

    let at = title(0, cx);
    move_to(&canvas, at, cx);
    assert_eq!(rest(&canvas, cx), None, "a node with nothing to report opens none by itself");
    let icon = info(0, cx);
    move_to(&canvas, icon, cx);
    let card = rest(&canvas, cx).expect("the info icon opens the description");
    assert!(!card.intersects(&node(0, cx)), "{card:?} covers its node");
    // It lies over the next node, whose switch still takes the click.
    let two = key(&canvas, "n1", "v", cx);
    let switch = control(&canvas, two, cx).origin + point(px(10.0), px(10.0));
    assert!(card.contains(&switch), "{card:?} {switch:?}");
    move_to(&canvas, switch, cx);
    cx.simulate_click(switch, Modifiers::default());
    frames(&canvas, cx);
    assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, "n1", "v"), json!(false));
    assert_eq!(rest(&canvas, cx), None);

    // A node with an issue opens it by itself, and every way of doing something else closes it.
    let issue = |canvas: &Entity<CanvasView>, cx: &mut VisualTestContext| {
        canvas.update(cx, |v, cx| {
            let issue = super::model::Issue { error: false, message: "It had no effect.".into(), port: None, fix: None, kind: super::model::IssueKind::Warned, locate: None, download: None, install: false };
            v.shared.graph.borrow_mut().nodes[0].issues = vec![issue];
            cx.notify();
        });
        frames(canvas, cx);
    };
    for way in ["escape", "press", "zoom", "pan", "next node"] {
        issue(&canvas, cx);
        move_to(&canvas, point(px(990.0), px(690.0)), cx);
        let at = title(0, cx);
        move_to(&canvas, at, cx);
        let card = rest(&canvas, cx).expect("a node with an issue opens its card");
        assert!(!card.intersects(&node(0, cx)), "{way}: {card:?}");
        match way {
            "escape" => cx.simulate_keystrokes("escape"),
            "press" => cx.simulate_click(at, Modifiers::default()),
            "zoom" => wheel(at, 1.0, Modifiers::default(), cx),
            "pan" => canvas.update(cx, |v, cx| {
                v.viewport.center.x += 5.0;
                cx.notify();
            }),
            _ => {
                let next = title(1, cx);
                move_to(&canvas, next, cx);
            }
        }
        frames(&canvas, cx);
        assert_eq!(rest(&canvas, cx), None, "{way} closes the card, and it stays closed");
        look(&canvas, 1.0, cx);
    }
}

/// The wheel over a prompt being edited moves its text, not the canvas, also at the text's ends. Ctrl+wheel zooms.
#[gpui_kit::test]
fn the_wheel_scrolls_the_text_being_edited(cx: &mut TestAppContext) {
    let text = (0..40).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
    let (canvas, cx) = canvas("wheel", vec![prompt(&text)], (1000.0, 700.0), cx);
    let at = key(&canvas, "n0", "v", cx);
    let field = control(&canvas, at, cx).center();
    let before = view(&canvas, cx);
    wheel(field, -3.0, Modifiers::default(), cx);
    eased(&canvas, cx);
    assert_ne!(view(&canvas, cx), before, "nobody edits the text: the canvas zooms");
    look(&canvas, 1.0, cx);
    let (field, before) = (control(&canvas, at, cx).center(), view(&canvas, cx));
    put_cursor(&canvas, at, 0, cx);
    let state = text_state(&canvas, at, cx);
    let offset = |cx: &mut VisualTestContext| state.read_with(cx, |s, _| s.scroll_offset().y);
    assert_eq!(offset(cx), px(0.0));
    for (lines, name) in [(-3.0, "down"), (3.0, "up")] {
        for _ in 0..60 {
            wheel(field, lines, Modifiers::default(), cx);
            frames(&canvas, cx);
        }
        assert_eq!(view(&canvas, cx), before, "{name}");
        assert_eq!(offset(cx) < px(0.0), name == "down", "{name}: {:?}", offset(cx));
    }
    let ctrl = secondary(cx);
    wheel(field, 1.0, ctrl, cx);
    eased(&canvas, cx);
    assert!(view(&canvas, cx).zoom > before.zoom);
}

/// A click into a resting prompt puts the cursor where the same click puts it once the field is open: the text does
/// not move under the pointer. A double click takes the word.
#[gpui_kit::test]
fn a_click_puts_the_cursor_where_it_lands(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("click", vec![prompt(LONG)], (1000.0, 700.0), cx);
    let at = key(&canvas, "n0", "v", cx);
    for zoom in [1.0, 0.7, 1.6] {
        look(&canvas, zoom, cx);
        let field = control(&canvas, at, cx);
        let mut seen = std::collections::BTreeSet::new();
        for (x, y) in [(0.1, 0.1), (0.5, 0.1), (0.3, 0.4), (0.8, 0.4), (0.6, 0.7), (0.2, 0.9)] {
            leave_field(&canvas, cx);
            let spot = field.origin + point(field.size.width * x, field.size.height * y);
            let cursor = |cx: &mut VisualTestContext| text_state(&canvas, at, cx).read_with(cx, |s, _| s.selected_range());
            cx.simulate_click(spot, Modifiers::default());
            frames(&canvas, cx);
            let first = cursor(cx);
            cx.simulate_click(spot, Modifiers::default());
            frames(&canvas, cx);
            assert_eq!(first, cursor(cx), "{zoom} {x} {y}");
            assert!(first.is_empty());
            seen.insert(first.start);
        }
        assert_eq!(seen.len(), 6, "{seen:?}");
    }
    leave_field(&canvas, cx);
    canvas.update_in(cx, |v, window, cx| v.row_act(super::controls::RowAct::EditText(at, 4, true), window, cx));
    frames(&canvas, cx);
    let word = text_state(&canvas, at, cx).read_with(cx, |s, _| s.selected_range());
    assert_eq!(&LONG[word], "wide");
}

/// Zoomed out so far that cards are painted (as a workflow opens in a small window), one click does what it does close
/// up: it goes into a prompt, and it turns a switch once.
#[gpui_kit::test]
fn one_click_is_enough_on_a_painted_card(cx: &mut TestAppContext) {
    let tiled = case("tiled", "Bool", json!({"toggle": {}}), json!({}), json!(false));
    let (canvas, cx) = canvas("one-click", vec![prompt(LONG), tiled], (1000.0, 700.0), cx);
    look(&canvas, 0.5, cx);
    let at = key(&canvas, "n0", "v", cx);
    let spot = control(&canvas, at, cx).center();
    cx.simulate_click(spot, Modifiers::default());
    frames(&canvas, cx);
    let into = canvas.update_in(cx, |v, window, cx| v.field_at(window, cx));
    assert_eq!(into, Some(Field::Text(at)));
    let cursor = text_state(&canvas, at, cx).read_with(cx, |s, _| s.selected_range());
    assert!(cursor.is_empty() && cursor.start > 0, "where the click landed: {cursor:?}");
    leave_field(&canvas, cx);

    let at = key(&canvas, "n1", "v", cx);
    let row = control(&canvas, at, cx);
    cx.simulate_click(point(row.left() + px(6.0), row.center().y), Modifiers::default());
    frames(&canvas, cx);
    assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, "n1", "v"), json!(true));
}

/// Ctrl+click extends the selection wherever it lands on a node, and changes no value.
#[gpui_kit::test]
fn ctrl_click_only_selects(cx: &mut TestAppContext) {
    let steps = case("steps", "Int", json!({"number": {}}), json!({"min": 1.0, "max": 100.0, "default": 28}), json!(20));
    let (canvas, cx) = canvas("ctrl", vec![steps, prompt("x")], (1000.0, 700.0), cx);
    let at = key(&canvas, "n0", "v", cx);
    let label = on_screen(&canvas, cx, |n| geometry::label_rect(n, 0), at.0 as usize).center();
    let before = doc(&canvas, cx);
    for count in [1, 0, 1] {
        let ctrl = secondary(cx);
        cx.simulate_click(label, ctrl);
        frames(&canvas, cx);
        assert_eq!(canvas.read_with(cx, |v, _| v.selected_nodes().len()), count);
    }
    assert_eq!(doc(&canvas, cx), before);
}

/// A prompt that grows pushes the node under it down, as shown only: the workflow keeps its places, and a shorter
/// text gives the room back.
#[gpui_kit::test]
fn a_growing_prompt_covers_no_node(cx: &mut TestAppContext) {
    let dir = Dir::new("grow");
    let (manifest, graph) = files(&dir, &[prompt("short"), prompt("below")]);
    let mut g: Json = serde_json::from_str(&std::fs::read_to_string(&graph).unwrap()).unwrap();
    g["layout"]["root"]["nodes"]["n1"] = json!({"pos": [0, 160]});
    let (canvas, cx) = open(dir.write("cases.graft", &g), manifest, WidgetSet::Rem, cx);
    let places = |cx: &mut VisualTestContext| canvas.read_with(cx, |v, _| {
        let graph = v.shared.graph.borrow();
        ["n0", "n1"].map(|id| geometry::node_bounds(&graph.nodes[graph.find(id).unwrap() as usize]))
    });
    let start = places(cx);
    assert!(start[0].bottom() <= start[1].top(), "{start:?}");
    let layout = doc(&canvas, cx).layout;
    let at = key(&canvas, "n0", "v", cx);
    put_cursor(&canvas, at, 0, cx);
    cx.simulate_input(LONG);
    frames(&canvas, cx);
    let grown = places(cx);
    assert!(grown[0].bottom() > start[1].top(), "the text needs the room: {grown:?}");
    assert!(grown[0].bottom() <= grown[1].top(), "and the node below makes it: {grown:?}");
    leave_field(&canvas, cx);
    assert_eq!(places(cx), grown);
    assert_eq!(doc(&canvas, cx).layout, layout, "no place is written");
    canvas.update(cx, |v, cx| v.undo(cx));
    frames(&canvas, cx);
    assert_eq!(places(cx), start);
}

/// One Ctrl+Z takes back a stretch of typing, not everything since the field was entered.
#[gpui_kit::test]
fn undo_takes_back_a_stretch_of_typing(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("undo", vec![prompt("x")], (1000.0, 700.0), cx);
    let at = key(&canvas, "n0", "v", cx);
    let text = |cx: &mut VisualTestContext| constant(&doc(&canvas, cx), &Scope::Root, "n0", "v").as_str().unwrap().to_owned();
    put_cursor(&canvas, at, 1, cx);
    let type_in = |t: &str, cx: &mut VisualTestContext| {
        for c in t.chars() {
            cx.simulate_input(&c.to_string());
            frames(&canvas, cx);
        }
    };
    let pause = |cx: &mut VisualTestContext| cx.executor().advance_clock(graft_tokens::timing::TYPING_PAUSE * 2);
    type_in(" one", cx);
    type_in(" more", cx);
    assert_eq!(undo_entries(&canvas, cx), 1, "typing without a pause is one step");
    pause(cx);
    type_in(" two", cx);
    for _ in 0..3 {
        cx.simulate_keystrokes("backspace");
        frames(&canvas, cx);
    }
    cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string("cat".into()));
    type_in("a ", cx);
    cx.simulate_keystrokes("secondary-v");
    frames(&canvas, cx);
    type_in("s", cx);
    let mut states = vec![text(cx)];
    while undo_entries(&canvas, cx) > 0 {
        cx.simulate_keystrokes("secondary-z");
        frames(&canvas, cx);
        states.push(text(cx));
    }
    assert_eq!(states, ["x one more a cats", "x one more a cat", "x one more a ", "x one more ", "x one more two", "x one more", "x"]);
    for _ in 1..states.len() {
        canvas.update(cx, |v, cx| v.redo(cx));
        frames(&canvas, cx);
    }
    assert_eq!(text(cx), states[0]);
}

/// Escape keeps the text and gives the canvas its keys, with the node selected.
#[gpui_kit::test]
fn escape_leaves_a_text(cx: &mut TestAppContext) {
    let name = case("name", "String", json!({"text": {}}), json!({}), json!("n"));
    let (canvas, cx) = canvas("escape", vec![prompt("x"), name], (1000.0, 700.0), cx);
    for node in ["n0", "n1"] {
        let at = key(&canvas, node, "v", cx);
        put_cursor(&canvas, at, 1, cx);
        cx.simulate_input("y");
        cx.simulate_keystrokes("escape");
        frames(&canvas, cx);
        let kept = doc(&canvas, cx);
        assert!(constant(&kept, &Scope::Root, node, "v").as_str().unwrap().ends_with('y'));
        assert_eq!(canvas.read_with(cx, |v, _| v.selected_nodes().iter().map(|n| n.to_string()).collect::<Vec<_>>()), [node]);
        assert!(canvas.update_in(cx, |v, window, _| v.focus.is_focused(window)));
        cx.simulate_keystrokes("delete");
        frames(&canvas, cx);
        assert_eq!(doc(&canvas, cx).nodes.len(), 1, "Delete acts on the node now");
        cx.simulate_keystrokes("secondary-z");
        frames(&canvas, cx);
        assert_eq!(doc(&canvas, cx), kept);
    }
}

/// Enter goes into the selected node, Tab goes round its fields and never to another node's, Escape comes back.
#[gpui_kit::test]
fn the_keyboard_stays_inside_the_selected_node(cx: &mut TestAppContext) {
    let dir = Dir::new("tab");
    let (_, graph) = files(&dir, &[prompt("a"), prompt("b")]);
    let port = |name: &str, ty: &str, widget: Json, constraints: Json| json!({"name": name, "ty": ty, "optional": true, "widget": widget, "constraints": constraints});
    let inputs = json!([
        port("text", "String", json!({"prompt": {}}), json!({"multiline": true})),
        port("on", "Bool", json!({"toggle": {}}), json!({})),
        port("which", "String", json!({"select": {}}), json!({"choices": ["a", "b", "c"]})),
        port("steps", "Int", json!({"number": {}}), json!({"min": 1.0, "max": 50.0})),
        port("amount", "Float", json!({"slider": {}}), json!({"min": 0.0, "max": 1.0, "step": 0.1})),
    ]);
    let spec = |id: &str| json!({"id": id, "version": "1.0", "title": id, "category": "test", "inputs": inputs, "outputs": [], "implementations": []});
    let manifest = dir.write("manifest.json", &json!({"manifest_version": graft_types::MANIFEST_VERSION, "name": "test.cases", "version": "0.1.0", "title": "Cases", "license": "", "sdk": "*", "nodes": [spec("Case0"), spec("Case1")], "manifest_hash": ""}));
    let mut g: Json = serde_json::from_str(&std::fs::read_to_string(&graph).unwrap()).unwrap();
    for id in ["n0", "n1"] {
        g["nodes"][id]["inputs"] = json!({"text": {"value": "x"}, "on": {"value": false}, "which": {"value": "a"}, "steps": {"value": 4}, "amount": {"value": 0.5}});
    }
    let (canvas, cx) = open(dir.write("cases.graft", &g), manifest, WidgetSet::Rem, cx);
    let loaded = doc(&canvas, cx);
    let at = |port: &str, cx: &mut VisualTestContext| key(&canvas, "n1", port, cx);
    let here = |cx: &mut VisualTestContext| canvas.update_in(cx, |v, window, cx| v.field_at(window, cx));
    let press = |keys: &str, cx: &mut VisualTestContext| {
        cx.simulate_keystrokes(keys);
        frames(&canvas, cx);
    };
    // Far out, where cards have no controls, Enter comes closer first.
    look(&canvas, 0.2, cx);
    canvas.update(cx, |v, cx| v.select(graft_graph::SelectOp::Set(vec![graft_graph::Item::Node(Scope::Root, graft_types::NodeId::new("n1"))]), cx));
    leave_field(&canvas, cx);
    press("enter", cx);
    assert!(view(&canvas, cx).zoom >= graft_tokens::zoom::LOD_FULL);
    let order: Vec<Field> = [Field::Text(at("text", cx))].into_iter().chain(["on", "which", "steps", "amount"].map(|p| Field::Spot(Spot::slider(at(p, cx))))).collect();
    for round in 0..2 {
        for field in &order {
            assert_eq!(here(cx), Some(*field), "round {round}");
            press("tab", cx);
        }
    }
    press("shift-tab", cx);
    assert_eq!(here(cx), order.last().copied());
    assert_eq!(doc(&canvas, cx), loaded, "walking through writes nothing");
    // The switch and the list by keyboard.
    press("escape escape", cx);
    assert_eq!(here(cx), None);
    press("enter tab space", cx);
    assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, "n1", "on"), json!(true));
    press("tab enter", cx);
    assert!(canvas.read_with(cx, |v, _| v.menu.is_some()));
    press("down enter", cx);
    assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, "n1", "which"), json!("b"));
    assert_eq!(here(cx), Some(order[2]), "the list gives the keyboard back");
    press("tab", cx);
    cx.simulate_input("12");
    press("tab", cx);
    assert_eq!(constant(&doc(&canvas, cx), &Scope::Root, "n1", "steps"), json!(12), "Tab keeps the number");
    assert_eq!(number_text(&canvas, cx).as_deref(), Some("0.5"));
    press("escape escape", cx);
    assert_eq!(canvas.read_with(cx, |v, _| v.selected_nodes().len()), 1, "the node is still selected");
    press("secondary-z secondary-z secondary-z", cx);
    assert_eq!(doc(&canvas, cx), loaded, "three edits, three steps back");
}

/// The length of a prompt stands on its caption line, not over the text.
#[gpui_kit::test]
fn the_token_count_covers_no_text(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("tokens", vec![prompt(LONG)], (1000.0, 700.0), cx);
    let at = key(&canvas, "n0", "v", cx);
    assert!(cx.debug_bounds("prompt-notes").is_none());
    put_cursor(&canvas, at, 0, cx);
    cx.update(|window, _| window.refresh());
    frames(&canvas, cx);
    let notes = cx.debug_bounds("prompt-notes").expect("the count");
    let field = control(&canvas, at, cx);
    let node = on_screen(&canvas, cx, geometry::node_bounds, 0);
    assert!(notes.bottom() <= field.top() && notes.right() <= node.right() && notes.left() > node.left(), "{notes:?} {field:?}");
}

/// A model that is not here: its field has a Download button when Graft knows the file, which does not open the picker,
/// and the node is marked in its header.
#[gpui_kit::test]
fn a_missing_model_offers_its_download(cx: &mut TestAppContext) {
    let model = case("model", "ModelFile<checkpoint>", json!({"model": {"kind": "checkpoint"}}), json!({}), json!({"name": "gone.safetensors", "sha256": null, "kind": "checkpoint"}));
    let (canvas, cx) = canvas("missing", vec![model], (1000.0, 700.0), cx);
    let events = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = events.clone();
    let _watch = cx.update(|_, cx| {
        cx.subscribe(&canvas, move |_, e: &super::events::CanvasEvent, _| match e {
            super::events::CanvasEvent::DownloadModel { model, .. } => seen.borrow_mut().push(model.clone()),
            super::events::CanvasEvent::PickModel { .. } => seen.borrow_mut().push("picker".into()),
            _ => {}
        })
    });
    let show = |download: Option<(gpui_kit::SharedString, gpui_kit::SharedString)>, cx: &mut VisualTestContext| {
        canvas.update(cx, |v, cx| {
            let mut graph = v.shared.graph.borrow_mut();
            let node = &mut graph.nodes[0];
            node.inputs[0].unavailable = true;
            let issue = super::model::Issue { error: true, message: "Not installed.".into(), port: Some("v".into()), fix: None, kind: super::model::IssueKind::Unavailable, locate: None, download, install: false };
            node.issues = vec![issue];
            assert!(node.marked() && node.lacks_file());
            drop(graph);
            cx.notify();
        });
        cx.update(|window, _| window.refresh());
        frames(&canvas, cx);
        cx.debug_bounds("model-download")
    };
    assert_eq!(show(None, cx), None, "Graft does not know the file");
    let button = show(Some(("pack".into(), "weights".into())), cx).expect("the button");
    let at = key(&canvas, "n0", "v", cx);
    assert!(control(&canvas, at, cx).contains(&button.center()));
    cx.simulate_click(button.center(), Modifiers::default());
    frames(&canvas, cx);
    assert_eq!(*events.borrow(), ["weights"]);
}

/// A shipped workflow of some twenty nodes, copied in rows until there are `nodes`.
pub(crate) fn large(nodes: usize) -> graft_graph::GraphDoc {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins/graft-control/examples/sdxl-canny-depth-hires-face.graft");
    let part: Json = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let (mut all, mut places) = (json!({}), json!({}));
    let each = part["nodes"].as_object().unwrap();
    let columns = (nodes as f64 / each.len() as f64).sqrt().round() as usize;
    for i in 0..nodes {
        let (round, (id, node)) = (i / each.len(), each.iter().nth(i % each.len()).unwrap());
        let mut node = node.clone();
        for input in node["inputs"].as_object_mut().into_iter().flat_map(|i| i.values_mut()) {
            if let Some(from) = input.get("from").and_then(Json::as_str) {
                input["from"] = json!(format!("r{round}_{from}"));
            }
        }
        all[format!("r{round}_{id}")] = node;
        let at = &part["layout"]["root"]["nodes"][id]["pos"];
        places[format!("r{round}_{id}")] = json!({"pos": [at[0].as_f64().unwrap() + (round % columns) as f64 * 4300.0, at[1].as_f64().unwrap() + (round / columns) as f64 * 1700.0]});
    }
    // The last copy may be cut short: no wire comes from a node that is not there.
    let known: std::collections::HashSet<String> = all.as_object().unwrap().keys().cloned().collect();
    for node in all.as_object_mut().unwrap().values_mut() {
        if let Some(inputs) = node["inputs"].as_object_mut() {
            inputs.retain(|_, i| i.get("from").and_then(Json::as_str).is_none_or(|f| known.contains(f.split(['.', ':', '/']).next().unwrap())));
        }
    }
    serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000001", "meta": {"title": "Large"}, "nodes": all, "layout": {"root": {"nodes": places}}})).unwrap()
}

/// How long Duplicate, Undo and Redo of 300 nodes take, the next frame included. A measurement, so not part of the usual
/// run: `cargo test -p graft-ui --lib -- --ignored --nocapture quick`.
#[gpui_kit::test]
#[ignore = "a measurement"]
fn a_large_workflow_edits_quickly(cx: &mut TestAppContext) {
    let count = std::env::var("GRAFT_TEST_NODES").ok().and_then(|n| n.parse().ok()).unwrap_or(300);
    let mut stage = super::stage::Stage::open(large(count), Some(super::parts_tests::catalog()), cx);
    stage.act(|v, _, cx| v.fit(cx));
    stage.act(|v, _, cx| v.select_all(cx));
    let mut best = [f64::MAX; 3];
    for _ in 0..7 {
        for (i, act) in [|v: &mut CanvasView, cx: &mut gpui_kit::Context<CanvasView>| v.duplicate(cx), |v: &mut CanvasView, cx: &mut gpui_kit::Context<CanvasView>| v.undo(cx), |v: &mut CanvasView, cx: &mut gpui_kit::Context<CanvasView>| v.redo(cx)].into_iter().enumerate() {
            let start = std::time::Instant::now();
            stage.act(|v, _, cx| act(v, cx));
            best[i] = best[i].min(start.elapsed().as_secs_f64() * 1000.0);
        }
        stage.undo();
        stage.act(|v, _, cx| v.select_all(cx));
    }
    eprintln!("{count} nodes: duplicate {:.1} ms, undo {:.1} ms, redo {:.1} ms", best[0], best[1], best[2]);
    assert!(count > 300 || best.iter().all(|ms| *ms < 100.0), "{best:?}");
}
