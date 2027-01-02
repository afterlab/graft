//! The numbers of sliders and of repeat-rows cells, typed in a test window: on every slider of every built-in node,
//! so a new node is covered the day it is added.

use super::controls::number::Spot;
use super::geometry;
use super::model::{Side, Socket, WidgetKind};
use super::parts_tests::{catalog, one};
use super::stage::Stage;
use crate::editor::Catalog;
use crate::numeric;
use gpui_kit::{Pixels, Point, TestAppContext, point, px};
use graft_graph::{GraphDoc, Input, Scope};
use graft_types::{NodeId, NodeTypeRef, PortName, PortSpec, SubgraphId, Type};
use serde_json::{Value as Json, json};

/// Every input a slider is drawn for, by node type.
fn sliders(catalog: &Catalog) -> Vec<(NodeTypeRef, Vec<PortSpec>)> {
    let slider = |p: &&PortSpec| p.variadic.is_none() && matches!(super::values::widget_for(p, None), Some(WidgetKind::Slider { .. }));
    let all: Vec<_> = catalog.entries().iter().map(|e| (e.ty.clone(), e.spec.inputs.iter().filter(slider).cloned().collect::<Vec<_>>())).filter(|(_, p)| !p.is_empty()).collect();
    let count: usize = all.iter().map(|(_, p)| p.len()).sum();
    assert!(count > 200, "only {count} sliders found");
    all
}

fn constant(doc: &GraphDoc, node: &str, port: &str) -> Option<Json> {
    match doc.nodes[&NodeId::new(node)].inputs.get(&PortName::new(port)) {
        Some(Input::Const { value }) => Some(value.clone()),
        _ => None,
    }
}

/// Where the number of a slider row is on screen.
#[track_caller]
fn number(stage: &Stage, s: Socket) -> Point<Pixels> {
    stage.view.read_with(stage.cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let b = geometry::slider_number_rect(&graph.nodes[s.node as usize], s.index as usize).expect("a slider's number");
        v.viewport.to_screen(b.center(), v.shared.bounds.get().unwrap())
    })
}

fn open_spot(stage: &Stage) -> Option<Spot> {
    stage.view.read_with(stage.cx, |v, _| v.actions.numbers.open.borrow().as_ref().map(|o| o.spot))
}

fn keys(stage: &mut Stage, keys: &str) {
    stage.cx.simulate_keystrokes(keys);
    stage.settle();
}

fn typed(stage: &mut Stage, text: &str) {
    stage.cx.simulate_input(text);
    stage.settle();
}

fn history(stage: &Stage) -> usize {
    stage.view.read_with(stage.cx, |v, _| v.editor.history().undo.len())
}

fn notice(stage: &Stage) -> Option<String> {
    stage.view.read_with(stage.cx, |v, _| v.notice.as_ref().map(|n| n.to_string()))
}

/// Shows input row `port` of `node` in the middle of the window, its fold open.
fn show(stage: &mut Stage, node: &str, port: &str, zoom: f32) -> Socket {
    stage.act(|v, _, cx| {
        v.folds.insert(node.to_owned());
        v.refresh(cx);
    });
    let s = stage.row(node, Side::Input, port);
    let at = stage.view.read_with(stage.cx, |v, _| geometry::socket_anchor(&v.shared.graph.borrow().nodes[s.node as usize], Side::Input, s.index as usize));
    stage.look([at.x + 100.0, at.y], zoom);
    s
}

/// A value between two steps of a port's slider.
fn between(p: &PortSpec) -> f64 {
    let (c, step) = (&p.constraints, p.constraints.step.unwrap_or(0.01));
    numeric::add(c.min.unwrap(), numeric::add(step, step * 0.37))
}

/// A click, a value between two steps and Enter: the document holds the typed value, the engine's check takes it, it
/// is one undo step, and the card shows it uncut at its old size.
#[gpui_kit::test]
fn every_slider_takes_a_typed_number(cx: &mut TestAppContext) {
    let catalog = catalog();
    let all = sliders(&catalog);
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog), cx);
    for (ty, ports) in all {
        stage.act(|v, _, cx| v.open_workflow(one(&ty, json!({})), None, cx));
        for p in &ports {
            let what = format!("{ty} {}", p.name);
            let s = show(&mut stage, "n_node", p.name.as_str(), 1.0);
            let before = stage.doc();
            let size = |stage: &Stage| stage.view.read_with(stage.cx, |v, _| geometry::node_bounds(&v.shared.graph.borrow().nodes[s.node as usize]));
            let card = size(&stage);
            let at = number(&stage, s);
            stage.click(at);
            assert_eq!(open_spot(&stage), Some(Spot::slider((s.node, s.index))), "{what}: a click opens the field");
            let value = between(p);
            assert!(value < p.constraints.max.unwrap(), "{what}");
            typed(&mut stage, &value.to_string());
            assert_eq!(stage.doc(), before, "{what}: nothing is written while typing");
            let undo = history(&stage);
            keys(&mut stage, "enter");
            assert_eq!(constant(&stage.doc(), "n_node", p.name.as_str()), Some(json!(value)), "{what}");
            assert_eq!(history(&stage), undo + 1, "{what}: one step");
            assert_eq!(graft_graph::check_const(Some(&Type::Float), p, &json!(value)).err().map(|e| format!("{e:?}")), None, "{what}");
            assert_eq!(size(&stage), card, "{what}: the card's size");
            stage.view.read_with(stage.cx, |v, _| {
                let graph = v.shared.graph.borrow();
                let node = &graph.nodes[s.node as usize];
                let row = &node.inputs[s.index as usize];
                let room = geometry::slider_number_rect(node, s.index as usize).unwrap().size.width;
                let text = row.value.display(row.widget.as_ref());
                assert!(numeric::text_width(text.chars().count()) <= room, "{what}: {text} is cut");
                assert_ne!(text.parse::<f64>().unwrap(), numeric::snap(value, p.constraints.step.unwrap_or(0.01)), "{what}: {text} does not tell");
            });
            stage.undo();
            assert_eq!(stage.doc(), before, "{what}: undone");
        }
    }
}

/// The window over a node with sliders: the two names.
fn stage<'a>(cx: &'a mut TestAppContext) -> (Stage<'a>, [String; 2], [PortSpec; 2]) {
    let catalog = catalog();
    let (ty, ports) = sliders(&catalog)
        .into_iter()
        .find_map(|(ty, p)| {
            let neg = p.iter().find(|p| p.constraints.min.is_some_and(|m| m <= -1.0) && p.constraints.max.is_some_and(|m| (1.0..99.0).contains(&m)))?.clone();
            let other = p.iter().find(|q| q.name != neg.name)?.clone();
            Some((ty, [neg, other]))
        })
        .expect("a node with a slider below 0 and another one");
    let mut stage = Stage::open(one(&ty, json!({})), Some(catalog), cx);
    let names = [ports[0].name.to_string(), ports[1].name.to_string()];
    show(&mut stage, "n_node", &names[0], 1.0);
    (stage, names, ports)
}

fn value(stage: &Stage, port: &str) -> Option<f64> {
    constant(&stage.doc(), "n_node", port).and_then(|v| v.as_f64())
}

#[track_caller]
fn click_number(stage: &mut Stage, port: &str) {
    let s = stage.row("n_node", Side::Input, port);
    let at = number(stage, s);
    stage.click(at);
    assert!(open_spot(stage).is_some(), "the field of {port} is open");
}

/// Comma, minus, limits, nonsense, Escape, the arrow keys and leaving by a click.
#[gpui_kit::test]
fn the_field_reads_what_people_type(cx: &mut TestAppContext) {
    let (mut stage, [name, _], [port, _]) = stage(cx);
    let (max, step) = (port.constraints.max.unwrap(), port.constraints.step.unwrap());
    for (text, want) in [("0,537", 0.537), ("-0.537", -0.537), ("\u{2212}0,25", -0.25)] {
        click_number(&mut stage, &name);
        typed(&mut stage, text);
        keys(&mut stage, "enter");
        assert_eq!(value(&stage, &name), Some(want), "{text}");
        assert_eq!(open_spot(&stage), None);
    }
    let steps = history(&stage);
    for (text, key) in [("abc", "enter"), ("", "enter"), ("0.9", "escape"), ("1.2.3", "enter")] {
        click_number(&mut stage, &name);
        if text.is_empty() {
            keys(&mut stage, "backspace");
        }
        typed(&mut stage, text);
        keys(&mut stage, key);
        assert_eq!(value(&stage, &name), Some(-0.25), "{text} and {key} keep the old value");
    }
    assert_eq!(history(&stage), steps);
    assert!(notice(&stage).is_some_and(|n| n.contains("1.2.3") && n.contains("-0.25")), "{:?}", notice(&stage));

    click_number(&mut stage, &name);
    typed(&mut stage, "99999");
    keys(&mut stage, "enter");
    assert_eq!(value(&stage, &name), Some(max));
    assert!(notice(&stage).is_some_and(|n| n.starts_with(&format!("Maximum {}", numeric::shown(max, step)))), "{:?}", notice(&stage));

    // Arrows: one step, ten with Shift, all of it one undo step.
    click_number(&mut stage, &name);
    typed(&mut stage, "0.013");
    keys(&mut stage, "up shift-up down down");
    let steps = history(&stage);
    stage.click(point(px(3.0), px(500.0)));
    assert_eq!(open_spot(&stage), None, "a click elsewhere closes it");
    assert_eq!(value(&stage, &name), Some(numeric::add(0.013, 9.0 * step)));
    assert_eq!(history(&stage), steps + 1);
    click_number(&mut stage, &name);
    keys(&mut stage, "shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up shift-up enter");
    assert_eq!(value(&stage, &name), Some(max), "the arrows stop at the limit");
}

/// Keys of the canvas reach the field only, and work again once it is closed; a shortcut finds the number kept.
#[gpui_kit::test]
fn typing_is_no_shortcut(cx: &mut TestAppContext) {
    let (mut stage, [name, _], _) = stage(cx);
    stage.act(|v, _, cx| v.select_all(cx));
    click_number(&mut stage, &name);
    typed(&mut stage, "0.5");
    let view = stage.view.read_with(stage.cx, |v, _| v.viewport);
    keys(&mut stage, "delete backspace space f shift-a left right");
    let doc = stage.doc();
    assert_eq!(doc.nodes.len(), 1, "the node is still there");
    assert!(stage.view.read_with(stage.cx, |v, _| v.palette.is_none() && v.viewport == view));
    keys(&mut stage, "escape");
    assert_eq!(stage.doc(), doc);

    click_number(&mut stage, &name);
    typed(&mut stage, "0.123");
    keys(&mut stage, "ctrl-enter");
    assert_eq!(value(&stage, &name), Some(0.123), "Run finds the typed number");
    keys(&mut stage, "ctrl-z");
    assert_eq!(value(&stage, &name), None, "and Undo works at once");

    click_number(&mut stage, &name);
    keys(&mut stage, "enter");
    keys(&mut stage, "delete");
    assert_eq!(stage.doc().nodes.len(), 0, "the canvas has its keys back");
}

/// Tab and Shift+Tab go from number to number, keeping what was typed; Enter keeps the place.
#[gpui_kit::test]
fn the_keyboard_reaches_every_number(cx: &mut TestAppContext) {
    let (mut stage, [name, _], _) = stage(cx);
    click_number(&mut stage, &name);
    let first = open_spot(&stage).unwrap();
    typed(&mut stage, "0.111");
    keys(&mut stage, "enter");
    assert_eq!(open_spot(&stage), None);
    keys(&mut stage, "enter");
    assert_eq!(open_spot(&stage), Some(first), "Enter opens it again");
    typed(&mut stage, "0.222");
    // The whole window's fields by Tab alone: every slider on screen gets its turn.
    let mut seen = std::collections::HashSet::from([first.key]);
    for _ in 0..60 {
        keys(&mut stage, "tab");
        seen.extend(open_spot(&stage).map(|s| s.key));
    }
    assert_eq!(value(&stage, &name), Some(0.222), "Tab keeps the number");
    let on_screen: Vec<_> = stage.view.read_with(stage.cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let node = &graph.nodes[0];
        (0..node.inputs.len()).filter(|i| geometry::slider_number_rect(node, *i).is_some()).map(|i| (0, i as u16)).collect()
    });
    assert!(on_screen.len() >= 2);
    assert!(on_screen.iter().all(|k| seen.contains(k)), "{on_screen:?} but Tab saw {seen:?}");
    click_number(&mut stage, &name);
    keys(&mut stage, "tab shift-tab");
    assert_eq!(open_spot(&stage), Some(first), "Shift+Tab comes back");
    assert_eq!(history(&stage), 2, "walking through writes nothing");
}

/// A drag on the track snaps to the step as before, also from a typed value and with the field open.
#[gpui_kit::test]
fn a_drag_still_snaps(cx: &mut TestAppContext) {
    let (mut stage, [name, _], [port, _]) = stage(cx);
    let step = port.constraints.step.unwrap();
    click_number(&mut stage, &name);
    typed(&mut stage, "0.537");
    let s = stage.row("n_node", Side::Input, &name);
    let (a, b) = stage.view.read_with(stage.cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let node = &graph.nodes[s.node as usize];
        let (l, r) = geometry::slider_track_span(node, s.index as usize);
        let y = geometry::control_rect(node, s.index as usize).center().y;
        let to = |x: f32| v.viewport.to_screen(point(x, y), v.shared.bounds.get().unwrap());
        (to(l + 10.0), to(l + (r - l) * 0.6))
    });
    stage.drag(a, b);
    let v = value(&stage, &name).unwrap();
    assert_ne!(v, 0.537);
    assert_eq!(v, numeric::snap(v, step), "on a step");
    assert_eq!(v.to_string(), numeric::fixed(v, step).trim_end_matches('0').trim_end_matches('.'), "without noise");
    assert_eq!(history(&stage), 2, "the typed number, then the drag");
}

/// Zoomed out, where cards are painted, a click on the number opens its field.
#[gpui_kit::test]
fn a_painted_number_opens(cx: &mut TestAppContext) {
    let (mut stage, [name, _], _) = stage(cx);
    show(&mut stage, "n_node", &name, 0.45);
    click_number(&mut stage, &name);
    typed(&mut stage, "0.537");
    keys(&mut stage, "enter");
    assert_eq!(value(&stage, &name), Some(0.537));
    keys(&mut stage, "ctrl-z");
    assert_eq!(value(&stage, &name), None, "the canvas has its keys");
}

/// The card that calls a subgraph, and a slider whose input sets no limits.
#[gpui_kit::test]
fn a_subgraph_call_takes_typed_numbers(cx: &mut TestAppContext) {
    let doc: GraphDoc = serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {"n_node": {"type": "@sub/sg_one", "inputs": {}}},
        "subgraphs": {"sg_one": {"title": "One", "outputs": [], "nodes": {}, "inputs": [
            {"name": "held", "type": "Float", "default": 0.5, "widget": {"slider": {}}, "constraints": {"min": 0.0, "max": 1.0, "step": 0.01}},
            {"name": "open", "type": "Float", "default": 0.5, "widget": {"slider": {}}, "constraints": {}},
            {"name": "count", "type": "Int", "default": 4, "widget": {"slider": {}}, "constraints": {"min": 1.0, "max": 8.0}},
        ]}},
    })).unwrap();
    let mut stage = Stage::open(doc, None, cx);
    stage.look([140.0, 100.0], 1.0);
    for (port, text, want) in [("held", "0.537", 0.537), ("held", "7", 1.0), ("open", "7,25", 7.25), ("open", "-1234.5", -1234.5)] {
        click_number(&mut stage, port);
        typed(&mut stage, text);
        keys(&mut stage, "enter");
        assert_eq!(value(&stage, port), Some(want), "{port} {text}");
    }
    // A whole-number input has steppers instead of a track, and takes whole numbers only. It says why it holds another
    // number than the one that was typed.
    let s = stage.row("n_node", Side::Input, "count");
    let open = |stage: &mut Stage| stage.act(|v, window, cx| v.edit_number(Spot::slider((s.node, s.index)), window, cx));
    for (text, want, says) in [("6", 6, None), ("6.5", 6, Some("whole")), ("5,0", 5, None), ("99", 8, Some("Maximum 8")), ("0", 1, Some("Minimum 1"))] {
        for close in ["enter", "a click elsewhere"] {
            stage.act(|v, _, _| v.notice = None);
            open(&mut stage);
            typed(&mut stage, text);
            if close == "enter" { keys(&mut stage, close) } else { stage.click(point(px(3.0), px(500.0))) }
            assert_eq!(constant(&stage.doc(), "n_node", "count"), Some(json!(want)), "{text}");
            assert_eq!(open_spot(&stage), None, "{text}: {close} closes the field");
            let told = notice(&stage);
            assert_eq!(told.as_ref().is_some_and(|n| says.is_some_and(|s| n.contains(s))), says.is_some(), "{text}: {told:?}");
        }
    }
    let steps = history(&stage);
    open(&mut stage);
    typed(&mut stage, "4");
    keys(&mut stage, "escape");
    assert_eq!(history(&stage), steps, "Escape drops what was typed");
    open(&mut stage);
    keys(&mut stage, "up up up up down");
    keys(&mut stage, "enter");
    assert_eq!(constant(&stage.doc(), "n_node", "count"), Some(json!(4)), "the arrows work in number fields too");
    open(&mut stage);
    keys(&mut stage, "shift-up enter");
    assert_eq!(constant(&stage.doc(), "n_node", "count"), Some(json!(8)), "ten steps, held at the maximum");
    assert_eq!(history(&stage), steps + 2, "one step for each visit");
    assert_eq!(stage.doc().subgraphs[&SubgraphId::new("sg_one")].inputs.len(), 3);
}

/// Every number cell of every repeat-rows input: typed, stepped and dragged.
#[gpui_kit::test]
fn every_row_number_takes_a_typed_number(cx: &mut TestAppContext) {
    let catalog = catalog();
    let all: Vec<_> = catalog
        .entries()
        .iter()
        .flat_map(|e| e.spec.inputs.iter().filter_map(|p| Some((e.ty.clone(), p.name.to_string(), super::values::widget_for(p, None)?))))
        .filter_map(|(ty, port, kind)| match &kind {
            WidgetKind::Rows { columns, .. } => {
                let cols: Vec<_> = columns.iter().enumerate().filter_map(|(i, c)| super::controls::repeat_rows::number_at(&format!("[{{\"{}\": 0.5}}]", c.name), &kind, (0, i as u16)).map(|n| (i, c.name.to_string(), n.1))).collect();
                Some((ty, port, cols))
            }
            _ => None,
        })
        .filter(|(_, _, c)| !c.is_empty())
        .collect();
    assert!(!all.is_empty());
    let mut stage = Stage::open(GraphDoc::new("Empty"), Some(catalog), cx);
    for (ty, port, cols) in all {
        let rows = json!([{cols[0].1.clone(): 0.5}, {cols[0].1.clone(): 0.123456789}]).to_string();
        stage.act(|v, _, cx| v.open_workflow(one(&ty, json!({port.clone(): {"value": rows}})), None, cx));
        let s = show(&mut stage, "n_node", &port, 1.0);
        let loaded = stage.doc();
        let held = |stage: &Stage, row: usize, name: &str| {
            let text = constant(&stage.doc(), "n_node", &port).unwrap();
            serde_json::from_str::<Json>(text.as_str().unwrap()).unwrap()[row][name].clone()
        };
        for (col, name, range) in &cols {
            let spot = Spot { key: (s.node, s.index), cell: Some((1, *col as u16)) };
            let open = |stage: &mut Stage| stage.act(|v, window, cx| v.edit_number(spot, window, cx));
            open(&mut stage);
            keys(&mut stage, "enter");
            assert_eq!(stage.doc(), loaded, "{ty} {name}: opening writes nothing");
            open(&mut stage);
            typed(&mut stage, "0,537");
            keys(&mut stage, "up enter");
            assert_eq!(held(&stage, 1, name), json!(numeric::add(0.537, range.step)), "{ty} {name}");
            assert_eq!(held(&stage, 0, &cols[0].1), json!(0.5), "the other row");
            open(&mut stage);
            typed(&mut stage, "-99999");
            keys(&mut stage, "enter");
            assert_eq!(held(&stage, 1, name), json!(range.min));
            stage.undo();
            stage.undo();
            assert_eq!(stage.doc(), loaded, "{ty} {name}: two edits, two steps");
        }
        // The pointer: a click opens the first number, a drag sideways scrubs it on its steps.
        let find = |stage: &mut Stage| {
            let b = stage.view.read_with(stage.cx, |v, _| {
                let graph = v.shared.graph.borrow();
                let n = &graph.nodes[s.node as usize];
                let r = geometry::control_rect(n, s.index as usize);
                (v.viewport.to_screen(r.origin, v.shared.bounds.get().unwrap()), r.size.width)
            });
            // Along the first row's line, from the right: the first press that opens a number.
            let y = b.0.y + px(24.0 + 11.0);
            (0..b.1 as i32).rev().step_by(6).map(|x| point(b.0.x + px(x as f32), y)).find(|p| {
                stage.click(*p);
                let found = open_spot(stage).is_some();
                if stage.doc() != loaded {
                    stage.undo();
                }
                found
            })
        };
        let at = find(&mut stage).expect("a click on a number opens it");
        keys(&mut stage, "escape");
        assert_eq!(stage.doc(), loaded);
        let cell = cols.iter().rev().find(|_| true).unwrap();
        stage.drag(at, point(at.x - px(24.0), at.y));
        assert_eq!(open_spot(&stage), None, "a drag is no click");
        assert_ne!(stage.doc(), loaded, "{ty}: the drag scrubs");
        assert_ne!(held(&stage, 0, &cell.1), Json::Null);
    }
}

/// The field goes with its card: another workflow on screen keeps the number typed, a removed node closes it.
#[gpui_kit::test]
fn the_field_goes_with_its_card(cx: &mut TestAppContext) {
    let (mut stage, [name, _], _) = stage(cx);
    let loaded = stage.doc();
    click_number(&mut stage, &name);
    typed(&mut stage, "0.3");
    stage.act(|v, _, cx| v.open_workflow(GraphDoc::new("Other"), None, cx));
    assert_eq!(open_spot(&stage), None);
    assert_eq!(stage.doc().nodes.len(), 0);
    // Its own workflow keeps what was typed, as one step to undo.
    stage.act(|v, _, cx| v.activate_workflow(0, cx));
    assert!(stage.doc().to_json_pretty().contains("0.3"), "{}", stage.doc().to_json_pretty());
    stage.undo();
    assert_eq!(stage.doc(), loaded);
    show(&mut stage, "n_node", &name, 1.0);
    click_number(&mut stage, &name);
    typed(&mut stage, "0.3");
    stage.act(|v, _, cx| {
        v.select_all(cx);
        v.delete(false, "Delete", cx);
    });
    assert_eq!(open_spot(&stage), None);
    assert_eq!(stage.view.read_with(stage.cx, |v, _| v.editor.scope().clone()), Scope::Root);
}

/// Where the keyboard rests goes with its card while somebody else edits the workflow, and back to the canvas when the card
/// is gone or another workflow is on screen.
#[gpui_kit::test]
fn the_keyboard_rests_on_its_own_number(cx: &mut TestAppContext) {
    let catalog = catalog();
    let (ty, ports) = sliders(&catalog).into_iter().next().expect("a slider");
    let port = ports[0].name.to_string();
    let mut doc = one(&ty, json!({}));
    let node = doc.nodes[&NodeId::new("n_node")].clone();
    doc.nodes.clear();
    for id in ["a", "b", "c"] {
        doc.nodes.insert(NodeId::new(id), node.clone());
    }
    let mut stage = Stage::open(doc, Some(catalog), cx);
    let rest = |stage: &mut Stage, node: &str| {
        let s = show(stage, node, &port, 1.0);
        stage.act(|v, window, cx| v.edit_number(Spot::slider((s.node, s.index)), window, cx));
        keys(stage, "enter");
        assert_eq!(open_spot(stage), None);
    };
    let gone = |stage: &mut Stage, id: &str| stage.act(|v, _, _| super::outside_tests::outside(v, json!([{"op": "remove_nodes", "scope": "root", "ids": [id]}])));
    let on_canvas = |stage: &mut Stage| stage.act(|v, window, _| v.focus.is_focused(window));

    rest(&mut stage, "b");
    gone(&mut stage, "a");
    assert_eq!(open_spot(&stage), None, "nothing opens by itself");
    keys(&mut stage, "enter");
    let b = stage.row("b", Side::Input, &port);
    assert_eq!(open_spot(&stage), Some(Spot::slider((b.node, b.index))), "Enter opens the number the keyboard was on");
    typed(&mut stage, "0.3");
    keys(&mut stage, "enter");
    assert_eq!(constant(&stage.doc(), "c", &port), None, "the other card keeps its number");

    gone(&mut stage, "b");
    assert!(on_canvas(&mut stage), "its card is gone: the canvas has the keyboard");
    keys(&mut stage, "enter");
    assert_eq!(open_spot(&stage), None);

    rest(&mut stage, "c");
    let same = stage.doc();
    stage.act(|v, _, cx| v.open_workflow(same, None, cx));
    assert!(on_canvas(&mut stage), "another workflow is on screen");
}
