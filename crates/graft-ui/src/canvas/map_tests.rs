//! The minimap card, driven with the pointer and the keyboard as a person would.

use gpui_kit::{Bounds, Modifiers, MouseButton, Pixels, Point, TestAppContext, point, px, size};
use graft_engine::{JobId, NodeRunState, RunEvent};
use graft_graph::{GraphDoc, Item, Scope, SelectOp};
use graft_tokens::canvas::{minimap as mm, run_pill as pill};
use graft_types::NodeId;
use serde_json::json;
use std::time::Duration;

use super::minimap::Look;
use super::run_dock::RunDock;
use super::stage::Stage;
use super::viewport::Viewport;

/// Three rows of ten nodes, each wired to the next.
fn doc() -> GraphDoc {
    let id = |i: usize| format!("n{i}");
    let node = |i: usize| match i % 10 {
        0 => json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a"}}}),
        _ => json!({"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": format!("{}:{}", id(i - 1), if i % 10 == 1 { "value" } else { "text" })}}}),
    };
    let nodes: serde_json::Map<_, _> = (0..30).map(|i| (id(i), node(i))).collect();
    let places: serde_json::Map<_, _> = (0..30).map(|i| (id(i), json!({"pos": [(i % 10) * 400, (i / 10) * 500]}))).collect();
    serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": nodes, "layout": {"root": {"nodes": places}}})).unwrap()
}

fn open(cx: &mut TestAppContext) -> Stage<'_> {
    let mut stage = Stage::open(doc(), None, cx);
    stage.act(|v, _, _| v.settings.minimap = true);
    stage.look([600.0, 500.0], 0.7);
    stage
}

fn wait(stage: &mut Stage) {
    for _ in 0..20 {
        stage.cx.executor().advance_clock(Duration::from_millis(10));
        stage.cx.run_until_parked();
    }
    stage.settle();
}

#[track_caller]
fn bounds(stage: &mut Stage, what: &'static str) -> Bounds<Pixels> {
    stage.cx.debug_bounds(what).unwrap_or_else(|| panic!("no {what} on screen"))
}

fn view(stage: &Stage) -> Viewport {
    stage.view.read_with(stage.cx, |v, _| v.viewport)
}

/// Where the map shows a node, in the window.
fn block(stage: &mut Stage, id: &str) -> Bounds<Pixels> {
    let map = bounds(stage, "minimap");
    let b = stage.view.update(stage.cx, |v, _| {
        let ix = v.shared.graph.borrow().find(id).unwrap();
        v.map_plan(map.size).unwrap().block(ix)
    });
    Bounds::new(point(map.left() + px(b.left()), map.top() + px(b.top())), size(px(b.size.width), px(b.size.height)))
}

/// The frame of the view, in the window.
fn frame(stage: &mut Stage) -> Option<Bounds<Pixels>> {
    let map = bounds(stage, "minimap");
    let b = stage.view.update(stage.cx, |v, _| {
        let seen = v.viewport.visible(v.canvas_bounds().unwrap());
        v.map_plan(map.size).unwrap().view(seen)
    })?;
    Some(Bounds::new(point(map.left() + px(b.left()), map.top() + px(b.top())), size(px(b.size.width), px(b.size.height))))
}

fn tell(stage: &mut Stage, node: &str, state: NodeRunState) {
    stage.act(|v, _, cx| v.on_run_event(&RunEvent::NodeState { job: JobId("j".into()), node: node.into(), state }, None, cx));
}

fn press(stage: &mut Stage, at: Point<Pixels>, clicks: usize) {
    stage.hover(at);
    for n in 1..=clicks {
        let e = gpui_kit::MouseDownEvent { button: MouseButton::Left, position: at, modifiers: Modifiers::default(), click_count: n, first_mouse: false };
        stage.cx.simulate_event(e);
        stage.cx.simulate_event(gpui_kit::MouseUpEvent { button: MouseButton::Left, position: at, modifiers: Modifiers::default(), click_count: n });
    }
    wait(stage);
}

/// Enter down and up: a button acts when the key is let go.
fn push(stage: &mut Stage) {
    stage.cx.simulate_keystrokes("enter");
    stage.cx.simulate_event(gpui_kit::KeyUpEvent { keystroke: gpui_kit::Keystroke::parse("enter").unwrap() });
}

#[gpui_kit::test]
fn the_frame_moves_from_where_it_is_taken(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let (before, r) = (view(&stage), frame(&mut stage).unwrap());
    // Near its corner, where nothing runs.
    let corner = point(r.left() + px(3.0), r.top() + px(3.0));
    press(&mut stage, corner, 1);
    assert_eq!(view(&stage), before, "a press in the frame moves nothing");
    stage.drag(corner, point(corner.x + px(30.0), corner.y));
    wait(&mut stage);
    let moved = frame(&mut stage).unwrap();
    assert!((f32::from(moved.right() - r.right()) - 30.0).abs() < 1.0, "{moved:?} {r:?}");
    assert_eq!(view(&stage).center.y, before.center.y);
}

#[gpui_kit::test]
fn a_press_elsewhere_brings_the_view_there_and_the_map_stands_still(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let far = block(&mut stage, "n28");
    press(&mut stage, far.center(), 1);
    let there = view(&stage).center;
    assert!((there.x - 3300.0).abs() < 200.0, "{there:?}");
    assert_eq!(block(&mut stage, "n28"), far, "the blocks stay where they are");
    // Past the content too.
    stage.look([9000.0, 9000.0], 0.7);
    assert_eq!(block(&mut stage, "n28"), far);
    let (map, r) = (bounds(&mut stage, "minimap"), frame(&mut stage).unwrap());
    assert!(map.contains(&r.origin) && map.contains(&r.bottom_right()));
}

#[gpui_kit::test]
fn with_reduced_motion_a_jump_is_at_once(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let at = block(&mut stage, "n28").center();
    stage.cx.update(|_, cx| cx.set_reduce_motion(true));
    stage.hover(at);
    stage.cx.simulate_mouse_down(at, MouseButton::Left, Modifiers::default());
    stage.cx.run_until_parked();
    assert!((view(&stage).center.x - 3300.0).abs() < 200.0);
}

#[gpui_kit::test]
fn a_double_click_goes_to_a_node_or_shows_everything(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let at = block(&mut stage, "n28").center();
    press(&mut stage, at, 2);
    stage.view.read_with(stage.cx, |v, _| {
        assert_eq!(v.selected_nodes(), [NodeId::new("n28")]);
        let graph = v.shared.graph.borrow();
        let node = super::geometry::node_bounds(&graph.nodes[graph.find("n28").unwrap() as usize]);
        assert!(v.viewport.zoom >= graft_tokens::activity::REVEAL_MIN_ZOOM);
        assert!((v.viewport.center.x - node.center().x).abs() < 0.1);
    });
    let map = bounds(&mut stage, "minimap");
    press(&mut stage, point(map.left() + px(12.0), map.bottom() - px(3.0)), 2);
    assert_eq!(frame(&mut stage), None, "everything is in view, whatever is selected");
}

#[gpui_kit::test]
fn a_click_on_a_failed_node_goes_there_and_a_run_shows(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    tell(&mut stage, "n0", NodeRunState::Done { ms: 1 });
    tell(&mut stage, "n1", NodeRunState::Cached);
    tell(&mut stage, "n2", NodeRunState::Queued);
    tell(&mut stage, "n3", NodeRunState::Running { step: 3, total: 10, activity: String::new() });
    tell(&mut stage, "n28", NodeRunState::Failed { message: "no".into() });
    let map = bounds(&mut stage, "minimap");
    let looks: Vec<Look> = stage.view.update(stage.cx, |v, _| {
        let plan = v.map_plan(map.size).unwrap();
        let graph = v.shared.graph.borrow();
        ["n0", "n1", "n2", "n3", "n28", "n20"].iter().map(|id| plan.look(graph.find(id).unwrap()).unwrap()).collect()
    });
    assert_eq!(looks, [Look::Done, Look::Cached, Look::Waiting, Look::Running(30), Look::Failed, Look::Waiting], "n20 was not reached");
    let at = block(&mut stage, "n28").center();
    press(&mut stage, at, 1);
    stage.view.read_with(stage.cx, |v, _| assert_eq!(v.selected_nodes(), [NodeId::new("n28")]));
    // Its name and state after a rest.
    stage.hover(point(at.x + px(1.0), at.y));
    assert!(stage.cx.debug_bounds("minimap-hint").is_none());
    stage.cx.executor().advance_clock(pill::HINT_DELAY);
    stage.settle();
    let (hint, card) = (bounds(&mut stage, "minimap-hint"), bounds(&mut stage, "minimap-card"));
    assert!(!hint.intersects(&card) && hint.right() <= card.right() + px(1.0), "{hint:?}");
}

#[gpui_kit::test]
fn a_step_draws_the_card_and_no_other_layer_but_the_notes(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    tell(&mut stage, "n1", NodeRunState::Running { step: 0, total: 1000, activity: String::new() });
    let drawn = |stage: &Stage| stage.view.read_with(stage.cx, |v, cx| (v.drawn, v.map_card.read(cx).drawn));
    let step = |stage: &mut Stage, step: u32| {
        let e = RunEvent::NodeProgress { job: JobId("j".into()), node: "n1".into(), step, total: 1000, activity: String::new(), message: None };
        stage.view.update(stage.cx, |v, cx| v.on_run_event(&e, None, cx));
        stage.cx.run_until_parked();
    };
    let (layers, card) = drawn(&stage);
    for n in 1..=9 {
        step(&mut stage, n);
    }
    assert_eq!(drawn(&stage), (layers, card), "less than a percent");
    step(&mut stage, 10);
    let (after, card_after) = drawn(&stage);
    assert_eq!(card_after, card + 1);
    assert_eq!((after[0], after[1], after[3]), (layers[0], layers[1], layers[3]), "wires, cards and widgets stand still");
}

#[gpui_kit::test]
fn a_dragged_node_moves_on_the_map_at_once(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let before = block(&mut stage, "n1");
    let head = stage.view.read_with(stage.cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let n = &graph.nodes[graph.find("n1").unwrap() as usize];
        v.viewport.to_screen(point(n.pos.x + n.width / 2.0, n.pos.y + 10.0), v.canvas_bounds().unwrap())
    });
    stage.hover(head);
    stage.cx.simulate_mouse_down(head, MouseButton::Left, Modifiers::default());
    stage.cx.simulate_mouse_move(point(head.x, head.y + px(140.0)), Some(MouseButton::Left), Modifiers::default());
    stage.cx.run_until_parked();
    let now = block(&mut stage, "n1");
    assert!(now.top() > before.top() + px(3.0), "while the button is still down: {before:?} {now:?}");
}

#[gpui_kit::test]
fn a_narrow_canvas_folds_the_map_and_its_switch_opens_it(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    stage.cx.simulate_resize(size(px(800.0), px(700.0)));
    stage.settle();
    stage.settle();
    assert!(stage.cx.debug_bounds("minimap").is_none());
    let bar = bounds(&mut stage, "zoom-controls");
    stage.act(|v, window, cx| window.focus(&v.focus, cx));
    stage.cx.simulate_keystrokes("ctrl-alt-m");
    stage.settle();
    bounds(&mut stage, "minimap");
    assert_eq!(bounds(&mut stage, "zoom-controls"), bar, "the bar stays");
    // A click elsewhere closes it, and what was chosen is as it was.
    stage.click(point(px(60.0), px(60.0)));
    assert!(stage.cx.debug_bounds("minimap").is_none());
    let button = bounds(&mut stage, "zoom-map").center();
    stage.click(button);
    bounds(&mut stage, "minimap");
    stage.click(button);
    assert!(stage.cx.debug_bounds("minimap").is_none(), "its button closes it too");
    stage.view.read_with(stage.cx, |v, _| assert!(v.settings.minimap));
}

#[gpui_kit::test]
fn a_canvas_as_low_as_at_twice_the_size_with_the_queue_shows_the_whole_bar(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    // A window of 1600 x 1000 at 200 % leaves this much beside an open Queue. (The scale itself is one for all tests.)
    stage.cx.simulate_resize(size(px(800.0), px(186.0)));
    stage.settle();
    stage.settle();
    let card = bounds(&mut stage, "minimap-card");
    let folded = stage.cx.debug_bounds("minimap").is_none();
    assert!(folded && card.top() >= px(0.0) && card.bottom() <= px(186.0), "{card:?}");
}

#[gpui_kit::test]
fn the_corner_resizes_the_card_and_a_double_click_resets_it(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let before = bounds(&mut stage, "minimap-card");
    let grip = bounds(&mut stage, "minimap-size").center();
    stage.drag(grip, point(grip.x - px(40.0), grip.y - px(30.0)));
    let after = bounds(&mut stage, "minimap-card");
    assert_eq!((after.right(), after.bottom()), (before.right(), before.bottom()));
    assert_eq!((after.size.width - before.size.width, after.size.height - before.size.height), (px(40.0), px(30.0)));
    stage.drag(after.origin + point(px(4.0), px(4.0)), point(px(0.0), px(0.0)));
    stage.view.read_with(stage.cx, |v, _| assert_eq!(v.settings.minimap_size, mm::MAX));
    let grip = bounds(&mut stage, "minimap-size").center();
    press(&mut stage, grip, 2);
    stage.view.read_with(stage.cx, |v, _| assert_eq!(v.settings.minimap_size, mm::SIZE));
}

#[gpui_kit::test]
fn the_bar_drags_the_card_to_another_corner(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let plus = bounds(&mut stage, "zoom-in").center();
    let zoom = view(&stage).zoom;
    stage.drag(plus, point(px(200.0), px(60.0)));
    stage.view.read_with(stage.cx, |v, _| assert_eq!(v.minimap_place(), RunDock::TopLeft));
    assert_eq!(view(&stage).zoom, zoom, "the drag pressed no button");
    let (map, bar) = (bounds(&mut stage, "minimap"), bounds(&mut stage, "zoom-controls"));
    assert!(bar.bottom() <= map.top(), "the map is on the inner side");
}

/// A fitted view is fitted again around the card where it is now; one that was moved stays.
#[gpui_kit::test]
fn a_card_that_moves_covers_no_node_of_a_fitted_view(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let clear = |stage: &mut Stage| {
        let card = bounds(stage, "minimap-card");
        stage.view.read_with(stage.cx, |v, _| {
            let canvas = v.canvas_bounds().unwrap();
            let graph = v.shared.graph.borrow();
            !graph.nodes.iter().any(|n| v.viewport.rect_to_screen(super::geometry::node_bounds(n), canvas).intersects(&card))
        })
    };
    stage.act(|v, _, cx| v.fit(cx));
    for corner in RunDock::CORNERS {
        stage.act(|v, _, cx| v.set_minimap_place(corner, cx));
        stage.settle();
        assert!(clear(&mut stage), "{corner:?}");
    }
    stage.look([600.0, 500.0], 0.7);
    let before = view(&stage);
    stage.act(|v, _, cx| v.set_minimap_place(RunDock::TopLeft, cx));
    assert_eq!(view(&stage), before);
}

#[gpui_kit::test]
fn the_keyboard_moves_zooms_and_leaves(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let at = block(&mut stage, "n14").center();
    press(&mut stage, at, 1);
    let before = view(&stage);
    stage.cx.simulate_keystrokes("right");
    wait(&mut stage);
    let quarter = 1600.0 / before.zoom / 4.0;
    assert!((view(&stage).center.x - before.center.x - quarter).abs() < 1.0);
    stage.cx.simulate_keystrokes("-");
    wait(&mut stage);
    assert!(view(&stage).zoom < before.zoom);
    stage.cx.simulate_keystrokes("shift-up");
    wait(&mut stage);
    stage.view.read_with(stage.cx, |v, _| assert_eq!(v.settings.minimap_size, [mm::SIZE[0], mm::SIZE[1] + mm::SIZE_STEP]));
    stage.cx.simulate_keystrokes("enter");
    wait(&mut stage);
    assert_eq!(frame(&mut stage), None);
    stage.cx.simulate_keystrokes("escape");
    stage.settle();
    assert!(stage.act(|v, window, _| v.focus.is_focused(window)));
    // The buttons by Tab and the arrows.
    let zoom = view(&stage).zoom;
    stage.act(|v, window, cx| window.focus(&v.map_card.read(cx).bar_focus(5), cx));
    push(&mut stage);
    wait(&mut stage);
    assert!(view(&stage).zoom > zoom);
    stage.cx.simulate_keystrokes("left left");
    push(&mut stage);
    wait(&mut stage);
    assert!((view(&stage).zoom - zoom).abs() < 1e-3, "minus takes it back");
}

#[gpui_kit::test]
fn fit_says_what_it_does(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let says = |stage: &mut Stage| {
        let card = stage.view.read_with(stage.cx, |v, _| v.map_card.clone());
        card.update(stage.cx, |card, cx| card.said(cx)).unwrap_or_default()
    };
    let fit = |stage: &mut Stage| {
        let at = bounds(stage, "zoom-fit").center();
        stage.hover(at);
        stage.cx.executor().advance_clock(pill::HINT_DELAY);
        stage.settle();
        says(stage)
    };
    assert_eq!(fit(&mut stage), "Zoom to Fit (F)");
    stage.act(|v, _, cx| v.select(SelectOp::Set(vec![Item::Node(Scope::Root, NodeId::new("n3"))]), cx));
    assert_eq!(says(&mut stage), "Zoom to Selection (F)");
    let at = bounds(&mut stage, "zoom-fit").center();
    stage.click(at);
    stage.hover(point(px(300.0), px(300.0)));
    assert_eq!(fit(&mut stage), "Zoom to Fit (F)", "it shows the selection now");
    stage.click(at);
    stage.hover(point(px(300.0), px(300.0)));
    stage.act(|v, _, cx| v.select(SelectOp::Clear, cx));
    assert_eq!(fit(&mut stage), "Everything is in view");
}

/// What the map adds to a frame of a pan, and to one step of a run, in a workflow of 1,500 nodes.
#[gpui_kit::test]
#[ignore = "a measurement"]
fn a_large_workflow_costs_little(cx: &mut TestAppContext) {
    let nodes: serde_json::Map<_, _> = (0..1500).map(|i| (format!("n{i}"), json!({"type": "graft.std@1.0/String", "inputs": {}}))).collect();
    let places: serde_json::Map<_, _> = (0..1500).map(|i| (format!("n{i}"), json!({"pos": [(i % 50) * 400, (i / 50) * 300]}))).collect();
    let doc = serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": nodes, "layout": {"root": {"nodes": places}}})).unwrap();
    let mut stage = Stage::open(doc, None, cx);
    let mut time = |what: &str, on: bool, step: &dyn Fn(&mut Stage, usize)| {
        stage.act(|v, _, cx| v.set_minimap_enabled(on, cx));
        stage.look([3000.0, 3000.0], 0.7);
        let mut took: Vec<f32> = (0..200)
            .map(|n| {
                let t = std::time::Instant::now();
                step(&mut stage, n);
                stage.cx.run_until_parked();
                t.elapsed().as_secs_f32() * 1000.0
            })
            .collect();
        took.sort_by(f32::total_cmp);
        println!("{what}, map {on}: {:.2} ms, worst {:.2} ms", took[100], took[199]);
    };
    for on in [false, true, false, true] {
        time("a pan", on, &|s, n| s.view.update(s.cx, |v, cx| {
            v.pan(point(px(if n % 40 < 20 { 9.0 } else { -9.0 }), px(0.0)));
            cx.notify();
        }));
        time("a step", on, &|s, n| {
            let e = RunEvent::NodeState { job: JobId("j".into()), node: "n400".into(), state: NodeRunState::Running { step: n as u32, total: 100, activity: String::new() } };
            s.view.update(s.cx, |v, cx| v.on_run_event(&e, None, cx));
        });
    }
}

#[gpui_kit::test]
fn a_drag_of_the_canvas_never_loses_the_workflow(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    for _ in 0..30 {
        stage.cx.simulate_mouse_down(point(px(1500.0), px(500.0)), MouseButton::Middle, Modifiers::default());
        stage.cx.simulate_mouse_move(point(px(20.0), px(500.0)), Some(MouseButton::Middle), Modifiers::default());
        stage.cx.simulate_mouse_up(point(px(20.0), px(500.0)), MouseButton::Middle, Modifiers::default());
    }
    stage.settle();
    stage.view.read_with(stage.cx, |v, _| {
        let content = v.viewport.rect_to_screen(v.content_bounds().unwrap(), v.canvas_bounds().unwrap());
        assert!(content.right() >= px(40.0), "{content:?}");
    });
    // A view that was saved far away comes back, and is not pulled back by a small move.
    stage.look([90_000.0, 500.0], 0.7);
    stage.act(|v, _, _| v.pan(point(px(70.0), px(0.0))));
    assert!((view(&stage).center.x - 89_900.0).abs() < 1.0);
}
