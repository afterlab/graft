//! Moving around: the wheel, Space held and dragged, the edges, the arrows, fitting.

use gpui_kit::{Entity, KeyDownEvent, KeyUpEvent, Keystroke, Modifiers, MouseButton, ScrollDelta, ScrollEvent, TestAppContext, TouchPhase, VisualTestContext, Pixels, Point, point, px, size};
use graft_tokens::{canvas as tc, zoom};
use serde_json::{Value as Json, json};
use std::time::Duration;

use super::controls::WidgetSet;
use super::geometry;
use super::untouched_tests::{Case, Dir, case, files, frames, look, open};
use super::view::CanvasView;
use super::viewport::Viewport;

fn toggles(n: usize) -> Vec<Case> {
    (0..n).map(|_| case("toggle", "Boolean", Json::Null, json!({}), json!(true))).collect()
}

fn canvas<'a>(name: &str, n: usize, cx: &'a mut TestAppContext) -> (Entity<CanvasView>, &'a mut VisualTestContext) {
    let dir = Dir::new(name);
    let (manifest, graph) = files(&dir, &toggles(n));
    let (canvas, cx) = open(graph, manifest, WidgetSet::Rem, cx);
    cx.simulate_resize(size(px(1000.0), px(700.0)));
    frames(&canvas, cx);
    look(&canvas, 1.0, cx);
    canvas.update_in(cx, |v, window, cx| window.focus(&v.focus, cx));
    (canvas, cx)
}

fn view(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> Viewport {
    canvas.read_with(cx, |v, _| v.viewport)
}

fn wheel(lines: f32, modifiers: Modifiers, cx: &mut VisualTestContext) {
    let at = point(px(500.0), px(350.0));
    cx.simulate_event(ScrollEvent { position: at, delta: ScrollDelta::Lines(point(0.0, lines)), modifiers, touch_phase: TouchPhase::Moved, source: Default::default() });
}

fn settle(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) {
    for _ in 0..20 {
        cx.executor().advance_clock(Duration::from_millis(10));
        cx.run_until_parked();
    }
    frames(canvas, cx);
}

fn space(down: bool, cx: &mut VisualTestContext) {
    let keystroke = Keystroke::parse("space").unwrap();
    match down {
        true => cx.simulate_event(KeyDownEvent { keystroke, is_held: false, prefer_character_input: false }),
        false => cx.simulate_event(KeyUpEvent { keystroke }),
    }
    cx.run_until_parked();
}

fn drag(from: Point<Pixels>, to: Point<Pixels>, button: MouseButton, cx: &mut VisualTestContext) {
    cx.simulate_mouse_down(from, button, Modifiers::default());
    cx.simulate_mouse_move(to, button, Modifiers::default());
    cx.run_until_parked();
}

#[gpui_kit::test]
fn a_notch_of_the_wheel_zooms_about_an_eighth_and_eases_in(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("notch", 4, cx);
    wheel(-3.0, Modifiers::default(), cx);
    cx.executor().advance_clock(Duration::from_millis(30));
    cx.run_until_parked();
    let half = view(&canvas, cx).zoom;
    assert!(half < 1.0 && half > 1.0 / zoom::NOTCH, "on its way: {half}");
    settle(&canvas, cx);
    let z = view(&canvas, cx).zoom;
    assert!((z - 1.0 / zoom::NOTCH).abs() < 1e-3, "{z}");
    assert!((1.0 / z - 1.12).abs() < 0.01, "about 12 %: {z}");
    // The keys step as the wheel does.
    cx.simulate_keystrokes("ctrl-=");
    settle(&canvas, cx);
    assert!((view(&canvas, cx).zoom - 1.0).abs() < 1e-3);
    // Notches add up while one is on its way.
    wheel(-3.0, Modifiers::default(), cx);
    wheel(-3.0, Modifiers::default(), cx);
    settle(&canvas, cx);
    assert!((view(&canvas, cx).zoom - 1.0 / (zoom::NOTCH * zoom::NOTCH)).abs() < 1e-3);
}

#[gpui_kit::test]
fn reduced_motion_zooms_at_once(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("reduced", 4, cx);
    cx.update(|_, cx| cx.set_reduce_motion(true));
    wheel(-3.0, Modifiers::default(), cx);
    cx.run_until_parked();
    assert!((view(&canvas, cx).zoom - 1.0 / zoom::NOTCH).abs() < 1e-3);
}

#[gpui_kit::test]
fn shift_and_the_wheel_pan(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("shift", 4, cx);
    let before = view(&canvas, cx);
    wheel(-3.0, Modifiers::shift(), cx);
    frames(&canvas, cx);
    let side = view(&canvas, cx);
    assert!(side.zoom == before.zoom && side.center.x > before.center.x && side.center.y == before.center.y, "{side:?}");
    wheel(-3.0, Modifiers { shift: true, control: true, ..Modifiers::default() }, cx);
    frames(&canvas, cx);
    let down = view(&canvas, cx);
    assert!(down.center.x == side.center.x && down.center.y > side.center.y && down.zoom == before.zoom, "{down:?}");
}

#[gpui_kit::test]
fn space_held_and_dragged_pans_and_a_tap_opens_add_node(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("space", 1, cx);
    let open = |cx: &mut VisualTestContext| canvas.read_with(cx, |v, _| v.palette.is_some());
    let before = view(&canvas, cx);
    // Over a node, so that nothing on the card acts on the press.
    let node = canvas.read_with(cx, |v, _| v.viewport.rect_to_screen(geometry::node_bounds(&v.shared.graph.borrow().nodes[0]), v.shared.bounds.get().unwrap()).center());
    let (revision, values) = canvas.read_with(cx, |v, _| (v.editor.revision(), v.editor.doc().nodes.clone()));
    space(true, cx);
    frames(&canvas, cx);
    assert!(!open(cx), "nothing opens while it is held");
    drag(node, node + point(px(80.0), px(40.0)), MouseButton::Left, cx);
    cx.simulate_mouse_up(node + point(px(80.0), px(40.0)), MouseButton::Left, Modifiers::default());
    space(false, cx);
    let after = view(&canvas, cx);
    assert_eq!((after.center.x, after.center.y), (before.center.x - 80.0, before.center.y - 40.0));
    assert!(!open(cx), "a drag opens nothing");
    assert_eq!(canvas.read_with(cx, |v, _| (v.editor.revision(), v.editor.doc().nodes.clone())), (revision, values));
    space(true, cx);
    space(false, cx);
    assert!(open(cx), "a tap opens Add Node");
}

#[gpui_kit::test]
fn a_drag_held_at_the_edge_scrolls_the_canvas_until_it_stops(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("edge", 1, cx);
    let node = canvas.read_with(cx, |v, _| v.viewport.rect_to_screen(geometry::node_bounds(&v.shared.graph.borrow().nodes[0]), v.shared.bounds.get().unwrap()));
    let grab = point(node.center().x, node.top() + px(10.0));
    let edge = point(px(995.0), px(350.0));
    let x = |cx: &mut VisualTestContext| (view(&canvas, cx).center.x, canvas.read_with(cx, |v, _| v.shared.graph.borrow().nodes[0].pos.x));
    drag(grab, edge, MouseButton::Left, cx);
    let at = x(cx);
    settle(&canvas, cx);
    let moved = x(cx);
    assert!(moved.0 > at.0 + 50.0, "the view followed: {at:?} {moved:?}");
    assert!((moved.1 - at.1 - (moved.0 - at.0)).abs() < 30.0, "and the node stays under the pointer: {at:?} {moved:?}");
    cx.simulate_keystrokes("escape");
    let stopped = view(&canvas, cx);
    settle(&canvas, cx);
    assert_eq!(view(&canvas, cx), stopped, "Escape stops it");
}

/// A selection box held at the edge does not scroll the workflow out of the window.
#[gpui_kit::test]
fn a_box_held_at_the_edge_keeps_the_workflow_in_view(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("edge-box", 1, cx);
    drag(point(px(500.0), px(600.0)), point(px(995.0), px(600.0)), MouseButton::Left, cx);
    for _ in 0..40 {
        settle(&canvas, cx);
    }
    canvas.read_with(cx, |v, _| {
        let content = v.viewport.rect_to_screen(v.content_bounds().unwrap(), v.shared.bounds.get().unwrap());
        assert!(content.right() >= px(40.0), "{content:?}");
    });
}

#[gpui_kit::test]
fn the_arrows_pan_with_nothing_selected(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("arrows", 4, cx);
    let before = view(&canvas, cx);
    cx.simulate_keystrokes("right down");
    let after = view(&canvas, cx);
    assert!(after.center.x > before.center.x && after.center.y > before.center.y, "{before:?} {after:?}");
    assert_eq!(canvas.read_with(cx, |v, _| v.editor.doc().nodes.len()), 4);
}

#[gpui_kit::test]
fn a_workflow_too_large_to_read_opens_at_its_left_end(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("large", 1200, cx);
    canvas.update(cx, |v, _| v.pending_fit = true);
    frames(&canvas, cx);
    canvas.read_with(cx, |v, _| {
        assert_eq!(v.viewport.zoom, zoom::LOD_COMPACT);
        let content = v.content_bounds().unwrap();
        let left = v.viewport.rect_to_screen(content, v.shared.bounds.get().unwrap()).left();
        assert!(left > px(0.0) && left < px(2.0 * tc::FIT_MARGIN), "{left:?}");
    });
}

#[gpui_kit::test]
fn fit_zooms_to_the_selection_and_asked_again_to_everything(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas("fit", 30, cx);
    cx.simulate_keystrokes("f");
    frames(&canvas, cx);
    let all = view(&canvas, cx);
    canvas.update(cx, |v, cx| v.select(graft_graph::SelectOp::Set(vec![v.node_item(0).unwrap()]), cx));
    assert!(canvas.read_with(cx, |v, _| v.fits_selection()));
    cx.simulate_keystrokes("f");
    frames(&canvas, cx);
    assert!(view(&canvas, cx).zoom > all.zoom, "to the selection");
    cx.simulate_keystrokes("f");
    frames(&canvas, cx);
    assert_eq!(view(&canvas, cx), all, "and then everything");
}
