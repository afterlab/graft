//! Editing on the cards, as a person does it: with the pointer, the wheel and the keyboard.

use gpui_kit::{Bounds, Entity, Modifiers, Pixels, Point, ScrollDelta, ScrollEvent, TestAppContext, TouchPhase, VisualTestContext, point, px, size};
use graft_graph::Scope;
use serde_json::{Value as Json, json};

use super::controls::{Key, WidgetSet};
use super::geometry;
use super::untouched_tests::{Case, Dir, case, constant, doc, files, frames, key, look, open};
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
