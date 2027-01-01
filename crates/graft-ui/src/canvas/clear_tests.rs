//! What the cards over the canvas (the minimap group, the Run widget and its deck) leave to be seen of a workflow.

use gpui_kit::{AppContext as _, Bounds, EmptyView, TestAppContext, px, size};
use graft_graph::{GraphDoc, Scope};
use graft_tokens::zoom;
use std::rc::Rc;

use super::geometry;
use super::run_dock::RunDock;
use super::stage::Stage;

fn open(doc: GraphDoc, cx: &mut TestAppContext) -> Stage<'_> {
    let mut stage = Stage::open(doc, None, cx);
    stage.act(|v, _, cx| {
        v.settings.minimap = true;
        let empty = cx.new(|_| EmptyView);
        v.set_run_widget(empty.into(), Rc::default());
    });
    stage.settle();
    stage
}

fn template(name: &str) -> GraphDoc {
    let all = graft_core::templates::templates();
    let found = all.iter().find(|t| t.name == name);
    found.expect("a template").new_document()
}

/// How many cards are covered, and whether every one is in the canvas.
fn seen(stage: &mut Stage) -> (usize, bool) {
    stage.view.read_with(stage.cx, |v, _| {
        let canvas = v.canvas_bounds().expect("drawn");
        let graph = v.shared.graph.borrow();
        let whole = graph.nodes.iter().all(|n| {
            super::place::holds(canvas, v.viewport.rect_to_screen(geometry::node_bounds(n), canvas))
        });
        drop(graph);
        (v.covered(&v.viewport, canvas), whole)
    })
}

/// Every place of the Run widget, with the minimap in a corner that is free.
fn places() -> impl Iterator<Item = (RunDock, RunDock)> {
    let free = |run| RunDock::CORNERS.into_iter().filter(move |c| *c != run);
    RunDock::ALL.into_iter().flat_map(move |run| free(run).map(move |map| (run, map)))
}

fn place(stage: &mut Stage, (run, map): (RunDock, RunDock)) {
    stage.act(|v, _, _| {
        v.settings.run_widget = run;
        v.settings.minimap_place = map;
    });
    stage.settle();
}

#[gpui_kit::test]
fn tidy_up_leaves_everything_in_view_and_clear_of_the_cards(cx: &mut TestAppContext) {
    let mut stage = open(template("sdxl-text-to-image"), cx);
    let far = |stage: &mut Stage| {
        stage.act(|v, _, cx| {
            let ids = v.shared.graph.borrow().nodes.iter().take(3).map(|n| graft_types::NodeId::new(n.id.as_ref())).collect();
            let op = graft_graph::EditOp::MoveNodes { scope: Scope::Root, ids, delta: [-3000.0, 2100.0] };
            v.transact(graft_graph::Transaction { ops: vec![op], label: None, coalesce: None }, cx);
        });
        stage.look([0.0, 0.0], 1.0);
    };
    for at in places().step_by(3) {
        place(&mut stage, at);
        far(&mut stage);
        assert!(!seen(&mut stage).1);
        stage.act(|v, _, cx| v.tidy_up(cx));
        // The view travels there.
        for _ in 0..40 {
            stage.cx.executor().advance_clock(std::time::Duration::from_millis(16));
            stage.settle();
        }
        assert_eq!(seen(&mut stage), (0, true), "{at:?}");
    }
}

/// Opened or fitted, no node lies under a card, also when the Run widget stands on a side and its deck opens.
#[gpui_kit::test]
fn a_workflow_that_is_shown_whole_is_clear_of_the_cards(cx: &mut TestAppContext) {
    let names = ["sdxl-text-to-image", "zimage-turbo", "wan22-s2v-speech-to-video", "sdxl-hires-fix"];
    let mut stage = open(template(names[0]), cx);
    for name in names {
        stage.act(|v, _, cx| v.open_workflow(template(name), None, cx));
        for (w, h) in [(1600.0, 1000.0), (1100.0, 640.0)] {
            stage.cx.simulate_resize(size(px(w), px(h)));
            for at in places() {
                place(&mut stage, at);
                stage.act(|v, _, cx| v.fit(cx));
                stage.settle();
                assert_eq!(seen(&mut stage), (0, true), "{name} {w}x{h} {at:?}");
            }
        }
    }
}

/// What a window of 1100 px leaves of the canvas at 200 %, with a side panel open and without: the Run widget and the
/// button of the map stand side by side, and the workflow shows above them.
#[gpui_kit::test]
fn a_small_window_at_twice_the_size_shows_the_workflow_above_the_cards(cx: &mut TestAppContext) {
    let mut stage = open(template("zimage-turbo"), cx);
    for name in ["zimage-turbo", "sdxl-text-to-image", "flux2-klein-text-to-image"] {
        for w in [330.0, 550.0] {
            stage.act(|v, _, cx| v.open_workflow(template(name), None, cx));
            stage.cx.simulate_resize(size(px(w), px(256.0)));
            place(&mut stage, (RunDock::Bottom, RunDock::BottomRight));
            stage.act(|v, _, cx| {
                v.fit_on_open(v.canvas_bounds().unwrap());
                cx.notify();
            });
            stage.settle();
            let (run, map, clear) = stage.view.read_with(stage.cx, |v, _| {
                let canvas = v.canvas_bounds().unwrap();
                let (run, map) = (v.run_widget_rect(v.run_dock()).unwrap().0, v.map_card_geometry().unwrap().bounds);
                let graph = v.shared.graph.borrow();
                let cards = graph.nodes.iter().map(|n| v.viewport.rect_to_screen(geometry::node_bounds(n), canvas));
                (run, map, cards.filter(|r| super::place::holds(canvas, *r) && !r.intersects(&run) && !r.intersects(&map)).count())
            });
            assert!(clear > 0, "{name} {w}: a node shows whole");
            assert!(run.right() <= map.left() && run.bottom() == map.bottom(), "{run:?} {map:?}");
        }
    }
}

/// What 200 % leaves of the canvas beside an open panel, and a large one: the hint of an empty workflow stands in the
/// middle, with room at both sides and above the Run widget.
#[gpui_kit::test]
fn the_hint_of_an_empty_workflow_has_room(cx: &mut TestAppContext) {
    let empty = serde_json::from_value(serde_json::json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": {}}));
    let mut stage = open(empty.unwrap(), cx);
    for (w, h) in [(330.0, 256.0), (440.0, 406.0), (1600.0, 1000.0)] {
        stage.cx.simulate_resize(size(px(w), px(h)));
        place(&mut stage, (RunDock::Bottom, RunDock::BottomRight));
        stage.act(|_, _, cx| cx.notify());
        stage.settle();
        let hint = stage.cx.debug_bounds("canvas-empty").expect("the hint");
        let (canvas, run) = stage.view.read_with(stage.cx, |v, _| (v.canvas_bounds().unwrap(), v.run_widget_rect(v.run_dock()).unwrap().0));
        assert!(hint.left() >= canvas.left() + px(8.0) && hint.right() <= canvas.right() - px(8.0), "{w}x{h}: {hint:?}");
        assert!(hint.top() >= canvas.top() && hint.bottom() <= run.top(), "{w}x{h}: {hint:?} over {run:?}");
        assert!((hint.center().x - canvas.center().x).abs() <= px(1.0), "{w}x{h}: {hint:?}");
    }
}

/// A workflow too wide to be read whole opens at its left end, and what shows of it is clear of the cards.
#[gpui_kit::test]
fn a_wide_workflow_opens_clear_of_the_cards(cx: &mut TestAppContext) {
    let wide = |rows: usize| -> GraphDoc {
        let id = |i: usize| format!("n{i}");
        let node = |_| serde_json::json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a"}}});
        let at = |i: usize| serde_json::json!({"pos": [(i / rows) * 400, (i % rows) * 260]});
        let nodes: serde_json::Map<_, _> = (0..40 * rows).map(|i| (id(i), node(i))).collect();
        let places: serde_json::Map<_, _> = (0..40 * rows).map(|i| (id(i), at(i))).collect();
        serde_json::from_value(serde_json::json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": nodes, "layout": {"root": {"nodes": places}}})).unwrap()
    };
    let mut stage = open(wide(3), cx);
    for (w, h) in [(1600.0, 1000.0), (1100.0, 640.0)] {
        stage.cx.simulate_resize(size(px(w), px(h)));
        for at in places() {
            place(&mut stage, at);
            stage.act(|v, _, cx| {
                let canvas: Bounds<_> = v.canvas_bounds().unwrap();
                v.fit_on_open(canvas);
                cx.notify();
            });
            stage.settle();
            let zoom_now = stage.view.read_with(stage.cx, |v, _| v.viewport.zoom);
            assert_eq!(zoom_now, zoom::LOD_COMPACT, "it can be read");
            assert_eq!(seen(&mut stage).0, 0, "{w}x{h} {at:?}");
        }
    }
}

/// "Starting Python" is longer than most tags: a title it would lie on stays whole, and the tag moves up onto the edge.
#[gpui_kit::test]
fn a_tag_never_lies_on_the_title(cx: &mut TestAppContext) {
    let mut stage = open(template("sdxl-text-to-image"), cx);
    stage.act(|v, window, _| {
        let canvas = v.canvas_bounds().expect("drawn");
        let mut node = v.shared.graph.borrow().nodes[0].clone();
        let r = v.viewport.rect_to_screen(geometry::node_bounds(&node), canvas);
        let mut fits = |title: &str, tag: &str| {
            node.title = title.to_owned().into();
            super::activity_paint::tag_fits(window, &node, &tag.to_owned().into(), r, &v.viewport)
        };
        assert!(fits("Sampler", "Starting Python"));
        assert!(!fits("Text Encode for the first picture", "Starting Python"));
        assert!(!fits("A title that is longer than the card it stands on, by far", "3 s"));
    });
}
