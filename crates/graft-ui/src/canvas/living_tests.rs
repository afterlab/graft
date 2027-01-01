//! Data on the wires while a workflow runs: which wires move, when, and what the frames of the motion redraw.

use super::living::Living;
use super::model::Side::{Input, Output};
use super::motion::Next;
use super::stage::Stage;
use super::view::CanvasView;
use gpui_kit::{TestAppContext, WindowVisibility};
use graft_engine::{JobId, NodeRunState, RunEvent};
use graft_graph::{GraphDoc, Scope};
use graft_tokens::activity as act;
use graft_types::SubgraphId;
use serde_json::json;
use std::time::{Duration, Instant};

/// `a` feeds `b` through a reroute, `b` feeds `c` through a Set and a Get, `c` feeds `d` through the bypassed `off`, `d`
/// feeds the group `g`, `g` feeds `end`. `c` is collapsed; `far` stands alone.
fn doc() -> GraphDoc {
    let text = |from: &str| json!({"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": from}}});
    let mut off = text("c:text");
    off["mode"] = json!("bypass");
    serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {
            "a": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a"}}},
            "b": text("a:value"),
            "set": {"type": "graft.std@1.0/Set", "inputs": {"name": {"value": "text"}, "value": {"from": "b:text"}}},
            "get": {"type": "graft.std@1.0/Get", "inputs": {"name": {"value": "text"}}},
            "c": text("get:value"),
            "off": off,
            "d": text("off:text"),
            "g": {"type": "@sub/sg", "inputs": {"first": {"from": "d:text"}}},
            "end": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "g:text"}}},
            "far": {"type": "graft.std@1.0/String", "inputs": {}},
        },
        "subgraphs": {"sg": {"title": "Join",
            "inputs": [{"name": "first", "type": "String"}],
            "outputs": [{"name": "text", "type": "String", "from": "in2:text"}],
            "nodes": {"in1": text("$in:first"), "in2": text("in1:text")}}},
        "layout": {
            "root": {
                "nodes": {
                    "a": {"pos": [0, 0]}, "b": {"pos": [400, 0]}, "set": {"pos": [800, 0]}, "get": {"pos": [0, 400]},
                    "c": {"pos": [400, 400], "collapsed": true}, "off": {"pos": [800, 400]}, "d": {"pos": [1200, 400]},
                    "g": {"pos": [0, 800]}, "end": {"pos": [400, 800]}, "far": {"pos": [9000, 9000]},
                },
                "reroutes": {"r": [370.0, 200.0]},
                "routes": {"b:parts.0": ["r"]},
            },
            "sg": {"nodes": {"$in": {"pos": [0, 0]}, "in1": {"pos": [400, 0]}, "in2": {"pos": [800, 0]}, "$out": {"pos": [1200, 0]}}},
        },
    })).unwrap()
}

fn open(cx: &mut TestAppContext) -> Stage<'_> {
    let mut stage = Stage::open(doc(), None, cx);
    stage.look([800.0, 500.0], 0.7);
    tell(&mut stage, RunEvent::JobStarted { job: job() });
    stage
}

fn job() -> JobId {
    JobId("j".into())
}

fn tell(stage: &mut Stage, event: RunEvent) {
    stage.act(|v, _, cx| v.on_run_event(&event, None, cx));
}

fn state(stage: &mut Stage, node: &str, state: NodeRunState) {
    tell(stage, RunEvent::NodeState { job: job(), node: node.into(), state });
}

fn run(stage: &mut Stage, node: &str) {
    state(stage, node, NodeRunState::Running { step: 0, total: 0, activity: String::new() });
}

fn done(stage: &mut Stage, node: &str) {
    state(stage, node, NodeRunState::Done { ms: 1 });
}

/// Wires as "from>to" card ids.
fn named(v: &CanvasView, wires: impl IntoIterator<Item = u32>) -> Vec<String> {
    let graph = v.shared.graph.borrow();
    let id = |ix: u32| graph.nodes[ix as usize].id.to_string();
    let mut out: Vec<String> = wires.into_iter().map(|w| &graph.wires[w as usize]).map(|w| format!("{}>{}", id(w.from.0), id(w.to.0))).collect();
    out.sort();
    out
}

fn flowing(stage: &Stage) -> Vec<String> {
    stage.view.read_with(stage.cx, |v, _| {
        let now = Instant::now();
        named(v, v.living.flowing().into_iter().filter(|w| v.living.strength(*w, now, true) > 0.0))
    })
}

/// The wires a pulse is on `after` from now.
fn pulses(stage: &Stage, after: Duration) -> Vec<String> {
    stage.view.read_with(stage.cx, |v, _| named(v, v.living.travelling(&v.shared.graph.borrow(), Instant::now() + after).into_iter().map(|(w, _)| w)))
}

fn next(stage: &Stage) -> Next {
    stage.view.read_with(stage.cx, |v, _| v.next)
}

fn drawn(stage: &Stage) -> [usize; 4] {
    stage.view.read_with(stage.cx, |v, _| v.drawn)
}

const SOON: Duration = Duration::from_millis(60);

#[gpui_kit::test]
fn dashes_run_on_the_wires_into_a_running_node(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    assert!(flowing(&stage).is_empty());
    run(&mut stage, "b");
    assert_eq!(flowing(&stage), ["a>b"], "through its reroute");
    let from = stage.row("a", Output, "value");
    assert_eq!(stage.view.read_with(stage.cx, |v, _| v.scene.lit.iter().copied().collect::<Vec<_>>()), [from]);
    run(&mut stage, "d");
    assert_eq!(flowing(&stage), ["a>b", "c>off", "off>d"], "two at once, one of them through a bypassed node");
    done(&mut stage, "b");
    done(&mut stage, "d");
    assert!(flowing(&stage).is_empty());
    run(&mut stage, "c");
    assert_eq!(flowing(&stage), ["b>set", "get>c"], "from the Set its Get reads, into a collapsed node");
    run(&mut stage, "g/in1");
    assert_eq!(flowing(&stage), ["b>set", "d>g", "get>c"], "a group runs while a node in it does");
}

#[gpui_kit::test]
fn a_finished_node_sends_one_pulse_and_a_cached_one_none(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    state(&mut stage, "a", NodeRunState::Cached);
    assert!(pulses(&stage, SOON).is_empty(), "a cached node made nothing");
    // Quicker than a frame: no word of it running came.
    done(&mut stage, "d");
    assert_eq!(pulses(&stage, SOON), ["d>g"]);
    assert!(pulses(&stage, act::TRAVEL_MAX).is_empty(), "and it is over");
    // The elements of a list report one by one.
    for _ in 0..20 {
        run(&mut stage, "d");
        done(&mut stage, "d");
    }
    assert_eq!(pulses(&stage, SOON), ["d>g"], "one at a time");
    state(&mut stage, "b", NodeRunState::Failed { message: "no".into() });
    assert_eq!(pulses(&stage, SOON), ["d>g"]);
}

#[gpui_kit::test]
fn a_pulse_goes_on_where_the_value_goes(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    done(&mut stage, "b");
    assert_eq!(pulses(&stage, SOON), ["b>set"]);
    assert_eq!(pulses(&stage, act::TRAVEL_MIN + SOON), ["get>c"], "out of the Get when it reached the Set");
    done(&mut stage, "c");
    let later = pulses(&stage, SOON);
    assert_eq!(later, ["b>set"], "a node that was quicker than the pulse waits for it");
    let all: Vec<String> = (0..40).flat_map(|i| pulses(&stage, Duration::from_millis(50 * i))).collect();
    assert!(all.contains(&"c>off".into()) && all.contains(&"off>d".into()), "through the bypassed node: {all:?}");
}

#[gpui_kit::test]
fn a_group_sends_its_pulse_when_all_of_it_is_done(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    done(&mut stage, "g/in1");
    assert!(pulses(&stage, SOON).is_empty(), "a node in it still waits");
    done(&mut stage, "g/in2");
    assert_eq!(pulses(&stage, SOON), ["g>end"]);
    // Inside the group the same nodes are cards of their own.
    stage.act(|v, _, cx| {
        v.editor.open_scope(Scope::Subgraph(SubgraphId::new("sg")));
        v.refresh(cx);
    });
    assert!(pulses(&stage, SOON).is_empty(), "another graph starts quiet");
    run(&mut stage, "g/in1");
    assert_eq!(flowing(&stage), ["$in>in1"]);
    done(&mut stage, "g/in1");
    done(&mut stage, "g/in2");
    let all: Vec<String> = (0..30).flat_map(|i| pulses(&stage, Duration::from_millis(50 * i))).collect();
    assert!(all.contains(&"in1>in2".into()) && all.contains(&"in2>$out".into()), "{all:?}");
}

/// A frame of the motion draws the moving parts alone.
#[gpui_kit::test]
fn a_moving_frame_leaves_the_cards_alone(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    run(&mut stage, "b");
    assert_eq!(next(&stage), Next::Frame);
    let before = drawn(&stage);
    let live = stage.view.read_with(stage.cx, |v, _| v.live.clone());
    for _ in 0..5 {
        stage.view.update(stage.cx, |v, _| v.next = Next::Never);
        live.update(stage.cx, |_, cx| cx.notify());
        stage.cx.run_until_parked();
        assert_eq!(next(&stage), Next::Frame, "the moving parts were drawn");
    }
    assert_eq!(drawn(&stage), before, "and nothing else");
    // Any change of the canvas draws every layer again.
    stage.settle();
    let after = drawn(&stage);
    assert!(before.iter().zip(after).all(|(b, a)| a > *b), "{before:?} {after:?}");
}

/// Steps and previews of a running node in view draw its marks again, not the cards.
#[gpui_kit::test]
fn a_step_leaves_the_cards_alone(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    run(&mut stage, "b");
    let step = |node: &str, step| RunEvent::NodeProgress { job: job(), node: node.into(), step, total: 9, activity: String::new(), message: None };
    let preview = |side: u32| RunEvent::NodePreview { job: job(), node: "b".into(), step: 1, width: side, height: side, rgb: vec![9; (side * side * 3) as usize] };
    let hear = |stage: &mut Stage, event: RunEvent| {
        let before = drawn(stage)[1];
        stage.view.update(stage.cx, |v, cx| v.on_run_event(&event, None, cx));
        stage.cx.run_until_parked();
        drawn(stage)[1] - before
    };
    assert_eq!(hear(&mut stage, step("b", 1)), 0);
    assert!(hear(&mut stage, preview(8)) > 0, "the card grows for the first preview");
    assert_eq!(hear(&mut stage, preview(8)), 0);
    assert_eq!(hear(&mut stage, step("b", 2)), 0);
    assert!(hear(&mut stage, preview(4)) > 0, "a preview of another size can change the card");
    let tag = |stage: &Stage| stage.view.read_with(stage.cx, |v, _| v.runs.visual("b", false).map(|v| v.tag.to_string()));
    assert_eq!(tag(&stage).as_deref(), Some("2/9"));
    assert!(stage.view.read_with(stage.cx, |v, _| v.parked_retired.is_empty()), "replaced pictures are released");
    // Out of view the pill at the edge tells the step.
    run(&mut stage, "far");
    assert!(hear(&mut stage, step("far", 1)) > 0);
}

#[gpui_kit::test]
fn nothing_moves_where_nobody_sees_it(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    assert_eq!(next(&stage), Next::Never, "idle");
    run(&mut stage, "far");
    assert_eq!(next(&stage), Next::Never, "a running node out of view");
    run(&mut stage, "b");
    assert_eq!(next(&stage), Next::Frame);
    stage.look([800.0, 500.0], 0.2);
    assert_eq!(next(&stage), Next::Never, "too far out to see sockets");
    stage.look([800.0, 500.0], 0.7);
    assert_eq!(next(&stage), Next::Frame);
    stage.cx.simulate_visibility_change(WindowVisibility::Hidden);
    stage.settle();
    assert_eq!(next(&stage), Next::Never, "a hidden window");
    stage.cx.simulate_visibility_change(WindowVisibility::Visible);
    stage.cx.run_until_parked();
    assert_eq!(next(&stage), Next::Frame, "it goes on by itself");
    stage.act(|v, _, _| v.covered = true);
    assert_eq!(next(&stage), Next::Never, "under the start screen");
    stage.act(|v, _, _| v.covered = false);
    stage.cx.update(|_, cx| cx.set_reduce_motion(true));
    stage.settle();
    assert_eq!(next(&stage), Next::Never, "reduced motion");
    assert_eq!(flowing(&stage), ["a>b"], "the wires still show where the data comes from");
}

#[gpui_kit::test]
fn the_switch_stills_the_wires_only(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    run(&mut stage, "b");
    stage.act(|v, _, cx| {
        let settings = super::settings::CanvasSettings { living_wires: false, ..v.canvas_settings() };
        v.set_canvas_settings(settings, cx).unwrap();
    });
    done(&mut stage, "a");
    assert!(flowing(&stage).is_empty() && pulses(&stage, SOON).is_empty());
    assert!(stage.view.read_with(stage.cx, |v, _| v.lifted.is_empty() && v.scene.lit.is_empty()));
    assert_eq!(next(&stage), Next::Frame, "the running node still glows");
}

/// A long run of a list reports thousands of times: what is remembered stays small.
#[test]
fn what_finished_unseen_does_not_pile_up() {
    let mut living = Living::default();
    for i in 0..10_000 {
        living.finish(&format!("n{i}"), Instant::now());
    }
    assert!(living.waiting() <= 256);
}

#[gpui_kit::test]
fn dashes_fade_in_and_out(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    run(&mut stage, "b");
    let wire = stage.row("b", Input, "parts.0");
    let strength = |stage: &Stage, after: Duration| {
        stage.view.read_with(stage.cx, |v, _| {
            let w = v.shared.graph.borrow().input_link(wire.node, wire.index).unwrap();
            v.living.strength(w, Instant::now() + after, false)
        })
    };
    assert!(strength(&stage, Duration::ZERO) < 0.9);
    assert_eq!(strength(&stage, act::FLOW_FADE), 1.0);
    std::thread::sleep(act::FLOW_FADE);
    done(&mut stage, "b");
    assert!(strength(&stage, Duration::ZERO) > 0.3);
    assert_eq!(strength(&stage, act::FLOW_FADE), 0.0);
}
