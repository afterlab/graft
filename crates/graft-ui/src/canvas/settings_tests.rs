//! Outputs that follow a setting: the card has the ones its choice gives, a link from one that is gone is named on the node
//! that reads it, and everything is back with the choice.

use gpui_kit::{Entity, TestAppContext, VisualTestContext};
use serde_json::json;

use super::controls::WidgetSet;
use super::untouched_tests::{Dir, agent_sets, frames, open};
use super::view::CanvasView;

/// The outputs on the card of a node, the wires on screen, and what is wrong with the last node (and whether its socket has the ring of an
/// input without a source).
fn shown(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> (String, usize, Vec<(String, Option<String>, bool)>) {
    frames(canvas, cx);
    canvas.read_with(cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let node = |id: &str| &graph.nodes[graph.find(id).expect("on screen") as usize];
        let outputs: Vec<_> = node("split").outputs.iter().map(|o| o.label.to_string()).collect();
        let ix = graph.find("show").expect("on screen");
        let ring = node("show").inputs[0].missing && graph.input_link(ix, 0).is_none();
        let issues = node("show").issues.iter().map(|i| (i.message.to_string(), i.fix.as_ref().map(|(label, _)| label.to_string()), ring)).collect();
        (outputs.join(", "), graph.wires.len(), issues)
    })
}

#[gpui_kit::test]
fn a_card_has_the_outputs_of_its_setting(cx: &mut TestAppContext) {
    let dir = Dir::new("settings");
    let when = |choices: [&str; 2]| json!({"keep": choices});
    let manifest = json!({
        "manifest_version": graft_types::MANIFEST_VERSION, "name": "test.tones", "version": "0.1.0", "title": "Tones", "license": "", "sdk": "*", "manifest_hash": "",
        "nodes": [
            {"id": "Split", "version": "1.0", "title": "Split tones", "category": "test", "implementations": [],
             "inputs": [{"name": "keep", "ty": "String", "default": "both", "constraints": {"choices": ["both", "shadows", "highlights"]}}],
             "outputs": [{"name": "shadows", "ty": "Image", "when": when(["both", "shadows"])}, {"name": "highlights", "ty": "Image", "when": when(["both", "highlights"])}]},
            {"id": "Show", "version": "1.0", "title": "Show", "category": "test", "implementations": [], "outputs": [],
             "inputs": [{"name": "image", "ty": "Image"}]},
        ],
    });
    let doc = json!({
        "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000002", "meta": {"title": "Tones"},
        "nodes": {
            "split": {"type": "test.tones@1.0/Split", "inputs": {}},
            "show": {"type": "test.tones@1.0/Show", "inputs": {"image": {"from": "split:highlights"}}},
        },
        "layout": {"root": {"nodes": {"split": {"pos": [0, 0]}, "show": {"pos": [420, 0]}}}},
    });
    let (graph, manifest) = (dir.write("tones.graft", &doc), dir.write("manifest.json", &manifest));
    let (canvas, cx) = open(graph, manifest, WidgetSet::Rem, cx);
    assert_eq!(shown(&canvas, cx), ("Shadows, Highlights".into(), 1, vec![]));

    agent_sets(&canvas, "split", "keep", json!("shadows"), cx);
    let (outputs, wires, issues) = shown(&canvas, cx);
    assert_eq!((outputs.as_str(), wires), ("Shadows", 0));
    let [(message, Some(fix), true)] = issues.as_slice() else { panic!("one problem with a fix, and the ring: {issues:?}") };
    assert_eq!(message, "Image is linked from Highlights of Split Tones, which is there only when Keep is both or Highlights");
    assert_eq!(fix, "Set Keep to both");

    agent_sets(&canvas, "split", "keep", json!("highlights"), cx);
    assert_eq!(shown(&canvas, cx), ("Highlights".into(), 1, vec![]));
}
