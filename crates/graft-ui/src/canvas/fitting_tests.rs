//! A model wired into a Sampler on the canvas gives it the settings that fit (#171): in the same undo step as the link, never
//! over a value typed by hand; the node menu's "Use the Model's Settings" gives them over typed values too.

use gpui_kit::{Entity, TestAppContext, VisualTestContext};
use graft_graph::{EditOp, Input, Scope, Transaction};
use graft_types::{InPortRef, NodeId, OutPortRef, PortName};
use serde_json::{Value as Json, json};

use super::context::Command;
use super::controls::WidgetSet;
use super::untouched_tests::{Dir, frames, open};
use super::view::CanvasView;

const SAMPLER: &str = "sampler";

fn manifest() -> Json {
    let values = |steps: u32, cfg: f64, scheduler: &str| json!({"steps": steps, "cfg": cfg, "sampler": "euler", "scheduler": scheduler});
    let mut zimage = values(9, 1.0, "simple");
    zimage["variants"] = json!([{"name": "base", "words": ["base"], "steps": 30, "cfg": 5.0, "sampler": "euler", "scheduler": "simple"}]);
    let loader = |id: &str, bound: Json| json!({"id": id, "version": "1.0", "title": id, "category": "loaders", "implementations": [],
        "type_params": [{"name": "A", "kind": {"arch": {"bound": bound}}, "bind": {"from_model_file": "file"}}],
        "inputs": [{"name": "file", "ty": "ModelFile<diffusion_model>"}], "outputs": [{"name": "model", "ty": "Model<A>"}]});
    json!({
        "manifest_version": graft_types::MANIFEST_VERSION, "name": "graft.core", "version": "0.1.0", "title": "Core", "license": "", "sdk": "*",
        "manifest_hash": "",
        "archs": [{"id": "zimage", "title": "Z-Image", "sampling": zimage}, {"id": "sdxl", "title": "SDXL", "sampling": values(28, 6.0, "normal")}],
        "nodes": [
            loader("LoadZImageModel", json!("zimage")),
            loader("LoadCheckpoint", Json::Null),
            {"id": "Sampler", "version": "1.3", "title": "Sampler", "category": "sampling", "implementations": [],
             "type_params": [{"name": "A", "kind": {"arch": {"bound": null}}, "bind": null}],
             "inputs": [{"name": "model", "ty": "Model<A>"},
                        {"name": "steps", "ty": "Int", "default": 28, "constraints": {"min": 1, "max": 200}},
                        {"name": "cfg", "ty": "Float", "default": 6.0, "constraints": {"min": 0.0, "max": 30.0}},
                        {"name": "sampler", "ty": "String", "default": "euler", "constraints": {"choices": ["euler", "dpmpp_2m"], "plugin_choices": "samplers"}},
                        {"name": "scheduler", "ty": "String", "default": "normal", "constraints": {"choices": ["normal", "simple", "karras"]}}],
             "outputs": [{"name": "latent", "ty": "Latent<A>"}]},
        ],
    })
}

fn opened<'a>(name: &str, sampler: Json, cx: &'a mut TestAppContext) -> (Dir, Entity<CanvasView>, &'a mut VisualTestContext) {
    let dir = Dir::new(name);
    let file = |name: &str, arch: &str| json!({"value": {"name": name, "kind": "diffusion_model", "arch": arch}});
    let doc = json!({
        "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000171", "meta": {"title": "Fit"},
        "nodes": {
            "zimage": {"type": "graft.core@1.0/LoadZImageModel", "inputs": {"file": file("z_image_turbo_bf16.safetensors", "zimage")}},
            "base": {"type": "graft.core@1.0/LoadZImageModel", "inputs": {"file": file("z_image_base_bf16.safetensors", "zimage")}},
            "sdxl": {"type": "graft.core@1.0/LoadCheckpoint", "inputs": {"file": file("sd_xl_base_1.0.safetensors", "sdxl")}},
            SAMPLER: {"type": "graft.core@1.3/Sampler", "inputs": sampler},
        },
        "layout": {"root": {"nodes": {"zimage": {"pos": [0, 0]}, "base": {"pos": [0, 300]}, "sdxl": {"pos": [0, 600]}, SAMPLER: {"pos": [480, 0]}}}},
    });
    let (graph, manifest) = (dir.write("fit.graft", &doc), dir.write("manifest.json", &manifest()));
    let (canvas, cx) = open(graph, manifest, WidgetSet::Rem, cx);
    (dir, canvas, cx)
}

/// What a gesture that makes this link sends (every one of them goes through `transact`).
fn wire(canvas: &Entity<CanvasView>, from: &str, cx: &mut VisualTestContext) {
    canvas.update(cx, |v, cx| {
        let op = EditOp::Connect {
            scope: Scope::Root,
            from: OutPortRef { node: NodeId::new(from), port: PortName::new("model") },
            to: InPortRef { node: NodeId::new(SAMPLER), port: PortName::new("model") },
        };
        v.transact(Transaction { ops: vec![op], label: Some(format!("Connect {from}")), coalesce: None }, cx).expect("connected");
    });
    frames(canvas, cx);
}

/// The Sampler's steps, cfg, sampler and scheduler as the document holds them (null: unset), and the undo steps.
fn held(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> (Vec<Json>, usize) {
    canvas.read_with(cx, |v, _| {
        let doc = v.editor.doc();
        let node = doc.node(&Scope::Root, &NodeId::new(SAMPLER)).expect("the Sampler");
        let values = ["steps", "cfg", "sampler", "scheduler"]
            .iter()
            .map(|p| match node.inputs.get(&PortName::new(*p)) {
                Some(Input::Const { value }) => value.clone(),
                _ => Json::Null,
            })
            .collect();
        (values, v.editor.history().undo.len())
    })
}

fn sampler_ix(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> u32 {
    canvas.read_with(cx, |v, _| v.shared.graph.borrow().find(SAMPLER).expect("on screen"))
}

#[gpui_kit::test]
fn wiring_a_model_gives_the_sampler_its_settings_in_the_same_undo_step(cx: &mut TestAppContext) {
    let (_dir, canvas, cx) = opened("fitting-wire", json!({}), cx);
    wire(&canvas, "zimage", cx);
    assert_eq!(held(&canvas, cx), (vec![json!(9), json!(1.0), Json::Null, json!("simple")], 1));
    // The file name says Base: its own values.
    wire(&canvas, "base", cx);
    assert_eq!(held(&canvas, cx), (vec![json!(30), json!(5.0), Json::Null, json!("simple")], 2));
    // Rewired to SDXL, the values the app wrote become SDXL's.
    wire(&canvas, "sdxl", cx);
    assert_eq!(held(&canvas, cx), (vec![json!(28), json!(6.0), Json::Null, json!("normal")], 3));
    canvas.update(cx, |v, cx| v.undo(cx));
    frames(&canvas, cx);
    assert_eq!(held(&canvas, cx), (vec![json!(30), json!(5.0), Json::Null, json!("simple")], 2), "one undo takes back the link and the values");
}

#[gpui_kit::test]
fn a_typed_value_stays_and_the_menu_gives_the_models_settings(cx: &mut TestAppContext) {
    let (_dir, canvas, cx) = opened("fitting-menu", json!({"steps": {"value": 40}, "sampler": {"value": "dpmpp_2m"}}), cx);
    let ix = sampler_ix(&canvas, cx);
    let offered = canvas.read_with(cx, |v, _| v.node_menu_for_test(ix).contains(&Command::ModelSettings(ix)));
    assert!(!offered, "no model wired: no menu entry");
    wire(&canvas, "zimage", cx);
    assert_eq!(held(&canvas, cx).0, vec![json!(40), json!(1.0), json!("dpmpp_2m"), json!("simple")]);
    let (offered, enabled) = canvas.read_with(cx, |v, _| (v.node_menu_for_test(ix).contains(&Command::ModelSettings(ix)), v.command_enabled(Command::ModelSettings(ix))));
    assert!(offered && enabled, "the Sampler's menu offers the model's settings");
    canvas.update(cx, |v, cx| v.use_model_settings(ix, cx));
    frames(&canvas, cx);
    assert_eq!(held(&canvas, cx), (vec![json!(9), json!(1.0), json!("euler"), json!("simple")], 2));
    let enabled = canvas.read_with(cx, |v, _| v.command_enabled(Command::ModelSettings(ix)));
    assert!(!enabled, "nothing left to set");
}

/// A workflow that opens with a note above its nodes shows the note too: an import lists there what it left out.
#[gpui_kit::test]
fn a_fitted_view_shows_the_notes(cx: &mut TestAppContext) {
    let dir = Dir::new("fit-note");
    let doc = json!({
        "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000172", "meta": {"title": "Note"},
        "nodes": {SAMPLER: {"type": "graft.core@1.3/Sampler", "inputs": {}}},
        "layout": {"root": {"nodes": {SAMPLER: {"pos": [0, 0]}}, "notes": {"n": {"rect": [0, -4000, 520, 300], "text": "left out", "color": "label1"}}}},
    });
    let (graph, manifest) = (dir.write("note.graft", &doc), dir.write("manifest.json", &manifest()));
    let (canvas, cx) = open(graph, manifest, WidgetSet::Rem, cx);
    canvas.update(cx, |v, cx| v.fit(cx));
    frames(&canvas, cx);
    canvas.read_with(cx, |v, _| {
        let canvas = v.shared.bounds.get().expect("drawn");
        let note = v.viewport.rect_to_screen(gpui_kit::Bounds { origin: gpui_kit::point(0.0, -4000.0), size: gpui_kit::size(520.0, 300.0) }, canvas);
        assert!(note.top() >= canvas.top() && note.left() >= canvas.left() && note.bottom() < canvas.bottom(), "{note:?} is in {canvas:?}");
    });
}
