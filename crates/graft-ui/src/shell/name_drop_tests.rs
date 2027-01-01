//! Assets and results dropped on the inputs of a workflow, and the rows of the menu that do the same.

use gpui_kit::{Entity, Modifiers, MouseButton, TestAppContext, px};
use graft_graph::GraphDoc;
use serde_json::{Value, json};
use std::sync::Arc;

use super::asset_tests::Lib;
use super::layout_tests::Dir;
use super::name_tests::people;
use crate::canvas::CanvasView;

/// A workflow with something that takes each: a text, a picture's file, a picture, and an asset.
fn canvas(lib: &mut Lib) -> Entity<CanvasView> {
    let doc: GraphDoc = serde_json::from_value(json!({
        "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000001", "meta": {"title": "Drops"},
        "nodes": {
            "p": {"type": "graft.std@1.0/StringTemplate", "inputs": {"template": {"value": "a pier"}}},
            "l": {"type": "graft.core@1.0/LoadImage", "inputs": {}},
            "s": {"type": "graft.core@1.0/SaveImage", "inputs": {}}
        },
        "layout": {"root": {"nodes": {"p": {"pos": [0, 0]}, "l": {"pos": [0, 300]}, "s": {"pos": [500, 0]}}}}
    }))
    .expect("a workflow");
    lib.shell
        .update(lib.cx, |s, cx| s.open_graph(Arc::new(doc), None, cx));
    lib.cx.dispatch_action(crate::actions::ShowGraph);
    lib.cx.run_until_parked();
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    canvas.update_in(lib.cx, |c, _, cx| {
        c.show_text("s", "images", 1.0);
        cx.notify();
    });
    lib.cx.run_until_parked();
    canvas
}

fn doc(canvas: &Entity<CanvasView>, lib: &Lib) -> Value {
    serde_json::to_value(&*canvas.read_with(lib.cx, |c, _| c.shown_doc())).expect("JSON")
}

#[gpui_kit::test]
fn an_asset_does_what_the_input_under_it_needs(cx: &mut TestAppContext) {
    let dir = Dir::new("drop-asset");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    people(&mut lib);
    let canvas = canvas(&mut lib);
    let (mira, harbour) = (lib.named("mira").id, lib.named("harbour").id);
    let drop = |lib: &mut Lib, id: &graft_types::AssetId, node: &str, port: &str, socket: bool| {
        canvas.update_in(lib.cx, |c, window, cx| {
            c.show_text(node, port, 1.0);
            let at = c.point_of(node, port, socket);
            c.drop_for_test(id, at, window, cx)
        });
        lib.cx.run_until_parked();
    };
    // A prompt gets the name, in one step.
    drop(&mut lib, &mira, "p", "template", false);
    let now = doc(&canvas, &lib);
    assert_eq!(
        now["nodes"]["p"]["inputs"]["template"]["value"],
        "a pier @mira"
    );
    assert!(now["assets"]["mira"].is_object());
    lib.cx.dispatch_action(crate::actions::Undo);
    let now = doc(&canvas, &lib);
    assert_eq!(now["nodes"]["p"]["inputs"]["template"]["value"], "a pier");
    assert!(now["assets"].get("mira").is_none(), "nothing stays behind");

    // The field of a file gets the file.
    drop(&mut lib, &harbour, "l", "file", false);
    let file = doc(&canvas, &lib)["nodes"]["l"]["inputs"]["file"]["value"].clone();
    let path = file["path"].as_str().or(file.as_str()).expect("a path");
    assert!(std::path::Path::new(path).is_file(), "{path}");

    // A socket for a picture gets a node with a wire from its picture.
    drop(&mut lib, &mira, "s", "images", true);
    let now = doc(&canvas, &lib);
    let from = now["nodes"]["s"]["inputs"]["images"]["from"]
        .as_str()
        .expect("a wire");
    let (node, port) = from.split_once(':').expect("a port");
    assert_eq!(port, "picture");
    assert_eq!(now["nodes"][node]["inputs"]["asset"]["value"], "mira");

    // Another asset on that node takes its place.
    let node = node.to_owned();
    drop(&mut lib, &harbour, &node, "asset", false);
    let now = doc(&canvas, &lib);
    assert_eq!(now["nodes"][&node]["inputs"]["asset"]["value"], "harbour");
    assert_eq!(
        now["nodes"]["s"]["inputs"]["images"]["from"], from,
        "its wire stays"
    );

    // One without a picture changes nothing and says so.
    let count = now["nodes"].as_object().unwrap().len();
    let tom = lib.named("tom").id;
    drop(&mut lib, &tom, "s", "images", true);
    assert_eq!(
        doc(&canvas, &lib)["nodes"].as_object().unwrap().len(),
        count
    );
    lib.until_said("nothing that fits");
}

/// Each of them is in the menu of its row.
/// MiniMax H3 takes a list of references: an asset goes into it through a node in between, which comes by itself.
#[gpui_kit::test]
fn an_asset_goes_into_a_list_of_references(cx: &mut TestAppContext) {
    let dir = Dir::new("drop-list");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    people(&mut lib);
    let canvas = super::name_tests::template(&mut lib, "h3-reference-to-video.graft", "");
    let before = doc(&canvas, &lib);
    let was = before["nodes"]["n_pos"]["inputs"]["references"]["from"].clone();
    let count = |d: &Value| d["nodes"].as_object().unwrap().len();
    let rows = canvas.read_with(lib.cx, |c, _| c.menu_of_input("n_pos", "references"));
    assert!(
        rows.contains(&"From Assets…".to_owned()),
        "the menu does the same: {rows:?}"
    );

    let mira = lib.named("mira").id;
    canvas.update_in(lib.cx, |c, window, cx| {
        c.show_text("n_pos", "references", 1.0);
        let at = c.point_of("n_pos", "references", true);
        c.drop_for_test(&mira, at, window, cx)
    });
    lib.cx.run_until_parked();
    let now = doc(&canvas, &lib);
    assert_eq!(
        count(&now),
        count(&before) + 2,
        "an Asset node and one in between"
    );
    let from = |node: &str, port: &str| {
        now["nodes"][node]["inputs"][port]["from"]
            .as_str()
            .and_then(|f| f.split_once(':'))
            .map(|(n, p)| (n.to_owned(), p.to_owned()))
    };
    let (between, _) = from("n_pos", "references").expect("a wire");
    assert!(
        now["nodes"][&between]["type"]
            .as_str()
            .unwrap()
            .ends_with("/MiniMaxH3AssetReference")
    );
    let (asset, port) = from(&between, "asset").expect("the asset");
    assert_eq!(
        (
            now["nodes"][&asset]["inputs"]["asset"]["value"].as_str(),
            port.as_str()
        ),
        (Some("mira"), "asset")
    );
    assert_eq!(
        now["nodes"][&between]["inputs"]["references"]["from"], was,
        "what was there goes on through it"
    );
    lib.cx.dispatch_action(crate::actions::Undo);
    assert_eq!(
        doc(&canvas, &lib)["nodes"],
        before["nodes"],
        "one undo takes all of it back"
    );

    // A wire from an Asset node does the same.
    let tom = lib.named("tom");
    let id = canvas
        .update(lib.cx, |c, cx| c.use_asset(&tom, None, cx))
        .expect("a node");
    let wired = canvas.update(lib.cx, |c, cx| {
        c.wire_for_test((id.as_str(), "asset"), ("n_pos", "references"), cx)
    });
    assert!(wired);
    let now = doc(&canvas, &lib);
    assert_eq!(count(&now), count(&before) + 2);
    // The card in between lies on no other one.
    let between = now["nodes"]["n_pos"]["inputs"]["references"]["from"]
        .as_str()
        .and_then(|f| f.split_once(':'))
        .expect("a wire")
        .0
        .to_owned();
    canvas.read_with(lib.cx, |c, _| {
        let all = c.card_bounds();
        let (_, mine) = all.iter().find(|(id, _)| *id == between).expect("its card");
        let on: Vec<_> = all
            .iter()
            .filter(|(id, b)| *id != between && b.intersects(mine))
            .collect();
        assert!(on.is_empty(), "{on:?}");
    });
}

#[gpui_kit::test]
fn the_menu_does_what_a_drop_does(cx: &mut TestAppContext) {
    let dir = Dir::new("drop-menu");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let canvas = canvas(&mut lib);
    let rows = |lib: &Lib, node: &str, port: &str| {
        canvas.read_with(lib.cx, |c, _| c.menu_of_input(node, port))
    };
    assert_eq!(rows(&lib, "p", "template"), ["Insert Asset…"]);
    assert_eq!(rows(&lib, "s", "images"), ["From Assets…"]);
    // The file field's own row stands in the menu of the node.
    assert!(rows(&lib, "l", "file").is_empty());
}

/// Results: a picture on a socket is loaded and wired, on a prompt it becomes an asset first.
#[gpui_kit::test]
fn a_result_does_too(cx: &mut TestAppContext) {
    let dir = Dir::new("drop-result");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let canvas = canvas(&mut lib);
    let picture = lib.dir.join("render_0007.png");
    image::RgbImage::from_pixel(40, 30, image::Rgb([20, 90, 160]))
        .save(&picture)
        .expect("a picture");
    let drop = |lib: &mut Lib, node: &str, port: &str, socket: bool| {
        let files = [picture.clone()];
        let took = canvas.update_in(lib.cx, |c, window, cx| {
            c.show_text(node, port, 1.0);
            let at = c.point_of(node, port, socket);
            c.drop_on_input(&files, at, window, cx)
        });
        assert!(took);
        lib.cx.run_until_parked();
    };
    drop(&mut lib, "s", "images", true);
    lib.wait("the wire", |s| {
        canvas.read_with(s.cx, |c, _| {
            let doc = serde_json::to_value(&*c.shown_doc()).expect("JSON");
            doc["nodes"]["s"]["inputs"]["images"]["from"].is_string()
        })
    });
    drop(&mut lib, "p", "template", false);
    lib.save_dialog();
    lib.wait("the name", |s| {
        canvas.read_with(s.cx, |c, _| {
            let doc = serde_json::to_value(&*c.shown_doc()).expect("JSON");
            let text = doc["nodes"]["p"]["inputs"]["template"]["value"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            text.starts_with("a pier @") && doc["assets"].as_object().is_some_and(|a| a.len() == 1)
        })
    });
}

/// With the mouse from the tab: the prompt under the card says what will happen.
#[gpui_kit::test]
fn a_dragged_card_marks_the_prompt(cx: &mut TestAppContext) {
    let dir = Dir::new("drop-mark");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let canvas = canvas(&mut lib);
    let workspace = lib
        .shell
        .read_with(lib.cx, |s, _| s.panels.workspace().clone());
    let uid = canvas.read_with(lib.cx, |c, _| c.workflows().last().expect("one").uid);
    canvas.update_in(lib.cx, |c, _, _| c.show_text("p", "template", 1.0));
    let at = canvas.read_with(lib.cx, |c, _| c.point_of("p", "template", false));
    lib.cx.dispatch_action(crate::actions::ShowAssets);
    let id = &*format!("asset-{}", lib.named("tom").id.as_str()).leak();
    lib.wait("the card", |s| s.cx.debug_bounds(id).is_some());
    let card = lib.cx.debug_bounds(id).expect("the card").center();
    let tab = workspace
        .read_with(lib.cx, |w, _| w.tab_place(uid).expect("drawn"))
        .center();
    let (left, none) = (MouseButton::Left, Modifiers::none());
    lib.cx.simulate_mouse_down(card, left, none);
    for to in [card + gpui_kit::point(px(9.0), px(9.0)), tab] {
        lib.cx.simulate_mouse_move(to, left, none);
        lib.cx.run_until_parked();
    }
    lib.cx
        .executor()
        .advance_clock(std::time::Duration::from_millis(500));
    lib.cx.run_until_parked();
    lib.cx.simulate_mouse_move(at, left, none);
    lib.cx.run_until_parked();
    assert!(
        lib.cx.debug_bounds("drag-mark").is_some(),
        "the prompt is marked"
    );
    // A required socket under the drag does not open its own card over the mark.
    let socket = canvas.read_with(lib.cx, |c, _| c.point_of("s", "images", true));
    lib.cx.simulate_mouse_move(socket, left, none);
    lib.cx.run_until_parked();
    assert!(!canvas.read_with(lib.cx, |c, _| c.has_card()));
    lib.cx.simulate_mouse_move(at, left, none);
    lib.cx.run_until_parked();
    lib.cx.simulate_mouse_up(at, left, none);
    lib.cx.run_until_parked();
    assert_eq!(
        doc(&canvas, &lib)["nodes"]["p"]["inputs"]["template"]["value"],
        "a pier @tom"
    );
    assert!(lib.cx.debug_bounds("drag-mark").is_none());
}
