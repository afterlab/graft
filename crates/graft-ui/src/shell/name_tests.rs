//! "@names" in the prompts of a workflow, through the real window with an engine: the list, what a pick writes, and that
//! nothing else that is written gets in its way.

use gpui_kit::{Entity, TestAppContext};
use graft_core::AssetsExt as _;
use graft_graph::GraphDoc;
use serde_json::json;
use std::sync::Arc;

use super::asset_tests::Lib;
use super::layout_tests::Dir;
use crate::canvas::CanvasView;

/// A workflow with one prompt that has the cursor.
fn prompt(lib: &mut Lib, text: &str) -> Entity<CanvasView> {
    let doc: GraphDoc = serde_json::from_value(json!({
        "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000001", "meta": {"title": "Names"},
        "nodes": {"p": {"type": "graft.std@1.0/StringTemplate", "inputs": {"template": {"value": text}}}},
        "layout": {"root": {"nodes": {"p": {"pos": [0, 0]}}}}
    }))
    .expect("a workflow");
    lib.shell
        .update(lib.cx, |s, cx| s.open_graph(Arc::new(doc), None, cx));
    lib.cx.dispatch_action(crate::actions::ShowGraph);
    lib.cx.run_until_parked();
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    lib.wait("the field", |s| {
        canvas.update_in(s.cx, |c, window, cx| c.focus_a_field(window, cx))
    });
    canvas
}

fn text(canvas: &Entity<CanvasView>, lib: &mut Lib) -> String {
    let doc = canvas.read_with(lib.cx, |c, _| c.shown_doc());
    let value = serde_json::to_value(&*doc).expect("JSON");
    value["nodes"]["p"]["inputs"]["template"]["value"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

fn bound(canvas: &Entity<CanvasView>, lib: &mut Lib) -> Vec<String> {
    canvas.read_with(lib.cx, |c, _| {
        c.shown_doc().assets.keys().cloned().collect()
    })
}

fn open(lib: &mut Lib) -> bool {
    lib.cx.run_until_parked();
    lib.cx.debug_bounds("pick-list").is_some()
}

fn write(lib: &mut Lib, text: &str) {
    for c in text.chars() {
        lib.cx.simulate_input(&c.to_string());
        lib.cx.run_until_parked();
    }
}

#[gpui_kit::test]
fn a_name_is_written_with_the_list(cx: &mut TestAppContext) {
    let dir = Dir::new("name-list");
    let mut lib = Lib::start(&dir, &["tom", "mira", "red_kettle"], cx);
    let canvas = prompt(&mut lib, "");
    write(&mut lib, "a cat and @");
    assert!(open(&mut lib), "the list is there at once");
    write(&mut lib, "mi");
    assert!(open(&mut lib));
    lib.keys("enter");
    assert!(!open(&mut lib), "it closes after a pick");
    assert_eq!(text(&canvas, &mut lib), "a cat and @mira");
    assert_eq!(bound(&canvas, &mut lib), ["mira"]);
    // The next Enter is the text's again.
    lib.keys("enter");
    write(&mut lib, "@tom");
    assert!(!open(&mut lib), "a name written in full needs no list");
    write(&mut lib, " walks");
    assert_eq!(text(&canvas, &mut lib), "a cat and @mira\n@tom walks");
    assert_eq!(bound(&canvas, &mut lib), ["mira", "tom"]);
}

#[gpui_kit::test]
fn the_right_arrow_shows_the_files(cx: &mut TestAppContext) {
    let dir = Dir::new("name-files");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let files = ["face", "body"].map(|label| {
        let path = lib.dir.join(format!("{label}.txt"));
        std::fs::write(&path, label).expect("a file");
        graft_types::FileInput::path(path)
    });
    let new = graft_types::NewAsset {
        name: "mira".into(),
        files: files.to_vec(),
        ..Default::default()
    };
    let engine = lib.engine.clone();
    crate::rt::spawn(async move { engine.assets().add(new).await.expect("an asset") });
    let canvas = prompt(&mut lib, "");
    lib.wait("the new one", |s| {
        s.cx.update(|_, cx| crate::assets_tab::at_list::named("mira", cx).is_some())
    });
    write(&mut lib, "@m");
    lib.keys("right");
    assert!(open(&mut lib));
    lib.keys("down enter");
    let label = lib.named("mira").now().expect("a version").files[1]
        .label
        .clone();
    assert_eq!(text(&canvas, &mut lib), format!("@mira.{label}"));
    // By hand the dot may end a sentence: nothing is chosen, Enter is a new line.
    write(&mut lib, " @mira.");
    assert!(open(&mut lib));
    lib.keys("enter");
    assert_eq!(text(&canvas, &mut lib), format!("@mira.{label} @mira.\n"));
}

#[gpui_kit::test]
fn nothing_else_is_in_its_way(cx: &mut TestAppContext) {
    let dir = Dir::new("name-quiet");
    let mut lib = Lib::start(&dir, &["tom", "example"], cx);
    let canvas = prompt(&mut lib, "");
    // An address and a name written as plain text.
    write(&mut lib, "ann@");
    assert!(!open(&mut lib));
    write(&mut lib, "example.com ");
    write(&mut lib, "\\@");
    assert!(!open(&mut lib));
    write(&mut lib, "tom ");
    assert_eq!(text(&canvas, &mut lib), "ann@example.com \\@tom ");
    assert!(bound(&canvas, &mut lib).is_empty());
    // Escape closes the list for this word, and the field keeps the cursor; the next word has it again.
    write(&mut lib, "@t");
    assert!(open(&mut lib));
    lib.keys("escape");
    assert!(!open(&mut lib));
    write(&mut lib, "o");
    assert!(!open(&mut lib));
    lib.keys("enter");
    write(&mut lib, "@");
    assert!(open(&mut lib));
    lib.keys("escape");
    assert_eq!(text(&canvas, &mut lib), "ann@example.com \\@tom @to\n@");
    // A word nobody knows is only a word.
    write(&mut lib, "zzz");
    assert!(!open(&mut lib));
}
