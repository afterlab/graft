//! Finding a node: what is offered first, how matches are ordered, and telling two of a kind apart.

use std::path::Path;

use gpui_kit::{TestAppContext, VisualTestContext, Entity, px, size};
use serde_json::{Value as Json, json};

use super::controls::WidgetSet;
use super::suggest::Habits;
use super::untouched_tests::{Case, Dir, case, files, frames, look, open};
use super::view::CanvasView;
use crate::editor::{Catalog, Entry};

fn shipped() -> Catalog {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    let packs: Vec<_> = std::fs::read_dir(root).unwrap().flatten().map(|p| p.path()).collect();
    let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
    assert!(problem.is_none(), "{problem:?}");
    catalog
}

fn ids(of: &[usize], entries: &[Entry]) -> Vec<String> {
    of.iter().map(|&i| entries[i].spec.id.clone()).collect()
}

#[test]
fn a_picture_output_is_offered_what_templates_do_with_it() {
    let catalog = shipped();
    let entries = catalog.entries();
    let habits = Habits::of_templates();
    let all: Vec<usize> = (0..entries.len()).collect();
    let from = entries.iter().find(|e| e.spec.id == "VAEDecode").expect("installed").ty.to_string();
    let offered = ids(&habits.suggested(Some((&from, "image")), false, &all, entries, &[]), entries);
    assert!(offered.len() == 6, "{offered:?}");
    assert_eq!(offered[0], "SaveImage", "{offered:?}");
    let common = ids(&habits.common(entries), entries);
    assert_eq!(common.len(), 6, "{common:?}");
    assert_eq!((common[0].as_str(), common[2].as_str(), common[5].as_str()), ("LoadCheckpoint", "Sampler", "LoadImage"));
}

/// A word in a node's name outranks the same word among another's keywords.
#[test]
fn upscale_finds_the_upscalers_before_dype() {
    let catalog = shipped();
    let rank = |id: &str| {
        let e = catalog.entries().iter().find(|e| e.spec.id == id).unwrap_or_else(|| panic!("{id}"));
        graft_registry::nodes::search::rank(&e.spec, "upscale").unwrap_or_else(|| panic!("{id} matches"))
    };
    let named: Vec<_> = catalog.entries().iter().filter(|e| e.spec.title.to_lowercase().contains("upscale")).map(|e| e.spec.id.clone()).collect();
    assert!(named.len() > 1, "{named:?}");
    for id in &named {
        assert!(rank(id) > rank("DyPE"), "{id}");
    }
}

fn canvas<'a>(name: &str, cases: Vec<Case>, cx: &'a mut TestAppContext) -> (Entity<CanvasView>, &'a mut VisualTestContext) {
    let dir = Dir::new(name);
    let (manifest, graph) = files(&dir, &cases);
    let (canvas, cx) = open(graph, manifest, WidgetSet::Rem, cx);
    cx.simulate_resize(size(px(1000.0), px(700.0)));
    frames(&canvas, cx);
    look(&canvas, 1.0, cx);
    canvas.update_in(cx, |v, window, cx| window.focus(&v.focus, cx));
    (canvas, cx)
}

/// Find Node tells two nodes of a name apart by what is written in them, shows the lit one and, left alone, puts the
/// view back.
#[gpui_kit::test]
fn find_node_shows_what_sets_twins_apart_and_follows_the_lit_row(cx: &mut TestAppContext) {
    let prompt = |text: &str| case("say", "String", json!({"prompt": {}}), json!({}), json!(text));
    let filler = (0..20).map(|_| case("toggle", "Boolean", Json::Null, json!({}), json!(true)));
    let cases = [prompt("a red fox\nin snow"), prompt("blurry, low quality")].into_iter().chain(filler).collect();
    let (canvas, cx) = canvas("twins", cases, cx);
    let found = canvas.read_with(cx, |v, _| v.findable());
    assert_eq!((found[0].hint.as_str(), found[1].hint.as_str()), ("a red fox in snow", "blurry, low quality"));
    let before = canvas.read_with(cx, |v, _| v.viewport);
    canvas.update_in(cx, |v, window, cx| v.open_find(window, cx));
    frames(&canvas, cx);
    let names = canvas.read_with(cx, |v, _| (0..30).map(|row| v.row_name(row)).collect::<Vec<_>>());
    assert!(names.iter().any(|n| n.ends_with(", a red fox in snow")) && names.iter().any(|n| n.ends_with(", blurry, low quality")), "a screen reader hears what sets them apart: {names:?}");
    cx.simulate_keystrokes("down down down down down down down");
    frames(&canvas, cx);
    assert_ne!(canvas.read_with(cx, |v, _| v.viewport.center), before.center, "the view follows");
    cx.simulate_keystrokes("escape");
    frames(&canvas, cx);
    assert_eq!(canvas.read_with(cx, |v, _| v.viewport), before, "and goes back");
}
