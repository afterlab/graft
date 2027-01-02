//! Tidy Up, Align, naming what was just made and the larger prompt editor, on a shipped template.

use std::path::Path;
use std::sync::Arc;

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext, point, px, size};
use graft_core::{Config, EngineApi as _, LocalEngine};
use graft_graph::{Item, Scope, SelectOp};
use graft_types::{FrameId, NodeId};
use serde_json::json;

use super::controls::WidgetSet;
use super::geometry;
use super::untouched_tests::{Dir, constant, doc, frames, look};
use super::view::{CanvasOptions, CanvasView};
use crate::actions::AlignHow;

fn canvas(cx: &mut TestAppContext) -> (Entity<CanvasView>, &mut VisualTestContext) {
    with(None, cx)
}

fn with(engine: Option<Arc<LocalEngine>>, cx: &mut TestAppContext) -> (Entity<CanvasView>, &mut VisualTestContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
    });
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let plugins = std::fs::read_dir(root.join("python/plugins")).unwrap().flatten().map(|p| p.path()).collect();
    let graph = root.join("assets/templates/sdxl-text-to-image.graft");
    let mut canvas = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let options = CanvasOptions { graph: Some(graph), plugins, zoom: Some(1.0), widgets: WidgetSet::Rem, ..CanvasOptions::default() };
        let view = cx.new(|cx| CanvasView::with_engine(options, engine, cx));
        canvas = Some(view.clone());
        Root::new(view, window, cx)
    });
    cx.simulate_resize(size(px(1400.0), px(900.0)));
    let canvas = canvas.expect("the window made its canvas");
    frames(&canvas, cx);
    look(&canvas, 1.0, cx);
    canvas.update_in(cx, |v, window, cx| window.focus(&v.focus, cx));
    (canvas, cx)
}

fn select(canvas: &Entity<CanvasView>, ids: &[&str], cx: &mut VisualTestContext) {
    canvas.update(cx, |v, cx| {
        let items = ids.iter().map(|id| Item::Node(Scope::Root, NodeId::new(*id))).collect();
        v.select(SelectOp::Set(items), cx);
    });
    frames(canvas, cx);
}

/// Where the nodes are saved.
fn places(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> Vec<(String, [f32; 2])> {
    let doc = doc(canvas, cx);
    doc.scope_layout(&Scope::Root).map(|l| l.nodes.iter().map(|(id, n)| (id.to_string(), n.pos)).collect()).unwrap_or_default()
}

fn overlaps(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> bool {
    canvas.read_with(cx, |v, _| {
        let graph = v.shared.graph.borrow();
        let all: Vec<_> = graph.nodes.iter().map(geometry::node_bounds).collect();
        all.iter().enumerate().any(|(i, a)| all[i + 1..].iter().any(|b| a.intersects(b)))
    })
}

#[gpui_kit::test]
fn tidy_up_lays_the_graph_out_in_one_step(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas(cx);
    canvas.update(cx, |v, cx| {
        let ids = ["n_save", "n_base"].map(NodeId::new).to_vec();
        let op = graft_graph::EditOp::MoveNodes { scope: Scope::Root, ids, delta: [-900.0, 700.0] };
        v.transact(graft_graph::Transaction { ops: vec![op], label: None, coalesce: None }, cx);
    });
    let messy = places(&canvas, cx);
    cx.dispatch_action(crate::actions::TidyUp);
    frames(&canvas, cx);
    assert_ne!(places(&canvas, cx), messy);
    assert!(!overlaps(&canvas, cx));
    let tidy = places(&canvas, cx);
    let x = |id: &str| tidy.iter().find(|p| p.0 == id).unwrap().1[0];
    assert!(x("n_ckpt") < x("n_base") && x("n_base") < x("n_save"), "{tidy:?}");
    cx.simulate_keystrokes("ctrl-z");
    frames(&canvas, cx);
    assert_eq!(places(&canvas, cx), messy, "one step");
}

#[gpui_kit::test]
fn selected_nodes_line_up(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas(cx);
    select(&canvas, &["n_ckpt", "n_base", "n_save"], cx);
    let before = places(&canvas, cx);
    cx.dispatch_action(crate::actions::AlignNodes { how: AlignHow::Top });
    frames(&canvas, cx);
    let tops = canvas.read_with(cx, |v, _| {
        let graph = v.shared.graph.borrow();
        ["n_ckpt", "n_base", "n_save"].map(|id| graph.nodes[graph.find(id).unwrap() as usize].pos.y)
    });
    assert!(tops.iter().all(|y| (y - tops[0]).abs() < 1.0), "{tops:?}");
    cx.simulate_keystrokes("ctrl-z");
    frames(&canvas, cx);
    assert_eq!(places(&canvas, cx), before);
    let enabled = |how, cx: &mut VisualTestContext| canvas.update(cx, |v, cx| v.menu_enabled(&crate::actions::AlignNodes { how }, cx));
    select(&canvas, &["n_ckpt", "n_base"], cx);
    assert!(enabled(AlignHow::Left, cx) && !enabled(AlignHow::SpaceAcross, cx));
    select(&canvas, &[], cx);
    for action in [&crate::actions::AddPart as &dyn gpui_kit::Action, &crate::actions::RemovePart, &crate::help::PublishSubgraph, &crate::actions::LargePrompt] {
        assert!(!canvas.update(cx, |v, cx| v.menu_enabled(action, cx)), "{}", action.name());
    }
}

/// A frame and a subgraph are named as soon as they are made; Escape keeps the name they came with.
#[gpui_kit::test]
fn a_new_frame_and_subgraph_ask_for_their_name(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas(cx);
    let naming = |cx: &mut VisualTestContext| canvas.read_with(cx, |v, _| v.rename.is_some());
    for (command, name) in [(true, "Frame"), (false, "Subgraph")] {
        select(&canvas, &["n_save"], cx);
        canvas.update(cx, |v, cx| if command { v.frame_selection(cx) } else { v.group(cx) });
        frames(&canvas, cx);
        assert!(naming(cx), "{name}");
        cx.simulate_keystrokes("escape");
        frames(&canvas, cx);
        assert!(!naming(cx));
        let title = match command {
            true => doc(&canvas, cx).scope_layout(&Scope::Root).unwrap().frames.values().last().unwrap().title.clone(),
            false => doc(&canvas, cx).subgraphs.values().next().unwrap().title.clone(),
        };
        assert_eq!(title, name);
    }
}

/// The larger editor shows the positive and the negative prompt side by side; what is typed is in the workflow at
/// once, Tab goes to the other, Undo works and Escape closes.
#[gpui_kit::test]
fn the_larger_editor_edits_both_prompts(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas(cx);
    let text = |id: &str, cx: &mut VisualTestContext| constant(&doc(&canvas, cx), &Scope::Root, id, "text");
    let before = (text("n_pos", cx), text("n_neg", cx));
    // Asked for from the negative one: both show, the positive first, and the cursor is in the negative.
    select(&canvas, &["n_neg"], cx);
    cx.simulate_keystrokes("ctrl-e");
    frames(&canvas, cx);
    let panel = cx.debug_bounds("large-prompt").expect("the editor is open");
    assert!(panel.size.width > px(600.0), "{panel:?}");
    cx.simulate_input(" grain");
    frames(&canvas, cx);
    assert_eq!(text("n_neg", cx), json!(format!("{} grain", before.1.as_str().unwrap())));
    cx.simulate_keystrokes("tab");
    cx.simulate_input(" at dusk");
    frames(&canvas, cx);
    assert_eq!(text("n_pos", cx), json!(format!("{} at dusk", before.0.as_str().unwrap())));
    cx.simulate_keystrokes("ctrl-z");
    frames(&canvas, cx);
    assert_eq!(text("n_pos", cx), before.0, "Undo takes the typing back, in the editor too");
    cx.simulate_keystrokes("escape");
    frames(&canvas, cx);
    assert!(cx.debug_bounds("large-prompt").is_none());
    assert!(canvas.read_with(cx, |v, _| v.large_prompt.is_none()));
    // A click beside it closes it too.
    cx.simulate_keystrokes("ctrl-e");
    frames(&canvas, cx);
    cx.simulate_click(point(px(20.0), px(20.0)), Default::default());
    frames(&canvas, cx);
    assert!(canvas.read_with(cx, |v, _| v.large_prompt.is_none()));
}

/// The card beside the LoRAs a prompt completes says what stands beside the file. That is read once, off the window's
/// thread, when the list opens; a drawing asks the disk nothing.
#[gpui_kit::test]
fn the_card_of_a_completed_lora_asks_no_disk(cx: &mut TestAppContext) {
    use graft_registry::sidecar::disk_questions;
    let dir = Dir::new("lora-card");
    let loras = dir.0.join("loras");
    std::fs::create_dir_all(&loras).unwrap();
    let header = br#"{"lora_unet_a.lora_down.weight":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
    let file = [&(header.len() as u64).to_le_bytes()[..], header, &[0; 8]].concat();
    std::fs::write(loras.join("sunlit.safetensors"), file).unwrap();
    std::fs::write(loras.join("sunlit.json"), r#"{"activation text": "golden hour"}"#).unwrap();
    let mut config = Config { data_dir: dir.0.clone(), outputs_dir: dir.0.join("out"), ..Config::defaults() };
    config.models.roots = vec![serde_json::from_value(json!({"path": loras, "kind": "lora"})).unwrap()];
    let engine = LocalEngine::start(config, true).expect("an engine");
    engine.models().scan().expect("scan");
    cx.executor().allow_parking();
    let (canvas, cx) = with(Some(engine), cx);
    select(&canvas, &["n_pos"], cx);
    cx.simulate_keystrokes("ctrl-e");
    frames(&canvas, cx);
    // The list opens and its notes are read; a test does that on the same thread, so it is counted from here.
    cx.simulate_input(" <lora:s");
    frames(&canvas, cx);
    let before = disk_questions();
    cx.simulate_input("un");
    for _ in 0..3 {
        frames(&canvas, cx);
    }
    assert!(cx.update(|_, cx| super::controls::rich::completing(cx)), "the list is open");
    assert_eq!(disk_questions(), before, "a drawing asked the disk");
    assert!(cx.debug_bounds("completion-card").is_some(), "the card shows");
    cx.simulate_keystrokes("tab");
    frames(&canvas, cx);
    let text = constant(&doc(&canvas, cx), &Scope::Root, "n_pos", "text");
    assert!(text.as_str().unwrap().contains("golden hour"), "{text}");
}

/// Once a node has the words, nodes that only have the letters here and there are left out.
#[gpui_kit::test]
fn a_search_with_a_match_lists_no_scattered_letters(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas(cx);
    cx.simulate_keystrokes("shift-a");
    cx.simulate_input("sampler");
    frames(&canvas, cx);
    let titles = canvas.read_with(cx, |v, _| v.palette.as_ref().map(|p| p.matches.iter().map(|&i| v.editor.catalog().entries()[i].spec.title.clone()).collect::<Vec<_>>())).expect("open");
    assert!(titles.iter().any(|t| t == "Sampler"), "{titles:?}");
    assert!(!titles.iter().any(|t| t == "Audio Info" || t == "Resample Audio"), "{titles:?}");
}

/// The canvas menus show the keys a command has now.
#[test]
fn a_menu_shows_the_shortcut_the_user_chose() {
    use super::context::Command;
    let help = crate::actions::SHORTCUTS.iter().find(|s| s.label == "Node help").unwrap();
    let was = Command::NodeHelp.shortcut();
    crate::prefs::keymap::set_in_memory(help, "f9");
    let now = Command::NodeHelp.shortcut();
    crate::prefs::keymap::set_in_memory(help, help.keys);
    assert_eq!((was.as_deref(), now.as_deref()), (Some("F1"), Some("F9")));
}

/// Tidy Up takes frames along: one without nodes goes, in the same step, and the status names it.
#[gpui_kit::test]
fn tidy_up_leaves_no_empty_frame_behind(cx: &mut TestAppContext) {
    let (canvas, cx) = canvas(cx);
    canvas.update(cx, |v, cx| {
        let frame = serde_json::from_value(json!({"rect": [4000, 4000, 300, 300], "title": "Old", "color": "label1"})).unwrap();
        let op = graft_graph::EditOp::AddFrame { scope: Scope::Root, id: Some(FrameId::new("f_old")), frame };
        v.transact(graft_graph::Transaction { ops: vec![op], label: None, coalesce: None }, cx);
    });
    let before = doc(&canvas, cx);
    cx.dispatch_action(crate::actions::TidyUp);
    frames(&canvas, cx);
    let has = |d: &graft_graph::GraphDoc| d.scope_layout(&Scope::Root).unwrap().frames.contains_key(&FrameId::new("f_old"));
    assert!(has(&before) && !has(&doc(&canvas, cx)));
    let said = canvas.read_with(cx, |v, _| v.notice.as_ref().map(|n| n.to_string())).unwrap_or_default();
    assert!(said.contains("“Old”"), "{said}");
    cx.simulate_keystrokes("ctrl-z");
    frames(&canvas, cx);
    assert!(has(&doc(&canvas, cx)), "one step");
}

/// The engine, and with it the Assistant, knows the cards at the sizes they are drawn at, also after an edit.
#[gpui_kit::test]
fn the_engine_knows_the_cards_as_drawn(cx: &mut TestAppContext) {
    let dir = Dir::new("card-views");
    let config = Config { data_dir: dir.0.clone(), outputs_dir: dir.0.join("out"), ..Config::defaults() };
    let engine = LocalEngine::start(config, true).expect("an engine");
    cx.executor().allow_parking();
    let (canvas, cx) = with(Some(engine.clone()), cx);
    let check = |cx: &mut VisualTestContext| {
        let (id, drawn) = canvas.read_with(cx, |v, _| {
            let graph = v.shared.graph.borrow();
            let size = |n: &super::model::CanvasNode| {
                let s = geometry::node_bounds(n).size;
                (n.id.to_string(), [s.width, s.height])
            };
            (v.editor.doc_id().expect("a document").clone(), graph.nodes.iter().map(size).collect::<Vec<_>>())
        });
        let engine = engine.clone();
        let views = crate::rt::spawn(async move { engine.card_views(id).await }).recv_blocking().expect("an answer").expect("views");
        let root = &views.0["root"];
        assert!(!drawn.is_empty());
        for (id, size) in drawn {
            assert_eq!(root.nodes[&NodeId::new(id.as_str())].size, Some(size), "{id}");
        }
    };
    check(cx);
    let tall = |v: &CanvasView| geometry::node_bounds(&v.shared.graph.borrow().nodes[v.shared.graph.borrow().find("n_pos").unwrap() as usize]).size.height;
    let was = canvas.read_with(cx, |v, _| tall(v));
    canvas.update(cx, |v, cx| {
        let long = "a wooden ferry in the morning fog ".repeat(30);
        let op = serde_json::from_value(json!({"op": "set_input", "scope": "root", "to": "n_pos:text", "value": long})).unwrap();
        v.transact(graft_graph::Transaction { ops: vec![op], label: None, coalesce: None }, cx);
    });
    frames(&canvas, cx);
    assert_ne!(canvas.read_with(cx, |v, _| tall(v)), was);
    check(cx);
}
