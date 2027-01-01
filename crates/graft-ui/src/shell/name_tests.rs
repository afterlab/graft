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
use crate::canvas::names::{Names, Sign, Way};
use graft_types::{AssetKind, FileInput, NewAsset};
use std::rc::Rc;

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

pub(super) fn write(lib: &mut Lib, text: &str) {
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

pub(super) fn repo(path: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).join(path)
}

/// A template with `text` as its prompt, and the cursor in it.
pub(super) fn template(lib: &mut Lib, name: &str, text: &str) -> Entity<CanvasView> {
    let path = repo("assets/templates").join(name);
    let doc = std::fs::read_to_string(path).expect("a template");
    let mut doc: serde_json::Value = serde_json::from_str(&doc).expect("JSON");
    doc["nodes"]["n_pos"]["inputs"]["text"] = json!({"value": text});
    let doc: GraphDoc = serde_json::from_value(doc).expect("a workflow");
    lib.shell
        .update(lib.cx, |s, cx| s.open_graph(Arc::new(doc), None, cx));
    lib.cx.dispatch_action(crate::actions::ShowGraph);
    lib.cx.run_until_parked();
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    lib.wait("the prompt", |s| {
        canvas.update_in(s.cx, |c, window, cx| {
            c.write_in("n_pos", "text", window, cx)
        })
    });
    canvas
}

/// Mira: three pictures, a voice and a description. The harbour: a picture and no word about it.
pub(super) fn people(lib: &mut Lib) {
    let file = |path: &str, label: &str| FileInput {
        label: Some(label.into()),
        ..FileInput::path(repo("examples/input").join(path))
    };
    let mira = NewAsset {
        name: "mira".into(),
        kind: Some(AssetKind::Character),
        description: "a woman with short grey hair".into(),
        files: vec![
            file("character-close.jpg", "face"),
            file("character.jpg", "full"),
            file("fox.jpg", "pet"),
            file("drums.flac", "voice"),
        ],
        ..NewAsset::default()
    };
    let harbour = NewAsset {
        name: "harbour".into(),
        kind: Some(AssetKind::Place),
        files: vec![file("boot.jpg", "day")],
        ..NewAsset::default()
    };
    let engine = lib.engine.clone();
    crate::rt::spawn(async move {
        for asset in [mira, harbour] {
            engine.assets().add(asset).await.expect("an asset");
        }
    });
    lib.wait("the assets", |s| {
        s.cx.update(|_, cx| crate::assets_tab::at_list::named("harbour", cx).is_some())
    });
}

/// The chips once the engine has said what a run sends.
#[track_caller]
pub(super) fn chips(
    canvas: &Entity<CanvasView>,
    lib: &mut Lib,
    is: impl Fn(&Names) -> bool,
) -> Rc<Names> {
    let began = std::time::Instant::now();
    lib.wait("the chips", |s| {
        let named = canvas.read_with(s.cx, |c, _| c.chips_of("n_pos", "text"));
        if began.elapsed().as_secs() > 28 {
            panic!("other chips: {:?}: {named:?}", prompt_of(canvas, s));
        }
        named.is_some_and(|n| is(&n))
    });
    canvas
        .read_with(lib.cx, |c, _| c.chips_of("n_pos", "text"))
        .expect("chips")
}

/// The cursor back in the prompt after a press on a button.
fn back(canvas: &Entity<CanvasView>, lib: &mut Lib) {
    lib.wait("the prompt", |s| {
        canvas.update_in(s.cx, |c, window, cx| {
            c.write_in("n_pos", "text", window, cx)
        })
    });
}

fn prompt_of(canvas: &Entity<CanvasView>, lib: &mut Lib) -> String {
    let doc = canvas.read_with(lib.cx, |c, _| c.shown_doc());
    let value = serde_json::to_value(&*doc).expect("JSON");
    value["nodes"]["n_pos"]["inputs"]["text"]["value"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

#[gpui_kit::test]
fn a_chip_says_what_is_sent(cx: &mut TestAppContext) {
    let dir = Dir::new("name-chips");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    lib.cx.simulate_accessibility_activation();
    people(&mut lib);
    let canvas = template(&mut lib, "h3-reference-to-video.graft", "");
    write(&mut lib, "@mira at the @harbour");
    let names = chips(&canvas, &mut lib, |n| n.gets.is_some());
    let lines: Vec<&str> = names.chips.iter().map(|c| c.line.as_ref()).collect();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0].starts_with("3 pictures, voice · Picture "),
        "{lines:?}"
    );
    assert!(lines[1].starts_with("1 picture · Picture "), "{lines:?}");
    assert!(
        names
            .count
            .as_ref()
            .is_some_and(|c| c.ends_with(" of 12 references")),
        "{:?}",
        names.count
    );
    let told = super::asset_tests::spoken(lib.cx);
    assert!(
        told.iter()
            .any(|t| t.starts_with("Button mira, 3 pictures, voice, Picture ")),
        "{told:?}"
    );

    // Tab goes from the text to its chips; Enter opens the details, Escape closes them.
    lib.keys("tab enter");
    assert!(lib.cx.debug_bounds("name-gets").is_some(), "the details");
    let told = super::asset_tests::spoken(lib.cx);
    assert!(
        told.iter().any(|t| t.contains("face: Picture ")),
        "{told:?}"
    );
    lib.keys("escape");
    assert!(lib.cx.debug_bounds("name-gets").is_none());

    // What the model gets, and its text on the clipboard.
    let at = lib
        .cx
        .debug_bounds("name-Gets")
        .expect("the button")
        .center();
    lib.cx.simulate_click(at, Default::default());
    lib.cx.run_until_parked();
    let main = lib
        .cx
        .debug_bounds("model-gets-main")
        .expect("Copy text")
        .center();
    lib.cx.simulate_click(main, Default::default());
    lib.cx.run_until_parked();
    let copied = lib
        .cx
        .update(|_, cx| cx.read_from_clipboard())
        .and_then(|c| c.text());
    let copied = copied.expect("a text");
    assert!(
        copied.contains("<Picture ") && !copied.contains("@mira"),
        "{copied}"
    );
}

#[gpui_kit::test]
fn a_chip_helps_where_something_is_wrong(cx: &mut TestAppContext) {
    let dir = Dir::new("name-ways");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    people(&mut lib);
    let canvas = template(&mut lib, "zimage-turbo.graft", "");
    write(&mut lib, "@mira at the @harbour ");
    let names = chips(&canvas, &mut lib, |n| {
        n.chips.iter().all(|c| c.said.is_some())
    });
    let signs: Vec<Sign> = names.chips.iter().map(|c| c.sign).collect();
    assert_eq!(signs, [Sign::Words, Sign::Cannot], "{names:?}");
    assert_eq!(names.chips[1].ways, [Way::Describe, Way::Plain]);
    // As plain words it is no name any more, in one undo step.
    let plain = lib
        .cx
        .debug_bounds("name-Way(1, 1)")
        .expect("the button")
        .center();
    lib.cx.simulate_click(plain, Default::default());
    chips(&canvas, &mut lib, |n| n.chips.len() == 1);
    assert_eq!(bound(&canvas, &mut lib), ["mira"]);
    lib.keys("ctrl-z");
    assert_eq!(bound(&canvas, &mut lib), ["harbour", "mira"]);

    // Nearly a name.
    back(&canvas, &mut lib);
    write(&mut lib, "and @harbur ");
    let names = chips(&canvas, &mut lib, |n| n.meant.is_some());
    assert_eq!(
        names.meant.as_ref().unwrap().label(),
        "Did you mean @harbour?"
    );
    let yes = lib
        .cx
        .debug_bounds("name-Meant")
        .expect("the button")
        .center();
    lib.cx.simulate_click(yes, Default::default());
    lib.cx.run_until_parked();
    assert!(!prompt_of(&canvas, &mut lib).contains("harbur"));
}

/// Another picture of Mira is a new version: the workflow keeps the one it has until it is told.
#[gpui_kit::test]
fn a_chip_follows_the_library(cx: &mut TestAppContext) {
    let dir = Dir::new("name-library");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    people(&mut lib);
    let canvas = template(&mut lib, "h3-reference-to-video.graft", "");
    write(&mut lib, "@mira ");
    chips(&canvas, &mut lib, |n| n.gets.is_some());
    let mira = lib.named("mira");
    let engine = lib.engine.clone();
    let (id, rev) = (mira.id.clone(), mira.rev);
    let keep = mira.now().expect("a version").files[0].sha256.clone();
    let edit = graft_types::AssetEdit {
        name: Some("mira_old".into()),
        files: Some(vec![FileInput::keep(keep)]),
        ..Default::default()
    };
    crate::rt::spawn(async move { engine.assets().edit(id, rev, edit).await.expect("a change") });
    let names = chips(&canvas, &mut lib, |n| n.chips[0].sign == Sign::Renamed);
    assert_eq!(
        names.chips[0].ways,
        [Way::NewName("mira_old".into()), Way::Version(2)]
    );
    let at = lib
        .cx
        .debug_bounds("name-Way(0, 0)")
        .expect("the button")
        .center();
    lib.cx.simulate_click(at, Default::default());
    let names = chips(&canvas, &mut lib, |n| n.chips[0].sign == Sign::Earlier);
    assert_eq!(names.chips[0].name, "mira_old");
    assert_eq!(prompt_of(&canvas, &mut lib), "@mira_old ");
    let at = lib
        .cx
        .debug_bounds("name-Way(0, 0)")
        .expect("the button")
        .center();
    lib.cx.simulate_click(at, Default::default());
    let names = chips(&canvas, &mut lib, |n| n.chips[0].sign == Sign::None);
    assert!(
        names.chips[0].line.starts_with("1 picture · "),
        "{:?}",
        names.chips[0].line
    );

    // Gone from this PC: said, and the run is known not to start.
    std::fs::remove_dir_all(lib.dir.join("assets/items")).expect("the library");
    lib.engine.asset_library().refresh().expect("read again");
    back(&canvas, &mut lib);
    lib.keys("end");
    write(&mut lib, "x ");
    let names = chips(&canvas, &mut lib, |n| n.chips[0].sign == Sign::Stops);
    assert_eq!(names.chips[0].ways, [Way::Import, Way::Choose, Way::Plain]);
}

/// Ctrl+Up and Ctrl+Down take a name with its file as one word; a copy and a paste keep it.
#[gpui_kit::test]
fn a_name_keeps_its_weight_and_its_copy(cx: &mut TestAppContext) {
    let dir = Dir::new("name-weights");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    people(&mut lib);
    let canvas = template(&mut lib, "h3-reference-to-video.graft", "");
    write(&mut lib, "see @mira.face");
    lib.keys("ctrl-up");
    assert_eq!(prompt_of(&canvas, &mut lib), "see (@mira.face:1.1)");
    lib.keys("ctrl-down");
    assert_eq!(prompt_of(&canvas, &mut lib), "see @mira.face");
    assert_eq!(bound(&canvas, &mut lib), ["mira"]);
    lib.keys("ctrl-a ctrl-c right ctrl-v");
    assert_eq!(prompt_of(&canvas, &mut lib), "see @mira.facesee @mira.face");
    lib.keys("ctrl-z");
    assert_eq!(prompt_of(&canvas, &mut lib), "see @mira.face");
    // Pasted from elsewhere: a name the library has is one, the rest stays what it is.
    lib.cx
        .write_to_clipboard(gpui_kit::ClipboardItem::new_string(
            " and @harbour, ann@mira.example, @nobody".into(),
        ));
    lib.keys("ctrl-v");
    assert_eq!(
        prompt_of(&canvas, &mut lib),
        "see @mira.face and @harbour, ann@mira.example, @nobody"
    );
    assert_eq!(bound(&canvas, &mut lib), ["harbour", "mira"]);
}

/// The larger editor has the list, the chips and the keyboard of the card.
#[gpui_kit::test]
fn the_larger_editor_has_the_names(cx: &mut TestAppContext) {
    let dir = Dir::new("name-large");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    people(&mut lib);
    let canvas = template(&mut lib, "h3-reference-to-video.graft", "");
    canvas.update_in(lib.cx, |c, window, cx| c.enlarge(window, cx));
    lib.cx.run_until_parked();
    write(&mut lib, "@harb");
    assert!(open(&mut lib));
    // A press on a row of the list, which may hang out of the panel, does not close the panel.
    let row = lib.cx.debug_bounds("pick-list").expect("the list").center();
    lib.cx
        .simulate_mouse_down(row, gpui_kit::MouseButton::Left, Default::default());
    lib.cx.run_until_parked();
    assert!(lib.cx.debug_bounds("large-prompt").is_some());
    lib.cx
        .simulate_mouse_up(row, gpui_kit::MouseButton::Left, Default::default());
    lib.cx.run_until_parked();
    chips(&canvas, &mut lib, |n| n.gets.is_some());
    assert_eq!(prompt_of(&canvas, &mut lib), "@harbour");
    lib.keys("tab enter");
    assert!(lib.cx.debug_bounds("name-gets").is_some(), "the details");
    lib.keys("escape");
    assert!(
        lib.cx.debug_bounds("large-prompt").is_some(),
        "only the details close"
    );
}

/// An Asset node: its sockets are those of its asset, and one with a wire stays.
#[gpui_kit::test]
fn an_asset_node_has_what_its_asset_has(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-node");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    lib.cx.simulate_accessibility_activation();
    people(&mut lib);
    let canvas = template(&mut lib, "h3-reference-to-video.graft", "");
    let mira = lib.named("mira");
    let harbour = lib.named("harbour");
    let node = canvas
        .update_in(lib.cx, |c, _, cx| c.use_asset(&mira, None, cx))
        .expect("a node");
    lib.cx.run_until_parked();
    let id = node.to_string();
    let card = |lib: &mut Lib, id: &str| canvas.read_with(lib.cx, |c, _| c.card_of(id));
    let (outputs, inputs, title, _) = card(&mut lib, &id);
    assert_eq!(outputs, ["Asset", "Picture", "Sound"]);
    assert_eq!(
        inputs,
        ["asset", "picture"],
        "a list only where there is a choice"
    );
    assert_eq!(title, "@mira");
    canvas.update_in(lib.cx, |c, _, cx| {
        c.show_text(&id, "asset", 1.0);
        cx.notify();
    });
    lib.cx.run_until_parked();
    let told = super::asset_tests::spoken(lib.cx);
    assert!(
        told.iter()
            .any(|t| t == "Paragraph Character · 4 files · version 1"),
        "{told:?}"
    );
    assert!(
        told.iter().any(|t| t == "Button Choose another asset"),
        "{told:?}"
    );

    // The Asset output into the node that takes a whole one: it says what it sends.
    let of = canvas.update_in(lib.cx, |c, _, cx| c.reference_for_test(&id, cx));
    lib.cx.run_until_parked();
    let (.., notes) = card(&mut lib, &of);
    assert_eq!(notes, ["Sends 3 pictures and a voice"]);

    // Another asset with less: the wired socket stays, the others go.
    canvas.update_in(lib.cx, |c, _, cx| c.give_for_test(&id, &harbour.id, cx));
    lib.cx.run_until_parked();
    let (outputs, inputs, title, _) = card(&mut lib, &id);
    assert_eq!(
        (outputs, inputs, title),
        (
            vec!["Asset".into(), "Picture".into()],
            vec!["asset".to_owned()],
            "@harbour".into()
        )
    );
    lib.cx.dispatch_action(crate::actions::Undo);
    assert_eq!(card(&mut lib, &id).2, "@mira");

    // Not on this PC: it says so and helps.
    std::fs::remove_dir_all(lib.dir.join("assets/items")).expect("the library");
    lib.engine.asset_library().refresh().expect("read again");
    canvas.update_in(lib.cx, |c, _, cx| c.ask_again(cx));
    lib.wait("the news", |s| {
        super::asset_tests::spoken(s.cx)
            .iter()
            .any(|t| t.contains("@mira is not on this PC"))
    });
    assert!(lib.hears("Button Import…") && lib.hears("Button Choose another…"));
}

/// A socket for a whole asset has the picker too: it adds the node and the wire in one step.
#[gpui_kit::test]
fn a_socket_for_an_asset_chooses_one(cx: &mut TestAppContext) {
    let dir = Dir::new("asset-socket");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    people(&mut lib);
    let canvas = template(&mut lib, "h3-reference-to-video.graft", "");
    let mira = lib.named("mira");
    let of = canvas.update_in(lib.cx, |c, _, cx| c.reference_for_test("", cx));
    let before = canvas.read_with(lib.cx, |c, _| c.shown_doc().nodes.len());
    canvas.update_in(lib.cx, |c, _, cx| c.give_for_test(&of, &mira.id, cx));
    lib.cx.run_until_parked();
    let (.., notes) = canvas.read_with(lib.cx, |c, _| c.card_of(&of));
    assert_eq!(notes, ["Sends 3 pictures and a voice"]);
    lib.cx.dispatch_action(crate::actions::Undo);
    assert_eq!(
        canvas.read_with(lib.cx, |c, _| c.shown_doc().nodes.len()),
        before
    );
}
