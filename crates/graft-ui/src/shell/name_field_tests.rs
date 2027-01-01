//! "@names" in every kind of text field: a plain text, the prompt of an interface, with an input method, at any zoom; and
//! that typing leaves the canvas as a full look at the workflow would.

use gpui_kit::{Entity, TestAppContext};
use graft_graph::GraphDoc;
use serde_json::{Value, json};
use std::sync::Arc;

use super::asset_tests::Lib;
use super::layout_tests::Dir;
use super::name_tests::{people, write};
use crate::canvas::CanvasView;

/// Opens a workflow with the cursor in `port` of the node "p".
fn field(lib: &mut Lib, nodes: Value, subgraphs: Value, port: &str) -> Entity<CanvasView> {
    let doc: GraphDoc = serde_json::from_value(json!({
        "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000002", "meta": {"title": "Fields"},
        "nodes": nodes, "subgraphs": subgraphs, "layout": {"root": {"nodes": {"p": {"pos": [0, 0]}, "q": {"pos": [0, 900]}}}}
    }))
    .expect("a workflow");
    lib.shell
        .update(lib.cx, |s, cx| s.open_graph(Arc::new(doc), None, cx));
    lib.cx.dispatch_action(crate::actions::ShowGraph);
    lib.cx.run_until_parked();
    let canvas = lib.shell.read_with(lib.cx, |s, _| s.panels.graph().clone());
    lib.wait("the field", |s| {
        canvas.update_in(s.cx, |c, window, cx| c.write_in("p", port, window, cx))
    });
    canvas
}

fn words(canvas: &Entity<CanvasView>, lib: &Lib, port: &str) -> String {
    let doc = serde_json::to_value(&*canvas.read_with(lib.cx, |c, _| c.shown_doc())).expect("JSON");
    doc["nodes"]["p"]["inputs"][port]["value"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

fn bound(canvas: &Entity<CanvasView>, lib: &Lib) -> Vec<String> {
    canvas.read_with(lib.cx, |c, _| {
        c.shown_doc().assets.keys().cloned().collect()
    })
}

fn open(lib: &mut Lib) -> bool {
    lib.cx.run_until_parked();
    lib.cx.debug_bounds("pick-list").is_some()
}

#[gpui_kit::test]
fn a_plain_text_has_the_names(cx: &mut TestAppContext) {
    let dir = Dir::new("name-string");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    let canvas = field(
        &mut lib,
        json!({"p": {"type": "graft.std@1.0/String"}}),
        json!({}),
        "value",
    );
    write(&mut lib, "a pier, @mi");
    assert!(open(&mut lib));
    lib.keys("enter");
    assert_eq!(words(&canvas, &lib, "value"), "a pier, @mira");
    assert_eq!(bound(&canvas, &lib), ["mira"]);
    lib.wait("the chip", |s| {
        canvas.read_with(s.cx, |c, _| c.chips_of("p", "value").is_some())
    });
}

#[gpui_kit::test]
fn the_prompt_of_an_interface_has_the_names(cx: &mut TestAppContext) {
    let dir = Dir::new("name-interface");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    let inside = json!({"sg_scene": {"title": "Scene",
        "inputs": [{"name": "scene", "type": "String", "widget": {"prompt": {}}}],
        "outputs": [{"name": "text", "type": "String", "from": "n_words:out"}],
        "nodes": {"n_words": {"type": "graft.std@1.0/StringTemplate", "inputs": {"template": {"from": "$in:scene"}}}}}});
    let canvas = field(
        &mut lib,
        json!({"p": {"type": "@sub/sg_scene"}}),
        inside,
        "scene",
    );
    write(&mut lib, "@to");
    assert!(open(&mut lib));
    lib.keys("enter");
    assert_eq!(words(&canvas, &lib, "scene"), "@tom");
    assert_eq!(bound(&canvas, &lib), ["tom"]);
    lib.wait("the chip", |s| {
        canvas.read_with(s.cx, |c, _| c.chips_of("p", "scene").is_some())
    });
}

#[gpui_kit::test]
fn an_input_method_is_left_alone(cx: &mut TestAppContext) {
    // Japanese, then Korean: the letters on the way, the word, and what the name is.
    for (n, (steps, word)) in [(["m", "み", "みら"], "未来"), (["ㅁ", "미", "밀"], "미라")]
        .into_iter()
        .enumerate()
    {
        let dir = Dir::new(&format!("name-ime-{n}"));
        let mut lib = Lib::start(&dir, &["tom", word], cx);
        let canvas = field(
            &mut lib,
            json!({"p": {"type": "graft.std@1.0/StringTemplate"}}),
            json!({}),
            "template",
        );
        let compose = |lib: &mut Lib, text: &str, done: bool| {
            canvas.update_in(lib.cx, |c, window, cx| {
                c.compose_for_test(text, done, window, cx)
            });
            lib.cx.run_until_parked();
        };
        write(&mut lib, "@");
        assert!(open(&mut lib));
        for step in steps {
            compose(&mut lib, step, false);
            let now = canvas.update_in(lib.cx, |c, window, cx| c.field_for_test(window, cx));
            assert_eq!(
                now,
                (format!("@{step}"), true),
                "{n}: nothing is lost, and the word goes on"
            );
        }
        // Enter ends the word of the input method; it takes nothing from the list.
        lib.keys("enter");
        let (now, _) = canvas.update_in(lib.cx, |c, window, cx| c.field_for_test(window, cx));
        assert!(!now.contains("tom") && !now.contains(word), "{n}: {now}");
        canvas.update_in(lib.cx, |c, window, cx| c.type_for_test("@", window, cx));
        lib.keys("ctrl-end");
        compose(&mut lib, steps[2], false);
        compose(&mut lib, word, true);
        assert_eq!(words(&canvas, &lib, "template"), format!("@{word}"));
        assert_eq!(bound(&canvas, &lib), [word]);
        write(&mut lib, " 1");
        assert_eq!(words(&canvas, &lib, "template"), format!("@{word} 1"));
        drop(lib);
        cx.run_until_parked();
    }
}

#[gpui_kit::test]
fn the_list_is_there_at_any_zoom(cx: &mut TestAppContext) {
    let dir = Dir::new("name-zoom");
    let mut lib = Lib::start(&dir, &["tom", "mira"], cx);
    let canvas = field(
        &mut lib,
        json!({"p": {"type": "graft.std@1.0/StringTemplate"}}),
        json!({}),
        "template",
    );
    let window = lib.cx.update(|window, _| window.viewport_size());
    for zoom in [0.3, 0.5, 1.0, 1.5, 2.0] {
        canvas.update_in(lib.cx, |c, _, cx| {
            c.show_text("p", "template", zoom);
            cx.notify();
        });
        lib.cx.run_until_parked();
        write(&mut lib, " @");
        let list = lib
            .cx
            .debug_bounds("pick-list")
            .unwrap_or_else(|| panic!("no list at {zoom}"));
        assert!(
            list.left() >= gpui_kit::px(0.0) && list.right() <= window.width,
            "{zoom}: {list:?}"
        );
        assert!(
            list.top() >= gpui_kit::px(0.0) && list.bottom() <= window.height,
            "{zoom}: {list:?}"
        );
        write(&mut lib, "to");
        lib.keys("enter");
        assert!(
            words(&canvas, &lib, "template").ends_with(" @tom"),
            "{zoom}"
        );
    }
}

/// Only the row that is written in is looked at while typing. What that leaves is what a look at everything gives.
#[gpui_kit::test]
fn typing_leaves_what_a_full_look_gives(cx: &mut TestAppContext) {
    let dir = Dir::new("name-short");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    people(&mut lib);
    let nodes = json!({"p": {"type": "graft.std@1.0/StringTemplate"}, "q": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "p:out"}}}});
    let canvas = field(&mut lib, nodes, json!({}), "template");
    let same = |lib: &mut Lib, when: &str| {
        lib.cx.run_until_parked();
        let short = canvas.read_with(lib.cx, |c, _| c.projected());
        canvas.update_in(lib.cx, |c, _, cx| c.project_anew(cx));
        let long = canvas.read_with(lib.cx, |c, _| c.projected());
        let first = short.lines().zip(long.lines()).find(|(a, b)| a != b);
        assert!(short == long, "{when}: {first:?}");
    };
    for text in [
        "a",
        " pier",
        " at night, with a long line that goes on until it needs another row, and one more after it",
        " @to",
        "m",
        " and",
        " @mira.face",
    ] {
        write(&mut lib, text);
        same(&mut lib, text);
    }
    lib.keys("ctrl-z");
    let (shown, _) = canvas.update_in(lib.cx, |c, window, cx| c.field_for_test(window, cx));
    assert_eq!(
        shown,
        words(&canvas, &lib, "template"),
        "the field shows what the undo gave back"
    );
    same(&mut lib, "undo");
    lib.keys("ctrl-shift-z");
    same(&mut lib, "redo");
    lib.keys("ctrl-a backspace");
    same(&mut lib, "empty again");
}

/// A frame in which the canvas is as it was says all of it again.
#[gpui_kit::test]
fn a_screen_reader_keeps_the_canvas(cx: &mut TestAppContext) {
    let dir = Dir::new("name-kept");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    lib.cx.simulate_accessibility_activation();
    let canvas = field(
        &mut lib,
        json!({"p": {"type": "graft.std@1.0/StringTemplate"}}),
        json!({}),
        "template",
    );
    write(&mut lib, "@tom");
    lib.wait("the chip", |s| {
        canvas.read_with(s.cx, |c, _| c.chips_of("p", "template").is_some())
    });
    lib.cx.run_until_parked();
    // Something else in the window is drawn again.
    lib.cx.dispatch_action(crate::actions::ShowLog);
    lib.shell.update(lib.cx, |_, cx| cx.notify());
    lib.cx.run_until_parked();
    let told = super::asset_tests::spoken(lib.cx);
    assert!(
        told.iter().any(|t| t.starts_with("Button tom, ")),
        "{told:?}"
    );
}

/// The tick on the picture of a text covers none of its words.
#[gpui_kit::test]
fn a_text_card_starts_beside_its_tick(cx: &mut TestAppContext) {
    let dir = Dir::new("name-card");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let tick = format!("tick-{}", lib.named("tom").id.as_str());
    lib.wait("the words", |s| s.cx.debug_bounds("asset-words").is_some());
    let words = lib.cx.debug_bounds("asset-words").expect("the words");
    let tick = lib
        .cx
        .debug_bounds(Box::leak(tick.into_boxed_str()))
        .expect("the tick");
    assert!(words.left() >= tick.right(), "{words:?} {tick:?}");
}

/// A name that stood in the text before it meant anything stays a plain word when the same is written again, and the
/// cursor stays where it is.
#[gpui_kit::test]
fn an_older_word_leaves_the_cursor_alone(cx: &mut TestAppContext) {
    let dir = Dir::new("name-older");
    let mut lib = Lib::start(&dir, &["tom"], cx);
    let text = "@tom was here, and @tom again.";
    let canvas = field(
        &mut lib,
        json!({"p": {"type": "graft.std@1.0/StringTemplate", "inputs": {"template": {"value": text}}}}),
        json!({}),
        "template",
    );
    lib.keys("ctrl-end");
    write(&mut lib, " Now @tom walks on");
    let full = "\\@tom was here, and \\@tom again. Now @tom walks on";
    assert_eq!(words(&canvas, &lib, "template"), full);
    let (shown, _) = canvas.update_in(lib.cx, |c, window, cx| c.field_for_test(window, cx));
    assert_eq!(shown, full);
    assert_eq!(bound(&canvas, &lib), ["tom"]);
}
