//! Assets in the chat: "@", what goes to whom, "+", the cards of what was made and asked.

use gpui_kit::{Modifiers, MouseButton, TestAppContext};
use graft_assistant::fake::Step;
use graft_assistant::models::Choice;
use graft_assistant::outside::Agent;
use graft_core::{AssetsExt as _, LocalEngine};
use graft_types::{FileInput, NewAsset};
use serde_json::json;
use std::sync::Arc;

use super::{Window, script};
use crate::{assets_tab::picker, popup};

impl Window<'_> {
    fn engine(&mut self) -> Arc<LocalEngine> {
        self.cx
            .update(|_, cx| crate::models::downloads::engine(cx))
            .expect("an engine")
    }

    /// An asset with a text for each label.
    fn asset(&mut self, name: &str, labels: &[&str]) {
        let files = labels
            .iter()
            .map(|label| {
                let file = self.dir.0.join(format!("{name}-{label}.txt"));
                std::fs::write(&file, format!("the {label} of {name}")).expect("a file");
                FileInput {
                    label: Some((*label).to_owned()),
                    ..FileInput::path(file)
                }
            })
            .collect();
        let new = NewAsset {
            name: name.to_owned(),
            files,
            ..NewAsset::default()
        };
        let engine = self.engine();
        engine
            .handle()
            .block_on(engine.assets().add(new))
            .expect("an asset");
        // The names of the "@" list are read again.
        self.settle_until("the list knows it", |w| {
            w.cx.update(|_, cx| crate::assets_tab::at_list::named(name, cx))
                .is_some()
        });
    }

    fn settle_until(&mut self, what: &str, is: impl Fn(&mut Self) -> bool) {
        let began = std::time::Instant::now();
        while !is(self) {
            assert!(began.elapsed().as_secs() < 20, "never came: {what}");
            std::thread::sleep(std::time::Duration::from_millis(5));
            self.cx
                .executor()
                .advance_clock(std::time::Duration::from_millis(50));
            self.cx.run_until_parked();
        }
    }

    fn has(&mut self, name: &str) -> bool {
        self.engine().asset_library().find(name).is_some()
    }

    fn click(&mut self, selector: &'static str) {
        self.settle_until(selector, |w| w.cx.debug_bounds(selector).is_some());
        let at = self.cx.debug_bounds(selector).expect("drawn").center();
        self.cx.simulate_click(at, Modifiers::default());
        self.cx.run_until_parked();
    }
}

#[gpui_kit::test]
fn at_names_assets_nodes_and_results(cx: &mut TestAppContext) {
    let mut w = Window::open("at-assets", vec![script("", vec![Step::say("Yes.")])], cx);
    w.asset("mira", &["face", "voice"]);
    w.asset("tom", &["face"]);
    w.canvas.update(w.cx, |c, cx| c.add_a_text_for_test(cx));
    w.cx.run_until_parked();
    w.write("put @");
    // Both assets and the node.
    assert_eq!(
        w.read(|p| p.composer.at.as_ref().map(|at| at.items.len())),
        Some(3)
    );
    w.write("mi");
    w.keys("enter");
    assert_eq!(w.in_the_box(), "put @mira");
    // The Right arrow goes on with the files of one.
    w.write("and @mir");
    w.keys("right");
    assert!(w.in_the_box().ends_with("@mira."), "{}", w.in_the_box());
    assert_eq!(
        w.read(|p| p.composer.at.as_ref().map(|at| at.items.len())),
        Some(2)
    );
    // "@mira." may end a sentence: nothing is lit until an arrow says so.
    w.keys("down down enter");
    assert!(
        w.in_the_box().ends_with("@mira.voice"),
        "{}",
        w.in_the_box()
    );
    // Escape closes the list and keeps the words.
    w.write("@to");
    assert!(w.read(|p| p.composer.at.is_some()));
    w.keys("escape");
    assert!(w.read(|p| p.composer.at.is_none()));
    assert!(w.in_the_box().ends_with("@to"));
    // Nothing is said about sending while the model on this PC answers.
    assert!(w.cx.debug_bounds("named-mira").is_none());
}

#[gpui_kit::test]
fn a_tile_says_what_goes_to_whom_before_anything_is_sent(cx: &mut TestAppContext) {
    let mut w = Window::open("at-tile", vec![script("", vec![Step::say("Yes.")])], cx);
    w.asset("tom", &["face"]);
    let engine = w.engine();
    w.cx.update(|_, cx| {
        crate::assistant::shared(&engine, cx).use_model(Choice::Outside(Agent::Claude))
    });
    w.cx.run_until_parked();
    w.cx.simulate_accessibility_activation();
    w.write("what about @tom ");
    w.settle_until("the tile", |w| w.cx.debug_bounds("named-tom").is_some());
    let tree =
        w.cx.update(|window, _| window.debug_a11y_tree_json())
            .expect("a tree");
    assert!(
        tree.contains("Sends name, type, labels and description to Anthropic"),
        "{tree}"
    );
    // Nothing has left yet: there is no turn.
    assert_eq!(
        w.read(|p| p
            .shown
            .as_ref()
            .map(|s| s.chat.turns().count())
            .unwrap_or(0)),
        0
    );
    // The tile takes the name out again.
    let tile = w.cx.debug_bounds("named-tom").expect("drawn");
    let close = gpui_kit::point(tile.right() - gpui_kit::px(14.0), tile.center().y);
    w.cx.simulate_click(close, Modifiers::default());
    w.cx.run_until_parked();
    assert_eq!(w.in_the_box(), "what about");
    assert!(w.cx.debug_bounds("named-tom").is_none());
}

#[gpui_kit::test]
fn plus_offers_an_asset(cx: &mut TestAppContext) {
    let mut w = Window::open("plus-assets", vec![script("", vec![Step::say("Yes.")])], cx);
    w.asset("tom", &["face"]);
    w.write("use");
    w.click("assistant-add");
    let pressed =
        w.cx.update(|window, cx| popup::press("From Assets…", window, cx));
    assert!(pressed);
    w.cx.run_until_parked();
    w.settle_until("the picker", |w| {
        let view = w.cx.update(|window, cx| picker::top(window, cx));
        view.is_some_and(|v| v.read_with(w.cx, |p, _| !p.order().is_empty()))
    });
    w.keys("enter");
    w.settle_until("the name", |w| w.in_the_box() == "use @tom");
}

fn make(name: &str) -> Vec<Step> {
    let file = json!([{"from": "attachment:1", "label": "words"}]);
    vec![
        Step::call(
            "edit_asset",
            json!({"do": "make", "name": name, "files": file}),
        ),
        Step::say("Saved it."),
    ]
}

/// The card of a made asset has its picture and Undo; before a delete is allowed nothing is deleted.
#[gpui_kit::test]
fn what_was_made_has_a_card_and_what_goes_is_asked(cx: &mut TestAppContext) {
    let mut steps = make("harbour");
    steps.extend([
        Step::call(
            "edit_asset",
            json!({"do": "set", "name": "tom", "tags": ["cast"]}),
        ),
        Step::say("Tagged."),
        Step::call("edit_asset", json!({"do": "delete", "name": "tom"})),
        Step::say("Gone."),
    ]);
    let mut w = Window::open("asset-cards", vec![script("", steps)], cx);
    w.asset("tom", &["face"]);
    let note = w.dir.0.join("note.txt");
    std::fs::write(&note, "a harbour").expect("a file");
    w.act(|p, _, cx| p.add_pictures(vec![note.clone()], cx));
    w.ask("Keep this as harbour");
    w.ended();
    assert!(w.has("harbour"));
    w.click("asset-undo");
    w.settle_until("taken back", |w| !w.has("harbour"));
    // A right click on what was sent offers the same two rows.
    w.settle_until("the tile", |w| w.cx.debug_bounds("chat-piece-0").is_some());
    let at = w.cx.debug_bounds("chat-piece-0").expect("drawn").center();
    w.cx.simulate_mouse_down(at, MouseButton::Right, Modifiers::default());
    w.cx.run_until_parked();
    assert!(w.cx.update(|window, cx| popup::press("Save as Asset…", window, cx)));
    w.cx.run_until_parked();
    w.cx.update(|window, cx| crate::dialog::close(window, cx));
    w.cx.run_until_parked();
    // A change has its card too, and its Undo takes the tag off again.
    w.act(|p, window, cx| p.focus_box(window, cx));
    w.ask("Tag tom");
    w.ended();
    let tags = |w: &mut Window| w.engine().asset_library().find("tom").expect("tom").tags;
    assert_eq!(tags(&mut w), ["cast"]);
    w.settle_until("its card", |w| {
        w.cx.debug_bounds("asset-card-tom").is_some()
    });
    w.click("asset-undo");
    w.settle_until("taken back", |w| tags(w).is_empty());
    w.act(|p, window, cx| p.focus_box(window, cx));
    w.ask("Delete tom");
    w.until("the question", |p| p.asking().is_some());
    w.settle_until("its picture", |w| {
        w.cx.debug_bounds("question-asset").is_some()
    });
    assert!(w.has("tom"), "nothing is gone before the answer");
    // The keyboard is at the question: Tab goes to its first button.
    w.keys("tab");
    let enter = gpui_kit::Keystroke::parse("enter").expect("a key");
    w.cx.simulate_event(gpui_kit::KeyDownEvent {
        keystroke: enter.clone(),
        is_held: false,
        prefer_character_input: false,
    });
    w.cx.simulate_event(gpui_kit::KeyUpEvent { keystroke: enter });
    w.ended();
    assert!(w.has("tom"));
}
