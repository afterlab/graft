//! The tour through the real window: it points at what is on screen, covers none of it, goes back, and works by keyboard.

use gpui_kit::{
    Bounds, KeyUpEvent, Keystroke, Pixels, TestAppContext, VisualTestContext, px, size,
};

use super::layout_tests::{Dir, open};
use crate::help;

fn drawn(cx: &mut VisualTestContext, id: &'static str) -> Option<Bounds<Pixels>> {
    cx.run_until_parked();
    cx.update(|window, _| window.refresh());
    cx.run_until_parked();
    cx.debug_bounds(id)
}

/// A key pressed and let go: a button is pressed when the key goes up.
fn key(cx: &mut VisualTestContext, key: &'static str) {
    cx.simulate_keystrokes(key);
    let keystroke = Keystroke::parse(key).unwrap();
    cx.simulate_event(KeyUpEvent { keystroke });
    cx.run_until_parked();
}

#[gpui_kit::test]
fn every_step_stands_beside_what_it_is_about(cx: &mut TestAppContext) {
    let dir = Dir::new("tour");
    let (shell, _events, cx) = open(&dir.0, cx);
    for (w, h) in [(1600.0, 1000.0), (1100.0, 700.0)] {
        cx.simulate_resize(size(px(w), px(h)));
        shell.update_in(cx, |s, window, cx| s.show_start_first(window, cx));
        cx.dispatch_action(help::ShowTour);
        let title = shell.read_with(cx, |s, cx| {
            assert!(
                !s.canvas_covered(),
                "the tour is about a workflow, not about Start"
            );
            s.panels.graph().read(cx).workflows()[0].title.clone()
        });
        assert_eq!(title, "SDXL text to image");
        let mut stops = Vec::new();
        for button in [
            None,
            None,
            Some("panel-button graft.outputs"),
            Some("panel-button graft.models"),
            Some("panel-button graft.assistant"),
        ] {
            let tour = drawn(cx, "tour").expect("a step");
            let room = Bounds::new(Default::default(), size(px(w), px(h)));
            assert_eq!(tour.intersect(&room), tour, "all of it is in the window");
            if let Some(button) = button {
                let button = cx.debug_bounds(button).expect("the button it is about");
                assert!(!tour.intersects(&button), "{tour:?} covers {button:?}");
            }
            stops.push(tour.origin);
            key(cx, "enter");
        }
        assert!(stops[0] != stops[1] && stops[1] != stops[2], "{stops:?}");
        // Enter on the last step closes it, and the canvas has the keyboard.
        assert!(drawn(cx, "tour").is_none());
    }
}

#[gpui_kit::test]
fn the_start_page_covers_the_canvas(cx: &mut TestAppContext) {
    let dir = Dir::new("start-covers");
    let (shell, _events, cx) = open(&dir.0, cx);
    cx.simulate_resize(size(px(1600.0), px(1000.0)));
    shell.update_in(cx, |s, window, cx| s.show_start_first(window, cx));
    let button = drawn(cx, "start-new").expect("the page is drawn");
    let window = Bounds::new(Default::default(), size(px(1600.0), px(1000.0)));
    assert_eq!(button.intersect(&window), button, "and in sight");
}

/// The page that had the keyboard is gone: the workflow has it now, and shortcuts work without a click.
#[gpui_kit::test]
fn a_workflow_opened_from_start_has_the_keyboard(cx: &mut TestAppContext) {
    let dir = Dir::new("start-keys");
    let (shell, _events, cx) = open(&dir.0, cx);
    cx.simulate_resize(size(px(1600.0), px(1000.0)));
    shell.update_in(cx, |s, window, cx| s.show_start_first(window, cx));
    drawn(cx, "start-new").expect("the page is drawn");
    let card = graft_core::templates::templates()
        .iter()
        .find_map(|t| cx.debug_bounds(format!("template {}", t.name).leak()));
    let card = card.expect("a template").center();
    // The first time, the tour comes with the workflow.
    cx.simulate_mouse_down(card, gpui_kit::MouseButton::Left, Default::default());
    cx.update(|_, cx| help::begin(cx));
    cx.simulate_mouse_up(card, gpui_kit::MouseButton::Left, Default::default());
    assert!(drawn(cx, "tour").is_some());
    key(cx, "escape");
    assert!(drawn(cx, "tour").is_none());
    assert!(!shell.read_with(cx, |s, _| s.canvas_covered()));
    cx.simulate_keystrokes("ctrl-shift-n");
    cx.run_until_parked();
    assert!(
        shell.read_with(cx, |s, _| s.canvas_covered()),
        "Start again"
    );
}

#[gpui_kit::test]
fn the_tour_goes_back_and_escape_ends_it(cx: &mut TestAppContext) {
    let dir = Dir::new("tour-back");
    let (_shell, _events, cx) = open(&dir.0, cx);
    cx.simulate_resize(size(px(1600.0), px(1000.0)));
    cx.dispatch_action(help::ShowTour);
    let first = drawn(cx, "tour").unwrap();
    key(cx, "enter");
    assert_ne!(drawn(cx, "tour").unwrap(), first);
    // Shift+Tab from Next is Back.
    key(cx, "shift-tab");
    key(cx, "enter");
    assert_eq!(drawn(cx, "tour").unwrap(), first);
    key(cx, "escape");
    assert!(drawn(cx, "tour").is_none());
}
