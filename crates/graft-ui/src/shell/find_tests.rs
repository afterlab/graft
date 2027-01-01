//! Find an Action through the real window: opened by its keys, found by typing, run by Enter, and gone after Escape.

use gpui_kit::{Entity, TestAppContext, VisualTestContext, px, size};

use super::Shell;
use super::layout_tests::{Dir, open};
use crate::panels::PanelKind;
use crate::prefs::Page;

fn draw(cx: &mut VisualTestContext) {
    cx.run_until_parked();
    cx.update(|window, cx| window.draw(cx).clear(cx));
    cx.run_until_parked();
}

fn typed(text: &str, cx: &mut VisualTestContext) {
    cx.simulate_keystrokes("ctrl-k");
    draw(cx);
    cx.simulate_input(text);
    draw(cx);
}

/// The label under the highlight.
fn lit(shell: &Entity<Shell>, cx: &mut VisualTestContext) -> Option<String> {
    shell.read_with(cx, |s, cx| {
        let list = s.finder.as_ref()?.read(cx);
        Some(s.entries(cx).swap_remove(list.lit_item()?).label)
    })
}

#[gpui_kit::test]
fn the_keyboard_finds_and_runs_a_menu_item(cx: &mut TestAppContext) {
    let dir = Dir::new("find");
    let (shell, _events, cx) = open(&dir.0, cx);
    for (w, h) in [(1600.0, 1000.0), (1100.0, 700.0)] {
        cx.simulate_resize(size(px(w), px(h)));
        shell.update_in(cx, |s, window, cx| {
            s.set_start(false, cx);
            s.focus_canvas(window, cx);
        });
        typed("show queue", cx);
        let list = cx.debug_bounds("pick-list").expect("the list is drawn");
        assert!(list.left() > px(0.0) && list.right() < px(w) && list.bottom() < px(h));
        assert_eq!(
            lit(&shell, cx).as_deref(),
            Some("Queue"),
            "by the words of its shortcut"
        );
        cx.simulate_keystrokes("enter");
        draw(cx);
        shell.read_with(cx, |s, cx| {
            assert!(s.finder.is_none() && s.panel_shown(PanelKind::Queue, cx));
        });
        shell.update_in(cx, |s, window, cx| s.reset_layout(window, cx));
    }
}

#[gpui_kit::test]
fn a_new_asset_is_found(cx: &mut TestAppContext) {
    let dir = Dir::new("find-asset");
    let mut lib = super::asset_tests::Lib::start(&dir, &["tom"], cx);
    lib.cx.simulate_accessibility_activation();
    typed("add asset", lib.cx);
    assert_eq!(lit(&lib.shell, lib.cx).as_deref(), Some("Add Asset…"));
    lib.cx.simulate_keystrokes("enter");
    lib.wait("the dialog", |s| s.hears("Add asset"));
}

#[gpui_kit::test]
fn a_choice_is_named_after_its_submenu_and_what_cannot_be_used_is_not_chosen(
    cx: &mut TestAppContext,
) {
    let dir = Dir::new("find-choice");
    let (shell, _events, cx) = open(&dir.0, cx);
    shell.update_in(cx, |s, window, cx| s.focus_canvas(window, cx));
    typed("wire straight", cx);
    assert_eq!(lit(&shell, cx).as_deref(), Some("Wire Style: Straight"));
    cx.simulate_keystrokes("escape");
    draw(cx);
    assert!(shell.read_with(cx, |s, _| s.finder.is_none()));
    assert!(cx.debug_bounds("pick-list").is_none());
    let keyboard = cx.update(|window, cx| window.focused(cx).is_some());
    assert!(keyboard, "Escape gives the keyboard back");
    // No engine here: Validate is grey.
    typed("validate", cx);
    assert_eq!(lit(&shell, cx), None);
}

#[gpui_kit::test]
fn a_setting_opens_preferences_at_it(cx: &mut TestAppContext) {
    // Preferences asks the keychain from a thread of its own.
    cx.executor().allow_parking();
    let dir = Dir::new("find-setting");
    let (shell, _events, cx) = open(&dir.0, cx);
    shell.update_in(cx, |s, window, cx| s.show_start_first(window, cx));
    typed("high contrast", cx);
    assert_eq!(lit(&shell, cx).as_deref(), Some("High contrast"));
    cx.simulate_keystrokes("enter");
    draw(cx);
    let view = shell.read_with(cx, |s, _| match &s.prefs {
        Some(crate::prefs::Open::Window(_, view)) => view.upgrade(),
        _ => None,
    });
    let view = view.expect("Preferences is open");
    view.read_with(cx, |p, cx| {
        assert_eq!(p.shows(cx), (Page::Appearance, "High contrast".to_owned()));
    });
}
