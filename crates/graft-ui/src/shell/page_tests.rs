//! The pages in the tab row, through the real window.

use gpui_kit::{Entity, TestAppContext, VisualTestContext, px, size};

use super::Shell;
use super::layout_tests::{Dir, open};
use crate::actions;

fn start<'a>(dir: &Dir, cx: &'a mut TestAppContext) -> (Entity<Shell>, &'a mut VisualTestContext) {
    let (shell, _events, cx) = open(&dir.0, cx);
    cx.simulate_resize(size(px(1600.0), px(1000.0)));
    cx.run_until_parked();
    (shell, cx)
}

/// The row as it reads, the one on screen in brackets.
fn row(shell: &Entity<Shell>, cx: &mut VisualTestContext) -> String {
    let tabs = shell.read_with(cx, |s, cx| s.all_tabs(cx));
    let names = tabs.iter().map(|t| match t.active {
        true => format!("[{}]", t.title),
        false => t.title.clone(),
    });
    names.collect::<Vec<_>>().join(" ")
}

#[gpui_kit::test]
fn the_library_opens_in_a_tab_over_the_canvas(cx: &mut TestAppContext) {
    let dir = Dir::new("page-tab");
    let (shell, cx) = start(&dir, cx);
    cx.dispatch_action(actions::ShowModelLibrary);
    cx.run_until_parked();
    assert_eq!(row(&shell, cx), "Untitled [Model library]");
    let place = cx.debug_bounds("side-discover").expect("it is drawn");
    assert!(place.size.width > px(100.0));
}
