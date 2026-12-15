//! The onion skin's percentage typed in a test window.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, TestAppContext, px, size};

use super::{CompareMode, CompareView};
use crate::media::video::PlayerLayout;

#[gpui_kit::test]
fn the_opacity_is_kept_as_typed(cx: &mut TestAppContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
    });
    let mut view = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let compare = cx.new(|cx| {
            let mut v = CompareView::new(PlayerLayout::node_body(), cx);
            // No pictures: they would be read on a thread of their own, which a test window does not allow.
            v.set_images(Vec::new(), Vec::new(), CompareMode::Onion, cx);
            v
        });
        view = Some(compare.clone());
        Root::new(compare, window, cx)
    });
    let view = view.expect("the window made its view");
    cx.simulate_resize(size(px(500.0), px(700.0)));
    cx.run_until_parked();
    // The other controls of the view take no Tab: the first stop is the number.
    let type_and = |text: &str, key: &str, cx: &mut gpui_kit::VisualTestContext| {
        cx.simulate_keystrokes("tab");
        cx.run_until_parked();
        assert!(view.read_with(cx, |v, _| v.typing.is_open()), "Tab opens the number");
        if !text.is_empty() {
            cx.simulate_input(text);
        }
        cx.simulate_keystrokes(key);
        cx.run_until_parked();
        assert!(!view.read_with(cx, |v, _| v.typing.is_open()), "{key} closes it");
        cx.update(|window, cx| window.blur(cx));
        cx.run_until_parked();
        view.read_with(cx, |v, _| v.opacity)
    };
    assert_eq!(type_and("", "enter", cx), 0.5, "nothing typed");
    assert_eq!(type_and("33,3", "enter", cx), 0.333);
    assert_eq!(type_and("70", "escape", cx), 0.333);
    assert_eq!(type_and("abc", "enter", cx), 0.333);
    assert_eq!(type_and("250", "enter", cx), 1.0, "held at 100 %");
    assert_eq!(type_and("", "down enter", cx), 0.99);
    assert_eq!(type_and("", "shift-down enter", cx), 0.89);
}
