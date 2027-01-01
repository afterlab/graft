//! Views that are drawn once and kept until they change. A screen reader hears only what a frame draws, so while one
//! listens nothing is kept: what stood still would be missing for it.

use gpui_kit::*;

#[derive(IntoElement)]
pub struct Kept {
    view: AnyView,
    style: StyleRefinement,
}

/// `view`, laid out as `style` says and drawn again only when it asks for it.
pub fn kept(view: impl Into<AnyView>, style: StyleRefinement) -> Kept {
    Kept {
        view: view.into(),
        style,
    }
}

impl RenderOnce for Kept {
    fn render(self, window: &mut Window, _: &mut App) -> impl IntoElement {
        if !window.is_a11y_active() {
            return self.view.cached(self.style).into_any_element();
        }
        let mut frame = div();
        *frame.style() = self.style;
        frame.child(self.view).into_any_element()
    }
}
