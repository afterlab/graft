//! The rem-zoom wrapper. gpui-kit's Root resets the window rem every frame, so the canvas zooms its
//! node cards by pushing rem = `REM_PX × zoom` around each card's request_layout (and the layout
//! pass that measures its text), its prepaint and its paint. Card content is sized in rems
//! (`theme::rem_of`), so a card at zoom z is the same card scaled by z, with text shaped at the
//! zoomed size instead of a bitmap scaled afterwards.

use gpui_kit::*;
use leaxer_tokens as tk;

pub struct RemZoom {
    rem: Pixels,
    element: AnyElement,
}

impl RemZoom {
    pub fn new(zoom: f32, element: AnyElement) -> Self {
        Self { rem: px(tk::REM_PX * zoom), element }
    }

    /// Lay the element out at exactly `bounds` (geometry comes from tokens, never from layout)
    /// and prepaint it there.
    pub fn prepaint(&mut self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
        let element = &mut self.element;
        window.with_rem_size(Some(self.rem), |window| {
            element.layout_as_root(bounds.size.map(AvailableSpace::Definite), window, cx);
            element.prepaint_at(bounds.origin, window, cx);
        });
    }

    pub fn paint(&mut self, window: &mut Window, cx: &mut App) {
        let element = &mut self.element;
        window.with_rem_size(Some(self.rem), |window| element.paint(window, cx));
    }
}
