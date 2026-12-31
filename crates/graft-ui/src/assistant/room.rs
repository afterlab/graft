//! The room under the last message, and the newest turn at the top of the view. Pure.

use gpui_kit::{Pixels, px};
use graft_tokens::chat::{ROOM_LEAST, ROOM_MOST, ROOM_SHARE};

use crate::theme;

/// The room under the last message when the messages have `view` of height: the end of a chat never sits on the box.
pub fn under(view: Pixels) -> Pixels {
    (view * ROOM_SHARE).clamp(theme::scaled(ROOM_LEAST), theme::scaled(ROOM_MOST))
}

/// The least height of a turn that was just sent: it fills the view (without the space `over` it), so its question
/// stands at the top and the answer grows into the free room below, moving nothing.
pub fn whole(view: Pixels, over: Pixels) -> Pixels {
    (view - over).max(px(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[test]
    fn the_room_follows_the_height_and_stays_in_its_bounds() {
        assert_eq!(under(px(800.0)), px(ROOM_MOST));
        assert_eq!(under(px(400.0)), px(400.0) * ROOM_SHARE);
        assert_eq!(under(px(120.0)), px(ROOM_LEAST), "a low panel keeps some");
        assert_eq!(whole(px(500.0), px(12.0)), px(488.0));
        assert_eq!(whole(px(0.0), px(12.0)), px(0.0), "before the first layout");
    }
}
