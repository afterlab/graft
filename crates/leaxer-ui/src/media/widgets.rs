//! Small pieces shared by the video and audio transports: the timecode, the transport button and
//! label, and the scrub bar's bounds shared between its paint and its pointer listeners.

use std::{cell::Cell, rc::Rc};

use gpui_kit::*;
use leaxer_tokens as tk;

use crate::theme::{self, StyledExt};

/// Width in design px of a media viewer in the dock (the single bottom dock has no fixed side
/// width any more): the panel minimum width plus the extra-large space.
pub fn dock_width() -> f32 {
    tk::size(tk::Size::PanelMinWidth) + tk::space(tk::Space::Xxl)
}

/// `m:ss.t`, or `h:mm:ss` past an hour.
pub(crate) fn timecode(t: f64) -> String {
    let t = t.max(0.0);
    let (h, m, s) = ((t / 3600.0) as u64, ((t / 60.0) as u64) % 60, t % 60.0);
    if h > 0 {
        format!("{h}:{m:02}:{:02}", s as u64)
    } else {
        format!("{m}:{s:04.1}")
    }
}

/// Shared between the scrub bar's paint (writes its bounds) and its pointer listeners (read them).
#[derive(Clone, Default)]
pub struct ScrubBounds(Rc<Cell<Option<Bounds<Pixels>>>>);

impl ScrubBounds {
    pub(crate) fn set(&self, bounds: Bounds<Pixels>) {
        self.0.set(Some(bounds));
    }

    /// The pointer's position along the bar as 0..1.
    pub(crate) fn fraction(&self, x: Pixels) -> Option<f32> {
        let b = self.0.get()?;
        let w = f32::from(b.size.width).max(f32::EPSILON);
        Some((f32::from(x - b.origin.x) / w).clamp(0.0, 1.0))
    }
}

pub(crate) fn button(id: impl Into<ElementId>, active: bool) -> Stateful<Div> {
    let side = theme::rem_size(tk::Size::NodeControl);
    div()
        .id(id)
        .flex_none()
        .h(side)
        .min_w(side)
        .px(theme::rem_space(tk::Space::Xxs))
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::rem_radius(tk::Radius::Small))
        .bg(theme::color(if active {
            tk::ColorRole::Accent
        } else {
            tk::ColorRole::Field
        }))
        .hover(|s| s.bg(theme::color(tk::ColorRole::BorderHover)))
        .cursor_pointer()
}

pub(crate) fn label(text: impl Into<SharedString>, role: tk::ColorRole) -> Div {
    div()
        .type_role_rem(tk::TypeRole::Value)
        .text_color(theme::color(role))
        .child(text.into())
}
