//! The gallery: one thumbnail per output, A and B marked. Click selects A, Ctrl+click or right
//! click selects B.

use gpui_kit::*;
use graft_tokens as tk;

use super::item::OutputItem;
use super::panel::OutputsPanel;
use super::ui::tag;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// Thumbnails are drawn this much larger than the token thumbnail size in a wide panel (1.0: the dock is short, the stage needs the room).
const THUMB_SCALE: f32 = 1.0;
/// In a narrow panel the gallery is one row of thumbnails under the view that scrolls sideways.
const MAX_ROWS: f32 = 1.0;

impl OutputsPanel {
    fn thumb_side(&self) -> Pixels {
        theme::px_size(tk::Size::ImageThumbnail) * if self.compact { 1.0 } else { THUMB_SCALE }
    }

    fn thumb(&self, item: &OutputItem, cx: &mut Context<Self>) -> Stateful<Div> {
        let side = self.thumb_side();
        let (is_a, is_b) = (self.a == Some(item.id), self.b == Some(item.id));
        let edge = if is_a {
            theme::color(tk::ColorRole::Accent)
        } else if is_b {
            theme::color(tk::ColorRole::Label(3))
        } else {
            theme::color(tk::ColorRole::Border)
        };
        let face = match &item.thumb {
            Some(image) => img(image.clone()).size_full().object_fit(ObjectFit::Contain).into_any_element(),
            None => {
                let glyph = if item.problem.is_some() { Icon::ErrorCircle } else { Icon::Info };
                div()
                    .size_full()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .type_role(tk::TypeRole::UiSmall)
                    .child(icon(glyph, tk::Size::IconLarge, tk::ColorRole::Faint))
                    .child(item.path.extension().map(|e| e.to_string_lossy().to_uppercase()).unwrap_or_default())
                    .children(item.preview.as_ref().map(|text| div().w_full().px(theme::px_space(tk::Space::Xs)).max_h(side * 0.5).overflow_hidden().type_role(tk::TypeRole::UiSmall).child(text.lines().take(3).collect::<Vec<_>>().join("\n"))))
                    .into_any_element()
            }
        };
        let mut frame = div()
            .relative()
            .size(side)
            .flex_none()
            .overflow_hidden()
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .border(theme::px_size(if is_a || is_b { tk::Size::SelectionEdge } else { tk::Size::Hairline }))
            .border_color(edge)
            .child(face);
        let pad = theme::px_space(tk::Space::Xs);
        if is_a {
            frame = frame.child(div().absolute().top(pad).left(pad).child(tag("A", tk::ColorRole::Accent)));
        }
        if is_b {
            frame = frame.child(div().absolute().top(pad).right(pad).child(tag("B", tk::ColorRole::Label(3))));
        }
        let id = item.id;
        div()
            .id(("output", id as usize))
            .w(side)
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    window.focus(&this.focus, cx);
                    {
                        this.user_picked = true;
                        if e.modifiers.secondary(cx) { this.select_b(id, cx) } else { this.select_a(id, cx) }
                    }
                }),
            )
            .on_mouse_down(MouseButton::Right, cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                this.user_picked = true;
                this.select_b(id, cx)
            }))
            .child(frame)
            .child(
                div()
                    .w_full()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(if is_a || is_b { tk::ColorRole::Foreground } else { tk::ColorRole::Muted }))
                    .child(item.name.clone()),
            )
    }

    /// Room for `MAX_ROWS` rows: thumbnail, caption and the gaps between rows and around the grid.
    fn gallery_max_height(&self) -> Pixels {
        let caption = px(tk::font(tk::TypeRole::UiSmall).line_height);
        let gap = theme::px_space(tk::Space::S);
        (self.thumb_side() + caption + gap) * MAX_ROWS + gap
    }

    /// The thumbnails. In a wide panel (the dock under the canvas, short and wide) they are a column
    /// beside the view, so the view keeps the dock's whole height; in a narrow one, a row under it.
    pub(super) fn gallery(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let items: Vec<Stateful<Div>> = self.items.iter().map(|item| self.thumb(item, cx)).collect();
        let pad = theme::px_space(tk::Space::S);
        let strip = div().id("gallery").flex_none().bg(theme::color(tk::ColorRole::Surface)).border_color(theme::color(tk::ColorRole::Border)).p(pad).flex().gap(pad);
        if self.compact {
            strip.w_full().max_h(self.gallery_max_height()).overflow_x_scroll().border_t_1().children(items)
        } else {
            strip.h_full().w(self.thumb_side() + pad * 2.0).flex_col().overflow_y_scroll().border_l_1().children(items)
        }
    }
}
