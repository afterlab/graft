//! The thumbnails under the selected output: an even grid that fills the panel's width, with the name
//! search and, when there is more than one kind of output, the kind filter. A click selects an output,
//! Ctrl+click picks the one to compare with, a drag takes the file to the canvas, a right click opens
//! the output's menu.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::sync::Arc;

use super::item::OutputItem;
use super::panel::OutputsPanel;
use super::route::Group;
use super::ui::tag;
use crate::icons::{Icon, icon};
use crate::popup;
use crate::rows;
use crate::theme::{self, StyledExt};
use crate::widgets::message;

/// What a thumbnail drag carries is the file, as if dragged in from the file manager, so the canvas (and an
/// image input row) takes it the same way. This is what follows the pointer.
struct Ghost {
    name: SharedString,
    thumb: Option<Arc<RenderImage>>,
}

impl Render for Ghost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Accent))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Drag)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::UiSmall)
            .children(self.thumb.clone().map(|t| {
                img(t)
                    .size(theme::px_size(tk::Size::ImageThumbnail))
                    .object_fit(ObjectFit::Contain)
            }))
            .child(self.name.clone())
    }
}

/// A clip's length on its thumbnail, `m:ss` to the nearest second: the same rounding as the "5.2 s"
/// under the viewer (5.2 s is 0:05, 5.5 s is 0:06).
fn clip_length(ms: u64) -> String {
    let s = (ms + 500) / 1000;
    format!("{}:{:02}", s / 60, s % 60)
}

/// The small mark on a clip's thumbnail: a play triangle and its length.
fn play_mark(duration_ms: Option<u64>) -> Div {
    let pad = theme::px_space(tk::Space::Xs);
    let length = duration_ms.map(clip_length);
    div()
        .absolute()
        .left(pad)
        .bottom(pad)
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xxs))
        .px(pad)
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::hsla(tk::color(tk::ColorRole::CanvasBlack).with_alpha(0.6)))
        .text_color(theme::color(tk::ColorRole::CanvasWhite))
        .type_role(tk::TypeRole::UiSmall)
        .child(icon(Icon::Play, tk::Size::IconSmall, tk::ColorRole::CanvasWhite))
        .children(length)
}

/// How many columns fit `width` with thumbnails no narrower than `min`.
fn columns(width: f32, min: f32, gap: f32) -> u16 {
    (((width + gap) / (min + gap)).floor() as u16).max(1)
}

impl OutputsPanel {
    /// The search field above the thumbnails (the kind filter is in the panel's menu).
    fn grid_tools(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        rows::search(&self.search_state(window, cx))
    }

    fn thumb(&self, item: &OutputItem, cx: &mut Context<Self>) -> Stateful<Div> {
        let (is_a, is_b) = (self.a == Some(item.id), self.b == Some(item.id));
        let edge = if is_a {
            theme::color(tk::ColorRole::Accent)
        } else if is_b {
            theme::color(tk::ColorRole::Label(3))
        } else {
            gpui_kit::transparent_black()
        };
        let face = match &item.thumb {
            Some(image) => img(image.clone())
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element(),
            None => {
                let glyph = match (item.problem.is_some(), Group::of(item.media())) {
                    (true, _) => Icon::ErrorCircle,
                    (_, Group::Images) => Icon::Image,
                    (_, Group::Video) => Icon::Play,
                    (_, Group::Audio) => Icon::Waveform,
                    (_, Group::Mesh) => Icon::Cube,
                    (_, Group::Other) => Icon::List,
                };
                let extension = item.path.extension();
                div()
                    .size_full()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .type_role(tk::TypeRole::UiSmall)
                    .child(icon(glyph, tk::Size::IconLarge, tk::ColorRole::Muted))
                    .children(extension.map(|e| e.to_string_lossy().to_uppercase()))
                    .into_any_element()
            }
        };
        let pad = theme::px_space(tk::Space::Xs);
        let corner =
            |label: &'static str, fill| div().absolute().top(pad).left(pad).child(tag(label, fill));
        let (id, name) = (item.id, SharedString::from(item.name.clone()));
        let (ghost, tip) = ((name.clone(), item.thumb.clone()), name);
        let file = ExternalPaths(vec![item.path.clone()].into());
        div()
            .id(("output", id as usize))
            .relative()
            .w_full()
            .aspect_square()
            .overflow_hidden()
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .cursor_pointer()
            .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                window.focus(&this.focus, cx);
                this.user_picked = true;
                if e.modifiers().secondary(cx) {
                    this.select_b(id, cx)
                } else {
                    this.select_a(id, cx)
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    popup::open(this.menu(id, cx), e.position, window, cx)
                }),
            )
            .on_drag(file, move |_, _, _, cx| {
                cx.new(|_| Ghost {
                    name: ghost.0.clone(),
                    thumb: ghost.1.clone(),
                })
            })
            .child(face)
            // The selection's edge lies over the picture, so no thumbnail changes size.
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .border(theme::px_size(tk::Size::SelectionEdge))
                    .border_color(edge),
            )
            .when(Group::of(item.media()) == Group::Video, |d| d.child(play_mark(item.duration_ms)))
            .when(is_a && self.b.is_some(), |d| {
                d.child(corner("A", tk::ColorRole::Accent))
            })
            .when(is_b, |d| d.child(corner("B", tk::ColorRole::Label(3))))
    }

    /// The search and the thumbnails, when there is more than the output already shown.
    pub(super) fn grid(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if self.items.len() < 2 {
            return None;
        }
        let tools = self.grid_tools(window, cx);
        let gap = theme::px_space(tk::Space::S);
        let width = self.frame.get().size.width - rows::inset() * 2.0;
        let min = theme::px_size(tk::Size::OutputThumbMin);
        let columns = columns(f32::from(width), f32::from(min), f32::from(gap));
        let thumbs: Vec<_> = self.visible().map(|item| self.thumb(item, cx)).collect();
        let list = if thumbs.is_empty() {
            message(
                Icon::Search,
                "No output matches the search.",
                tk::ColorRole::Muted,
            )
            .into_any_element()
        } else {
            div()
                .id("outputs-grid")
                .size_full()
                .overflow_y_scroll()
                .child(
                    div()
                        .w_full()
                        .grid()
                        .grid_cols(columns)
                        .gap(gap)
                        .px(rows::inset())
                        .pb(rows::inset())
                        .children(thumbs),
                )
                .into_any_element()
        };
        Some(
            div()
                .size_full()
                .flex()
                .flex_col()
                .child(tools)
                .child(div().flex_1().min_h_0().child(list))
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{clip_length, columns};

    /// The thumbnail rounds a clip's length as the facts under the viewer do: 5.2 s is 0:05, not 0:06.
    #[test]
    fn a_clip_length_rounds_to_the_nearest_second() {
        assert_eq!(clip_length(5_200), "0:05");
        assert_eq!(clip_length(5_499), "0:05");
        assert_eq!(clip_length(5_500), "0:06");
        assert_eq!(clip_length(59_600), "1:00");
        assert_eq!(clip_length(125_000), "2:05");
    }

    #[test]
    fn the_columns_fill_the_width_evenly() {
        assert_eq!(columns(276.0, 84.0, 8.0), 3);
        assert_eq!(columns(436.0, 84.0, 8.0), 4);
        assert_eq!(columns(1000.0, 84.0, 8.0), 10);
        assert_eq!(columns(40.0, 84.0, 8.0), 1, "never none");
    }
}
