//! The thumbnails under the selected output: an even grid that fills the panel's width, with the name
//! search and, when there is more than one kind of output, the kind filter. A click selects an output,
//! a double click opens it in its own app, Ctrl+click picks the one to compare with, a drag takes the file to the
//! canvas, a right click opens the output's menu. Only the rows on screen are built, so thousands of outputs scroll
//! like ten.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::sync::Arc;

use super::item::{OutputItem, Thumb};
use super::panel::OutputsPanel;
use super::route::Group;
use super::ui::tag;
use crate::icons::{Icon, icon};
use crate::opener;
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
fn columns(width: f32, min: f32, gap: f32) -> usize {
    (((width + gap) / (min + gap)).floor() as usize).max(1)
}

impl OutputsPanel {
    /// The search field above the thumbnails (the kind filter is in the panel's menu).
    fn grid_tools(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        rows::search(&self.search_state(window, cx))
    }

    /// The thumbnail of `item`, a square of `side`.
    fn thumb(&self, item: &OutputItem, side: Pixels, cx: &mut Context<Self>) -> Stateful<Div> {
        let (is_a, is_b) = (self.a == Some(item.id), self.b == Some(item.id));
        let menu = self.menu_for.is_some_and(|(id, menu)| id == item.id && popup::current(cx) == Some(menu));
        let edge = if menu {
            theme::color(tk::ColorRole::Foreground)
        } else if is_a {
            theme::color(tk::ColorRole::Accent)
        } else if is_b {
            theme::color(tk::ColorRole::Label(3))
        } else {
            gpui_kit::transparent_black()
        };
        let face = match &item.thumb {
            // The whole picture, whatever its shape: a wide one is told from a square one.
            Thumb::Ready(image) => img(image.clone())
                .size_full()
                .object_fit(ObjectFit::Contain)
                .into_any_element(),
            Thumb::Unseen | Thumb::Asked if item.problem.is_none() => div().into_any_element(),
            _ => {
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
        let (ghost, tip) = ((name.clone(), item.thumb.image().cloned()), name);
        let file = ExternalPaths(vec![item.path.clone()].into());
        div()
            .id(("output", id as usize))
            .relative()
            .debug_selector(move || format!("output-{id}"))
            .flex_none()
            .size(side)
            .overflow_hidden()
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .cursor_pointer()
            .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                window.focus(&this.focus, cx);
                if opener::double(e) {
                    return this.open_external(id, cx);
                }
                // The press after it belongs to the double click, not to a new choice.
                if e.click_count() > 1 && !e.modifiers().modified() {
                    return;
                }
                if e.modifiers().secondary(cx) {
                    this.select_b(id, cx)
                } else {
                    this.select_a(id, cx)
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    popup::open(this.menu(id, cx), e.position, window, cx);
                    this.menu_for = popup::current(cx).map(|menu| (id, menu));
                    cx.notify();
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
            // A mask is painted on it and not saved.
            .when(self.masks.get(&item.path).is_some_and(|m| m.unsaved()), |d| {
                d.child(div().absolute().top(pad).right(pad).child(tag("Mask", tk::ColorRole::Accent)))
            })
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
        let area = self.frame.get().size;
        let width = f32::from(area.width - (rows::inset() + theme::px_size(tk::Size::Hairline)) * 2.0);
        let min = f32::from(theme::px_size(tk::Size::OutputThumbMin));
        let columns = columns(width, min, f32::from(gap));
        let side = px(((width - f32::from(gap) * (columns - 1) as f32) / columns as f32).floor().max(1.0));
        self.grid_shape.0 = columns;
        self.begin_paint();
        let shown: Vec<usize> = self.visible().map(|(at, _)| at).collect();
        let list = if shown.is_empty() {
            message(
                Icon::Search,
                "No output matches the search.",
                tk::ColorRole::Muted,
            )
            .into_any_element()
        } else {
            let rows = shown.len().div_ceil(columns);
            uniform_list(
                "outputs-grid",
                rows,
                cx.processor(move |this, range: std::ops::Range<usize>, _, cx| {
                    let places = shown.iter().copied().skip(range.start * columns).take(range.len() * columns);
                    this.want_thumbs(places.clone(), cx);
                    this.grid_shape.1 = range.len().saturating_sub(1).max(1);
                    let thumbs: Vec<_> = places.filter_map(|at| this.items.get(at)).map(|item| this.thumb(item, side, cx)).collect();
                    let mut thumbs = thumbs.into_iter();
                    range
                        .map(|_| div().flex().gap(gap).px(rows::inset()).pb(gap).children(thumbs.by_ref().take(columns).collect::<Vec<_>>()))
                        .collect()
                }),
            )
            .size_full()
            .track_scroll(&self.grid_scroll)
            .into_any_element()
        };
        // The keys are on the thumbnails: a ring says so when the Tab key brought them there.
        let ring = self.focus.is_focused(window) && window.last_input_was_keyboard();
        let ring = theme::color(if ring { tk::ColorRole::Accent } else { tk::ColorRole::Surface });
        Some(
            div()
                .size_full()
                .flex()
                .flex_col()
                .child(tools)
                .child(div().flex_1().min_h_0().border_1().border_color(ring).child(list))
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
