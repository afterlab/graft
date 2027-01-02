//! The thumbnails under the selected output: an even grid that fills the panel's width, with the name
//! search and, when there is more than one kind of output, the kind filter. A click selects an output,
//! a double click opens it in its own app, Ctrl+click picks the one to compare with or more, Shift+click a range, a drag takes the file to the
//! canvas, a right click opens the output's menu. Only the rows on screen are built, so thousands of outputs scroll
//! like ten.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use gpui_kit::component::{h_virtual_list, v_virtual_list};
use graft_core::{MarkFilter, OutputMark};
use std::{collections::HashSet, rc::Rc, sync::Arc};

use super::arrange::{Grouping, Member, Row};
use super::item::{ItemId, OutputItem, Thumb};
use super::panel::OutputsPanel;
use super::route::Group;
use super::ui::{icon_text_button, tag, text_button};
use crate::chrome::icon_button;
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

/// The small mark on the thumbnail of a clip or a sound: what it is, and its length.
fn play_mark(glyph: Icon, duration_ms: Option<u64>) -> Div {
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
        .child(icon(glyph, tk::Size::IconSmall, tk::ColorRole::CanvasWhite))
        .children(length)
}

/// A rejected output among the others: still to be seen, but behind them.
const REJECTED: f32 = 0.45;

/// The check of a kept output and the cross of a rejected one: a shape and a colour.
fn mark_badge(mark: OutputMark) -> Div {
    let (glyph, fill) = match mark {
        OutputMark::Keep => (Icon::Check, tk::ColorRole::Ok),
        OutputMark::Reject => (Icon::Close, tk::ColorRole::Error),
    };
    div()
        .flex()
        .items_center()
        .justify_center()
        .size(theme::px_size(tk::Size::Icon))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::color(fill))
        .child(icon(glyph, tk::Size::IconSmall, tk::ColorRole::OnAccent))
}

/// The picture of an output on its tile, or what kind of file it is.
pub(super) fn face(item: &OutputItem) -> AnyElement {
    match &item.thumb {
        // The whole picture, whatever its shape: a wide one is told from a square one.
        Thumb::Ready(image) => img(image.clone()).size_full().object_fit(ObjectFit::Contain).into_any_element(),
        Thumb::Unseen | Thumb::Asked if item.problem.is_none() => div().into_any_element(),
        _ => {
            let glyph = match (item.problem.is_some(), Group::of(item.media())) {
                (true, _) => Icon::ErrorCircle,
                (_, Group::Images) => Icon::Image,
                (_, Group::Video) => Icon::Play,
                (_, Group::Audio) => Icon::Waveform,
                (_, Group::Mesh) => Icon::Mesh,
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
    }
}

/// How many columns fit `width` with thumbnails no narrower than `min`.
fn columns(width: f32, min: f32, gap: f32) -> usize {
    (((width + gap) / (min + gap)).floor() as usize).max(1)
}

impl OutputsPanel {
    /// The search field above the thumbnails, and what the list shows.
    fn grid_tools(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let lit = self.filter.is_some() || self.mark_filter.is_some() || self.grouping != Grouping::None;
        let filter = self
            .button(icon_button("outputs-filter", Icon::Filter, lit, true))
            .aria_label("Filter and Group")
            .tooltip(|window, cx| popup::tooltip("Filter and Group", window, cx))
            .on_click(cx.listener(|this, e: &ClickEvent, window, cx| popup::open(this.filter_menu(cx), e.position(), window, cx)));
        div()
            .flex_none()
            .w_full()
            .flex()
            .items_center()
            .pr(theme::px_space(tk::Space::S))
            .child(rows::search(&self.search_state(window, cx)).flex_1().w_auto().min_w_0().pr(theme::px_space(tk::Space::Xs)))
            .child(filter)
    }

    /// All, kept, rejected and to go, once something is marked; and what to do with the rejected ones.
    fn mark_tabs(&self, cx: &mut Context<Self>) -> Option<Div> {
        let tally = self.tally();
        if tally.marked() == 0 && self.mark_filter.is_none() {
            return None;
        }
        let tab = |id: &'static str, glyph: Option<Icon>, label: String, said: String, pick: Option<MarkFilter>, cx: &mut Context<Self>| {
            let on = self.mark_filter == pick;
            let ink = if on { tk::ColorRole::Foreground } else { tk::ColorRole::Muted };
            let tip = SharedString::from(said.clone());
            self.button(text_button(id, label, on, true))
                .children(glyph.map(|g| icon(g, tk::Size::IconSmall, ink)))
                .flex_row_reverse()
                .role(Role::Tab)
                .aria_label(said)
                .aria_selected(on)
                .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.show_marked(pick, cx)))
        };
        let (all, kept, rejected, left) = (tally.all(), tally.kept, tally.rejected, tally.unmarked);
        let tabs = div()
            .id("mark-tabs")
            .role(Role::TabList)
            .aria_label("Outputs by mark")
            .flex()
            .flex_wrap()
            .px(rows::inset())
            .pb(theme::px_space(tk::Space::Xs))
            .child(tab("mark-all", None, format!("All {all}"), format!("All, {all}"), None, cx))
            .child(tab("mark-kept", Some(Icon::Check), kept.to_string(), format!("Kept, {kept}"), Some(MarkFilter::Keep), cx))
            .child(tab("mark-rejected", Some(Icon::Close), rejected.to_string(), format!("Rejected, {rejected}"), Some(MarkFilter::Reject), cx))
            .child(tab("mark-left", None, format!("To go {left}"), format!("To go, {left}"), Some(MarkFilter::Unmarked), cx));
        let clear = (self.mark_filter == Some(MarkFilter::Reject) && rejected > 0 && self.chosen.is_empty()).then(|| {
            let label = format!("Move {rejected} rejected to the trash\u{2026}");
            div().flex().px(rows::inset()).pb(theme::px_space(tk::Space::Xs)).child(
                self.button(icon_text_button("trash-rejected", Icon::Trash, label, true))
                    .text_color(theme::color(tk::ColorRole::Error))
                    .on_click(cx.listener(|this, _: &ClickEvent, window, cx| this.ask_delete_rejected(window, cx))),
            )
        });
        Some(div().flex_none().w_full().child(tabs).children(clear))
    }

    /// What can be done with the chosen outputs, under the thumbnails.
    fn choice_bar(&self, cx: &mut Context<Self>) -> Option<Div> {
        let n = self.chosen.len();
        if n == 0 {
            return None;
        }
        let act = |id: &'static str, glyph: Icon, said: &'static str| {
            self.button(icon_button(id, glyph, false, true)).aria_label(said).tooltip(move |window, cx| popup::tooltip(said, window, cx))
        };
        Some(
            div()
                .debug_selector(|| "choice-bar".into())
                .flex_none()
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .px(rows::inset())
                .py(theme::px_space(tk::Space::Xs))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .child(div().flex_none().whitespace_nowrap().child(format!("{n} selected")))
                .child(div().flex_1())
                .child(act("choice-keep", Icon::Check, "Keep (K)").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mark(Some(OutputMark::Keep), cx))))
                .child(act("choice-reject", Icon::Close, "Reject (X)").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mark(Some(OutputMark::Reject), cx))))
                .child(act("choice-delete", Icon::Trash, "Delete (Del)").on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                    let ids = this.targets();
                    this.ask_delete_many(ids, window, cx)
                })))
                .child(
                    act("choice-more", Icon::MoreVertical, "Copy, move and more")
                        .on_click(cx.listener(|this, e: &ClickEvent, window, cx| popup::open(this.menu_of_many(cx), e.position(), window, cx))),
                )
                .child(self.button(text_button("choice-none", "Deselect", false, true)).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.choose_none(cx)))),
        )
    }

    /// The heading of a group: a press chooses all of it.
    fn group_heading(&self, title: &str, members: &[Member], cx: &mut Context<Self>) -> Stateful<Div> {
        let ids: HashSet<ItemId> = members.iter().map(|(_, id)| *id).collect();
        let first = members.first().map_or(0, |(_, id)| *id);
        let said = format!("{title}, {} outputs, select them", members.len());
        rows::heading(SharedString::from(title.to_owned()))
            .id(("outputs-group", first as usize))
            .debug_selector(move || format!("outputs-group-{first}"))
            .role(Role::Button)
            .aria_label(said)
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            .child(div().flex_1())
            .child(rows::note(members.len().to_string()))
            .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                window.focus(&this.focus, cx);
                this.choose_these(ids.clone(), cx)
            }))
    }

    /// The thumbnail of `item`, a square of `side`.
    fn thumb(&self, item: &OutputItem, side: Pixels, cx: &mut Context<Self>) -> Stateful<Div> {
        let (is_a, is_b) = (self.a == Some(item.id), self.b == Some(item.id));
        let menu = self.menu_for.is_some_and(|(id, menu)| id == item.id && popup::current(cx) == Some(menu));
        let chosen = self.chosen.contains(&item.id);
        let edge = if menu {
            theme::color(tk::ColorRole::Foreground)
        } else if is_a || chosen {
            theme::color(tk::ColorRole::Accent)
        } else if is_b {
            theme::color(tk::ColorRole::Label(3))
        } else {
            gpui_kit::transparent_black()
        };
        let pad = theme::px_space(tk::Space::Xs);
        let corner =
            |label: &'static str, fill| div().absolute().top(pad).left(pad).child(tag(label, fill));
        let (id, name) = (item.id, SharedString::from(item.name.clone()));
        let said = match item.mark {
            Some(OutputMark::Keep) => format!("{name}, kept"),
            Some(OutputMark::Reject) => format!("{name}, rejected"),
            None => name.to_string(),
        };
        // Among the others it steps back; to be judged before it is deleted it shows as it is.
        let dim = item.mark == Some(OutputMark::Reject) && self.mark_filter != Some(MarkFilter::Reject);
        let media = match Group::of(item.media()) {
            Group::Video => Some(Icon::Play),
            Group::Audio => Some(Icon::Waveform),
            _ => None,
        };
        let (ghost, tip) = ((name.clone(), item.thumb.image().cloned()), name);
        // Dragging one of the chosen takes them all along. Their files are listed when one is pressed ([`Self::grab`]), and a
        // drag can begin once the tile is drawn again with them: a draw costs no list of all of them.
        let files = match &self.grabbed {
            _ if !chosen => Some(ExternalPaths(vec![item.path.clone()].into())),
            Some((of, files)) if *of == id && !cx.has_active_drag() => Some(files.clone()),
            _ => None,
        };
        let let_go = |this: &mut Self, _: &MouseUpEvent, _: &mut Window, _: &mut Context<Self>| this.grabbed = None;
        div()
            .id(("output", id as usize))
            .relative()
            .role(Role::ListBoxOption)
            .aria_label(said)
            .aria_selected(is_a || is_b || chosen)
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
                if e.modifiers().shift {
                    this.choose_to(id, cx)
                } else if e.modifiers().secondary(cx) {
                    this.toggle(id, cx)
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
            .when(chosen, |d| {
                d.on_mouse_down(MouseButton::Left, cx.listener(move |this, _: &MouseDownEvent, _, cx| this.grab(id, cx)))
                    .on_mouse_up(MouseButton::Left, cx.listener(let_go))
                    .on_mouse_up_out(MouseButton::Left, cx.listener(let_go))
            })
            .when_some(files, |d, files| {
                d.on_drag(files, move |_, _, _, cx| {
                    cx.new(|_| Ghost {
                        name: ghost.0.clone(),
                        thumb: ghost.1.clone(),
                    })
                })
            })
            .child(div().size_full().when(dim, |d| d.opacity(REJECTED)).child(face(item)))
            // The one in the view keeps its colours.
            .when(chosen && !is_a, |d| d.child(div().absolute().inset_0().bg(theme::hsla(tk::selection_wash()))))
            // The selection's edge lies over the picture, so no thumbnail changes size.
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .border(theme::px_size(tk::Size::SelectionEdge))
                    .border_color(edge),
            )
            .children(media.filter(|_| item.thumb.image().is_some() || item.duration_ms.is_some()).map(|glyph| play_mark(glyph, item.duration_ms)))
            .children(item.mark.map(|mark| div().absolute().right(pad).bottom(pad).child(mark_badge(mark))))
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
        let shelf = self.shelf();
        let list = if shelf.order.is_empty() {
            let why = match self.mark_filter {
                Some(MarkFilter::Unmarked) if self.query.is_empty() => "Every output has a mark.",
                Some(_) if self.query.is_empty() => "No output has this mark.",
                _ => "No output matches the search.",
            };
            message(Icon::Search, why, tk::ColorRole::Muted).into_any_element()
        } else {
            let height = |row: &Row| if matches!(row, Row::Head { .. }) { rows::height() } else { side + gap };
            let sizes: Vec<Size<Pixels>> = shelf.rows.iter().map(|row| size(area.width, height(row))).collect();
            v_virtual_list(cx.entity(), "outputs-grid", Rc::new(sizes), move |this, range, _, cx| {
                let seen = &shelf.rows[range.start.min(shelf.rows.len())..range.end.min(shelf.rows.len())];
                let tiles = || seen.iter().filter_map(|r| if let Row::Tiles(t) = r { Some(t) } else { None });
                this.want_thumbs(tiles().flat_map(|t| shelf.order[t.clone()].iter().map(|(at, _)| *at)), cx);
                this.grid_shape.1 = tiles().count().saturating_sub(1).max(1);
                seen.iter()
                    .map(|row| match row {
                        Row::Head { title, members } => this.group_heading(title, &shelf.order[members.clone()], cx).into_any_element(),
                        Row::Tiles(tiles) => {
                            let thumbs: Vec<_> = shelf.order[tiles.clone()].iter().filter_map(|(at, _)| this.items.get(*at)).map(|item| this.thumb(item, side, cx)).collect();
                            div().flex().gap(gap).px(rows::inset()).pb(gap).children(thumbs).into_any_element()
                        }
                    })
                    .collect()
            })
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
                .children(self.mark_tabs(cx))
                .child(
                    div()
                        .id("outputs-list")
                        .role(Role::ListBox)
                        .aria_label("Outputs")
                        .flex_1()
                        .min_h_0()
                        .border_1()
                        .border_color(ring)
                        .child(list),
                )
                .children(self.choice_bar(cx))
                .into_any_element(),
        )
    }

    /// All outputs of the list in one row, the shown one in the middle: the way through them under the full view.
    pub(super) fn strip(&mut self, cx: &mut Context<Self>) -> Option<Div> {
        let order = self.shelf().order;
        if order.len() < 2 {
            return None;
        }
        self.begin_paint();
        let (side, gap) = (theme::px_size(tk::Size::OutputStrip), theme::px_space(tk::Space::Xs));
        let sizes = Rc::new(vec![size(side + gap, side); order.len()]);
        let list = h_virtual_list(cx.entity(), "outputs-strip", sizes, move |this, range, _, cx| {
            let seen = &order[range.start.min(order.len())..range.end.min(order.len())];
            this.want_thumbs(seen.iter().map(|(at, _)| *at), cx);
            let tiles = seen.iter().filter_map(|(at, _)| this.items.get(*at));
            tiles.map(|item| div().flex_none().pr(gap).child(this.thumb(item, side, cx))).collect()
        })
        .track_scroll(&self.strip_scroll);
        Some(div().w_full().flex_none().px(theme::px_space(tk::Space::S)).child(div().id("outputs-strip-list").role(Role::ListBox).aria_label("Outputs").w_full().h(side).child(list)))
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
