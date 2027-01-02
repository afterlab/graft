//! The cards of the Start page and the small parts they share.

use gpui_kit::base::ElementExt as _;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::library_art::{ArtKind, CardArt};
use graft_core::templates::own::Own;
use graft_tokens as tk;
use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;

use super::faces::{Face, Outline, drawing};
use super::recent::Recent;
use super::screen::StartScreen;
use super::templates::{Template, display_name, is_shipped};
use super::yours;
use crate::gallery::cover::{Picture, still};
use crate::icons::{Icon, icon};
use crate::models::words;
use crate::popup;
use crate::theme::{self, StyledExt};

/// How many cards no narrower than `least` stand side by side, and how wide each is then.
pub(super) fn columns(width: Pixels, least: f32) -> (usize, Pixels) {
    let (gap, least) = (theme::px_space(tk::Space::L), theme::scaled(least));
    let n = (((width + gap) / (least + gap)).floor() as usize).max(1);
    (n, (width - gap * (n - 1) as f32) / n as f32)
}

/// How many of the last workflows the page shows: whole rows, and at least four of them.
pub(super) fn recent_shown(cols: usize) -> usize {
    4usize.next_multiple_of(cols)
}

pub(super) fn grid(name: &'static str, cols: usize) -> Stateful<Div> {
    div()
        .id(name)
        .role(Role::List)
        .aria_label(name)
        .w_full()
        .grid()
        .grid_cols(cols as u16)
        .gap(theme::px_space(tk::Space::L))
}

/// Words that do something, without a frame.
pub(super) fn link_text(id: impl Into<SharedString>, text: impl Into<SharedString>, ink: tk::ColorRole) -> Stateful<Div> {
    let (id, text): (SharedString, SharedString) = (id.into(), text.into());
    div()
        .id(id.clone())
        .debug_selector(move || id.to_string())
        .role(Role::Button)
        .aria_label(text.clone())
        .tab_index(0)
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xxs))
        .h(theme::px_size(tk::Size::Control))
        .px(theme::px_space(tk::Space::Xs))
        .rounded(theme::px_radius(tk::Radius::Small))
        .border_1()
        .border_color(transparent_black())
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
        .cursor_pointer()
        .text_color(theme::color(ink))
        .hover(|s| s.text_color(theme::color(tk::ColorRole::Foreground)))
        .child(text)
}

/// A title over cards, with a way to more of them.
pub(super) fn heading(text: &'static str, more: Option<Stateful<Div>>) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(theme::px_space(tk::Space::M))
        .child(div().id(text).role(Role::Heading).type_role(tk::TypeRole::Title).child(text))
        .children(more.map(|m| m.child(icon(Icon::CaretRight, tk::Size::IconSmall, tk::ColorRole::AccentHover))))
}

/// "Yesterday, 18:42".
fn when(opened: u64) -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    let now = now.map_or(0, |d| d.as_millis() as u64);
    let said = words::ended(opened * 1000, now, &jiff::tz::TimeZone::system());
    let mut letters = said.chars();
    letters.next().map(|c| c.to_uppercase().chain(letters).collect()).unwrap_or_default()
}

/// The round of a card's corners, inside its line: a card clips to its box, not to its round corners.
pub(super) fn inner_round() -> Pixels {
    theme::px_radius(tk::Radius::Large) - theme::px_size(tk::Size::Hairline)
}

/// The cover of a model, as the Model library shows it.
pub(super) fn art_picture(art: &CardArt, size: Size<Pixels>, corners: Corners<Pixels>) -> Picture<'_> {
    Picture {
        path: Some(&art.cover),
        alt: art.alt.clone().into(),
        icon: Icon::Image,
        mark: (art.kind == ArtKind::Drawn).then_some("Drawn"),
        size,
        corners,
    }
}

impl StartScreen {
    /// The picture at `path`, filling its place; it is read when it comes into view.
    pub(super) fn face(&self, path: &Path, alt: &str, instead: Icon, cx: &mut Context<Self>) -> AnyElement {
        let frame = div()
            .id("face")
            .role(Role::Image)
            .aria_label(SharedString::from(alt.to_owned()))
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(theme::color(tk::ColorRole::Canvas))
            .rounded_t(inner_round());
        match self.faces.get(path) {
            Some(Face::Picture(image)) => frame.child(img(image.clone()).size_full().object_fit(ObjectFit::Cover).rounded_t(inner_round())),
            Some(Face::Drawing(outline)) => frame.child(self.drawn(outline.clone(), instead)),
            Some(Face::Asked) => frame,
            Some(Face::Nothing) => frame.child(self.drawn(Outline::default(), instead)),
            None => {
                let (view, path) = (cx.entity().downgrade(), path.to_path_buf());
                frame.child(
                    canvas(
                        move |bounds, window, cx| {
                            if bounds.intersects(&window.content_mask().bounds) {
                                window.defer(cx, move |_, cx| {
                                    view.update(cx, |this, cx| this.want_face(path, cx)).ok();
                                });
                            }
                        },
                        |_, _, _, _| {},
                    )
                    .size_full(),
                )
            }
        }
        .into_any_element()
    }

    /// The nodes of a workflow, or an icon when there are none.
    fn drawn(&self, outline: Outline, instead: Icon) -> AnyElement {
        if outline.is_empty() {
            let glyph = icon(instead, tk::Size::IconLarge, tk::ColorRole::Faint);
            return div().size_full().flex().items_center().justify_center().child(glyph).into_any_element();
        }
        drawing(outline).into_any_element()
    }

    /// The frame of a card: Tab and the arrows reach it, Enter opens it, and it comes into view.
    fn card(&self, id: String, name: String, cols: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let part = self.follow.part(id.clone(), cx).tab_index(0).tab_stop(true);
        let selector = id.clone();
        div()
            .id(SharedString::from(id))
            .debug_selector(move || selector)
            .role(Role::Button)
            .aria_label(SharedString::from(name))
            .track_focus(&part)
            .relative()
            .min_w_0()
            .flex()
            .flex_col()
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .overflow_hidden()
            .cursor_pointer()
            .hover(|s| s.border_color(theme::color(tk::ColorRole::BorderHover)))
            .focus_visible(|s| {
                let ring = theme::color(tk::ColorRole::Accent);
                s.border_color(ring).shadow(vec![BoxShadow {
                    color: ring.into(),
                    offset: Point::default(),
                    blur_radius: Pixels::ZERO,
                    spread_radius: theme::px_size(tk::Size::FocusRing),
                    inset: false,
                }])
            })
            .on_key_down(move |event, window, cx| {
                let steps = match event.keystroke.key.as_str() {
                    _ if event.keystroke.modifiers.modified() => return,
                    "left" => -1,
                    "right" => 1,
                    "up" => -(cols as i32),
                    "down" => cols as i32,
                    _ => return,
                };
                for _ in 0..steps.abs() {
                    if steps > 0 { window.focus_next(cx) } else { window.focus_prev(cx) }
                }
                cx.stop_propagation();
            })
            .child(self.follow.watch(&part))
    }

    pub(super) fn recent_card(&self, r: &Recent, cols: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let name = display_name(Some(&r.path), &r.title, is_shipped(&r.path));
        let folder = r.path.parent().and_then(Path::file_name).map(|f| f.to_string_lossy().into_owned());
        let about = match folder {
            Some(folder) => format!("{} · {folder}", when(r.opened)),
            None => when(r.opened),
        };
        let shows = r.picture.as_deref().filter(|p| p.is_file()).unwrap_or(&r.path);
        let alt = if shows == r.path { "The nodes of the workflow" } else { "Its last result" };
        let path = r.path.clone();
        self.card(format!("recent {}", r.path.display()), format!("{name}, {about}"), cols, cx)
            .tooltip({
                let path = SharedString::from(r.path.display().to_string());
                move |window, cx| crate::tip::Tooltip::new(path.clone()).build(window, cx)
            })
            .on_click(cx.listener(move |this, _, _, cx| this.open_path(path.clone(), cx)))
            .child(div().h(theme::scaled(tk::start::RECENT_PICTURE)).flex_none().child(self.face(shows, alt, Icon::Workflow, cx)))
            .child(
                div()
                    .p(theme::px_space(tk::Space::M))
                    .flex()
                    .flex_col()
                    .child(div().type_role(tk::TypeRole::Title).truncate().child(name))
                    .child(div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Muted)).truncate().child(about)),
            )
    }

    /// A template of the user's own: its picture, or its nodes; what it is for; and when it was saved.
    pub(super) fn yours_card(&self, t: &Own, (cols, width): (usize, Pixels), cx: &mut Context<Self>) -> Stateful<Div> {
        let (face, alt) = match &t.picture {
            Some(picture) => (picture, "The picture of the template"),
            None => (&t.path, "The nodes of the template"),
        };
        let saved = t.saved.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let saved = when(saved);
        let said = [t.title.as_str(), &t.description, "A template of yours", &saved];
        let said = said.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(". ");
        let height = width * tk::library::COVER_RATIO;
        let (me, at) = (cx.entity(), Rc::new(Cell::new(Point::default())));
        let menu = {
            let (me, own) = (me.clone(), t.clone());
            move |at: Point<Pixels>, window: &mut Window, cx: &mut App| {
                let (page, it) = (me.clone(), own.clone());
                let open = move |_: &mut Window, cx: &mut App| page.update(cx, |this, cx| this.open_yours(&it, cx));
                let yours = me.read(cx).yours.clone();
                popup::open(yours::menu(&yours, &own, open), at, window, cx);
            }
        };
        let (pressed, place, own) = (menu.clone(), at.clone(), t.clone());
        let clicked = t.clone();
        self.card(format!("template {}", t.name()), said, cols, cx)
            .on_click(cx.listener(move |this, _, _, cx| this.open_yours(&clicked, cx)))
            .on_prepaint(move |bounds, _, _| at.set(bounds.center()))
            .on_mouse_down(MouseButton::Right, move |e, window, cx| {
                cx.stop_propagation();
                pressed(e.position, window, cx);
            })
            .on_key_down(move |e, window, cx| {
                let (key, m) = (e.keystroke.key.as_str(), &e.keystroke.modifiers);
                let yours = me.read(cx).yours.clone();
                match key {
                    "menu" => menu(place.get(), window, cx),
                    "f10" if m.shift => menu(place.get(), window, cx),
                    "f2" if !m.modified() => yours::details(&yours, &own, window, cx),
                    "delete" if !m.modified() => yours::ask_trash(&yours, &own.path, &own.title, window, cx),
                    _ => return,
                }
                cx.stop_propagation();
            })
            .child(div().h(height).flex_none().child(self.face(face, alt, Icon::Workflow, cx)))
            .child(
                div()
                    .flex_1()
                    .p(theme::px_space(tk::Space::M))
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(div().type_role(tk::TypeRole::Title).line_clamp(2).text_ellipsis().child(t.title.clone()))
                    .when(!t.description.is_empty(), |d| {
                        d.child(div().text_color(theme::color(tk::ColorRole::Muted)).line_clamp(2).text_ellipsis().child(t.description.clone()))
                    })
                    .child(div().flex_1())
                    .child(div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Muted)).child(saved)),
            )
    }

    /// A template: its cover, or its nodes; what it does; and what is still to download for it.
    pub(super) fn template_card(&self, t: &Template, (cols, width): (usize, Pixels), window: &Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let known = self.library.of(&t.name);
        let about = match known.filter(|k| k.own) {
            Some(k) => k.card.summary.clone(),
            None => t.description.clone(),
        };
        let state = known.map(|k| {
            match (k.card.ready, k.card.downloading) {
                (true, _) => ("Installed".to_owned(), tk::ColorRole::Ok),
                (_, true) => ("Downloading".to_owned(), tk::ColorRole::Muted),
                _ => (format!("{} to download", words::card_size(&k.card, self.python_left(cx))), tk::ColorRole::Muted),
            }
        });
        let art = known.filter(|k| k.own).and_then(|k| self.library.art.get(&k.card.id));
        // As wide as the card inside its lines, in the shape of the covers.
        let place = size(width - theme::px_size(tk::Size::Hairline) * 2.0, width * tk::library::COVER_RATIO);
        let face = match art {
            Some(art) => {
                let round = Corners { top_left: inner_round(), top_right: inner_round(), ..Corners::default() };
                still(art_picture(art, place, round), window, cx)
            }
            None => {
                let outline = self.outlines.get(&t.name).cloned().unwrap_or_default();
                div().h(place.height).child(self.drawn(outline, Icon::Workflow))
            }
        };
        let mut said = format!("{}. {about}", t.title);
        if let Some((state, _)) = &state {
            said = format!("{said}. {state}");
        }
        let name = t.name.clone();
        self.card(format!("template {}", t.name), said, cols, cx)
            .on_click(cx.listener(move |this, _, _, cx| this.open_template(&name, cx)))
            .child(face.flex_none().rounded_t(inner_round()).bg(theme::color(tk::ColorRole::Canvas)))
            .child(
                div()
                    .flex_1()
                    .p(theme::px_space(tk::Space::M))
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(div().type_role(tk::TypeRole::Title).child(t.title.clone()))
                    .child(div().text_color(theme::color(tk::ColorRole::Muted)).line_clamp(2).text_ellipsis().child(about))
                    .child(div().flex_1())
                    .when_some(state, |d, (text, ink)| {
                        d.child(div().type_role(tk::TypeRole::Value).text_color(theme::color(ink)).child(text))
                    }),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::art_picture;
    use graft_core::library_art::{ArtKind, library_art};
    use gpui_kit::{Corners, px, size};

    /// The same picture says the same here and in the Model library.
    #[test]
    fn a_drawn_cover_is_marked() {
        let all = library_art();
        for art in all.values() {
            let shown = art_picture(art, size(px(250.0), px(100.0)), Corners::default());
            assert_eq!(shown.mark.is_some(), art.kind == ArtKind::Drawn, "{}", art.title);
        }
        assert!(all.values().any(|a| a.kind == ArtKind::Drawn));
    }
}
