//! An asset in the grid: its picture with a tick, Use and more, its @name, what it is and its tags.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use graft_types::{AssetFile, AssetSummary, FileKind};
use std::sync::Arc;

use super::tab::AssetsView;
use super::thumbs::{self, Seen, Small};
use super::{AssetDrag, tag, words};
use crate::chrome::icon_button;
use crate::gallery::stage::Places;
use crate::icons::{Icon, icon};
use crate::models::controls::{small, tab_stop};
use crate::models::loader::DragGhost;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button};

/// The file a card shows: the first picture, else the first file.
pub(super) fn shown(a: &AssetSummary) -> Option<&AssetFile> {
    let picture = |f: &&AssetFile| f.kind == FileKind::Picture;
    a.files.iter().find(picture).or(a.files.first())
}

/// How high the picture of a card of this width is.
pub(super) fn picture_high(width: Pixels) -> Pixels {
    width * tk::assets::PICTURE_RATIO
}

/// The dark plate under a sign on a picture.
pub(super) fn plate() -> Hsla {
    theme::color(tk::ColorRole::Surface).opacity(tk::library::MARK_INK)
}

/// The picture of an asset, `width` wide, its upper corners round.
pub(super) fn picture(
    a: &AssetSummary,
    seen: Option<&Arc<Seen>>,
    width: Pixels,
    places: Option<&Places>,
    window: &Window,
    cx: &mut App,
) -> Div {
    let file = shown(a);
    let radius = theme::px_radius(tk::Radius::Large) - theme::px_size(tk::Size::Hairline);
    let corners = Corners {
        top_left: radius,
        top_right: radius,
        ..Corners::default()
    };
    let kind = file.map_or(FileKind::Other, |f| f.kind);
    let none = Small::None;
    let small = match file {
        Some(_) => seen.map(|s| &s.small),
        None => Some(&none),
    };
    let place = size(width, picture_high(width));
    let face = thumbs::face(small, kind, place, corners, true, window, cx);
    let id: SharedString = a.id.as_str().to_owned().into();
    // The words of a text start beside the tick, so that it covers none.
    let beside = tk::Space::S;
    let ticks = theme::px_space(beside) * 2.0 + theme::px_size(tk::Size::Control);
    let words = places.is_some() && matches!(small, Some(Small::Text(..)));
    face.relative()
        .when(words, |d| d.pl(ticks))
        // In the tab the sign is a button.
        .children(
            (places.is_none() && kind == FileKind::Video).then(|| play_plate(Icon::PlayFilled)),
        )
        .children(places.map(|places| places.mark(id.clone(), corners)))
        .children(match (places, small) {
            (Some(places), Some(Small::Wave(peaks))) => Some(
                div()
                    .absolute()
                    .inset_0()
                    .px(theme::px_space(tk::Space::M))
                    .py(theme::px_space(tk::Space::S))
                    .child(
                        div()
                            .relative()
                            .size_full()
                            .child(places.mark_wave(&id, peaks.clone())),
                    ),
            ),
            _ => None,
        })
}

/// The round play sign in the middle of a film or a sound.
pub(super) fn play_plate(glyph: Icon) -> Div {
    let side = theme::scaled(tk::assets::PLAY);
    div()
        .absolute()
        .left(relative(0.5))
        .top(relative(0.5))
        .ml(-side / 2.0)
        .mt(-side / 2.0)
        .size(side)
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Full))
        .border_1()
        .border_color(transparent_black())
        .bg(theme::color(tk::ColorRole::CanvasBlack).opacity(tk::library::SHADE))
        .child(icon(glyph, tk::Size::IconLarge, tk::ColorRole::CanvasWhite))
}

/// The words under it.
pub(super) fn about(a: &AssetSummary, right: String) -> Div {
    let tags = a
        .tags
        .iter()
        .take(2)
        .map(|t| tag(t.clone()).flex_shrink(1.0));
    div()
        .flex()
        .flex_col()
        .px(theme::px_space(tk::Space::M))
        .pt(theme::px_space(tk::Space::PanelHeader))
        .pb(theme::px_space(tk::Space::M))
        .child(
            div()
                .truncate()
                .type_role(tk::TypeRole::Title)
                .child(format!("@{}", a.name)),
        )
        .child(
            div()
                .flex()
                .justify_between()
                .gap(theme::px_space(tk::Space::S))
                .pt(theme::px_space(tk::Space::Xxs))
                .child(small(words::kind(a.kind), tk::ColorRole::Muted))
                .child(small(right, tk::ColorRole::Muted).flex_none()),
        )
        .child(
            div()
                .flex()
                .gap(theme::px_space(tk::Space::Xs))
                .mt(theme::px_space(tk::Space::S))
                .h(theme::scaled(tk::assets::TAG_ROW))
                .overflow_hidden()
                .children(tags),
        )
}

/// The frame of a card. `ringed`: the keyboard is on it.
pub(super) fn frame(width: Pixels, ringed: bool, on: bool) -> Div {
    let ring = theme::color(tk::ColorRole::Accent);
    let edge = match on || ringed {
        true => tk::ColorRole::Accent,
        false => tk::ColorRole::Border,
    };
    div()
        .w(width)
        .flex_none()
        .flex()
        .flex_col()
        .rounded(theme::px_radius(tk::Radius::Large))
        .border_1()
        .border_color(theme::color(edge))
        .bg(theme::color(tk::ColorRole::Surface))
        .when(ringed, |d| {
            d.shadow(vec![BoxShadow {
                color: ring,
                offset: point(Pixels::ZERO, Pixels::ZERO),
                blur_radius: Pixels::ZERO,
                spread_radius: theme::scaled(tk::assets::RING),
                inset: false,
            }])
        })
}

/// A dark line inside the ring, so that it is seen on a picture of any colour.
pub(super) fn inner_line() -> Div {
    let radius = theme::px_radius(tk::Radius::Large) - theme::px_size(tk::Size::Hairline);
    div()
        .absolute()
        .inset_0()
        .rounded_t(radius)
        .border_1()
        .border_color(theme::color(tk::ColorRole::CanvasBlack))
}

/// A box that is ticked or not.
pub(super) fn tick_box(on: bool) -> Div {
    let (fill, edge) = match on {
        true => (tk::ColorRole::Accent, tk::ColorRole::Accent),
        false => (tk::ColorRole::Surface, tk::ColorRole::Muted),
    };
    div()
        .size(theme::px_size(tk::Size::Icon))
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Small))
        .border_1()
        .border_color(theme::color(edge))
        .bg(theme::color(fill))
        .when(on, |d| {
            d.child(icon(
                Icon::Check,
                tk::Size::IconSmall,
                tk::ColorRole::OnAccent,
            ))
        })
}

impl AssetsView {
    /// The tick, Use and more on the picture of a card. `seen`: they are there; else they come with the pointer.
    pub(super) fn controls(
        &self,
        a: &Arc<AssetSummary>,
        seen: bool,
        cx: &mut Context<Self>,
    ) -> [Stateful<Div>; 2] {
        let id: SharedString = a.id.as_str().to_owned().into();
        let cursor = self.grid.is_cursor(&id);
        let ticked = self.ticks.has(&a.id);
        let group = SharedString::from(format!("asset-{id}"));
        let inset = theme::px_space(tk::Space::S);
        let deleted = a.deleted.is_some();
        let tick = {
            let asset = a.id.clone();
            div()
                .id(SharedString::from(format!("tick-{id}")))
                .debug_selector({
                    let id = id.clone();
                    move || format!("tick-{id}")
                })
                .role(Role::CheckBox)
                .aria_label(format!("Select @{}", a.name))
                .aria_toggled(if ticked {
                    Toggled::True
                } else {
                    Toggled::False
                })
                .absolute()
                .left(inset)
                .top(inset)
                .size(theme::px_size(tk::Size::Control))
                .flex()
                .items_center()
                .justify_center()
                .rounded(theme::px_radius(tk::Radius::Medium))
                .bg(plate())
                .cursor_pointer()
                .when(!ticked && !seen && self.ticks.is_empty(), |d| {
                    d.invisible().group_hover(group.clone(), |s| s.visible())
                })
                .child(tick_box(ticked))
                .on_click(cx.listener(move |this, e: &ClickEvent, _, cx| {
                    cx.stop_propagation();
                    this.tick(&asset, e.modifiers().shift, cx);
                }))
        };
        let use_label = if deleted { "Restore" } else { "Use" };
        let use_button = {
            let asset = a.clone();
            button(
                SharedString::from(format!("use-{id}")),
                use_label,
                ButtonKind::Primary,
                true,
            )
            .aria_label(format!("{use_label} @{}", a.name))
            .tab_stop(cursor)
            .on_click(cx.listener(move |this, _, window, cx| {
                cx.stop_propagation();
                match asset.deleted.is_some() {
                    true => this.restore(vec![asset.id.clone()], cx),
                    false => super::use_in_workflow(asset.id.clone(), window, cx),
                }
            }))
        };
        let more = {
            let asset = a.id.clone();
            tab_stop(icon_button(
                SharedString::from(format!("more-{id}")),
                Icon::More,
                false,
                true,
            ))
            .tab_stop(cursor)
            .aria_label(format!("More for @{}", a.name))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .bg(theme::color(tk::ColorRole::Field))
            .border_color(theme::color(tk::ColorRole::Divider))
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                cx.stop_propagation();
                this.menu(&asset, e.position(), window, cx);
            }))
        };
        let over = div()
            .id(SharedString::from(format!("over-{id}")))
            .absolute()
            .right(inset)
            .bottom(inset)
            .flex()
            .gap(theme::px_space(tk::Space::Gutter))
            .when(!seen, |d| {
                d.invisible().group_hover(group.clone(), |s| s.visible())
            })
            .child(use_button)
            .child(more);
        [tick, over]
    }

    /// What stands at the right of a card.
    fn right(&self, a: &AssetSummary, seen: Option<&Arc<Seen>>) -> String {
        if let Some(at) = a.deleted.as_deref() {
            let keeps = graft_assets::DELETED_DAYS;
            return match words::days_left(at, jiff::Timestamp::now(), keeps) {
                0 => "goes today".to_owned(),
                1 => "1 day left".to_owned(),
                n => format!("{n} days left"),
            };
        }
        let text = shown(a).is_some_and(|f| f.kind == FileKind::Text);
        let count = seen.filter(|_| text).and_then(|s| match &s.small {
            Small::Text(_, n) => Some(*n),
            _ => None,
        });
        words::amount(a, count)
    }

    pub(super) fn card(
        &mut self,
        a: &Arc<AssetSummary>,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let id: SharedString = a.id.as_str().to_owned().into();
        let handle = self.grid.handle(&id, cx);
        let cursor = self.grid.is_cursor(&id);
        let ticked = self.ticks.has(&a.id);
        let keyboard = window.last_input_was_keyboard();
        let ringed = keyboard && handle.is_focused(window);
        // Its buttons are there while the keyboard is on it or on one of them.
        let lit = keyboard && cursor && handle.contains_focused(window, cx);
        let line = theme::px_size(tk::Size::Hairline);
        let inner = width - line * 2.0;
        let [tick, over] = self.controls(a, lit, cx);
        let seen = shown(a).and_then(|f| thumbs::seen(&a.id, f, window, cx));
        let deleted = a.deleted.is_some();
        let group = SharedString::from(format!("asset-{id}"));
        let kind = shown(a).map(|f| f.kind);
        let path = seen.as_ref().and_then(|s| s.path.clone());

        let plays = self.stage.read(cx).plays(&id, cx);
        // A film says that it is one; a sound shows its button when one comes to it, or while it plays.
        let play = match (kind, path.clone()) {
            (Some(FileKind::Video), path) => {
                Some(self.play_sign(a, &id, true, false, path).into_any_element())
            }
            (Some(FileKind::Sound), Some(path)) => {
                let sign = self.play_sign(a, &id, lit || plays, plays, Some(path));
                let sign = sign.when(!lit && !plays, |d| {
                    d.invisible().group_hover(group.clone(), |s| s.visible())
                });
                Some(sign.into_any_element())
            }
            _ => None,
        };
        let places = self.places.clone();
        let face = picture(a, seen.as_ref(), inner, Some(&places), window, cx)
            .when(deleted, |d| d.opacity(tk::DIM_OPACITY));
        let seen_as = |f: &&AssetFile| matches!(f.kind, FileKind::Picture | FileKind::Video);
        let alt = shown(a).filter(seen_as).map(|f| words::alt(f, None));
        let film = path.filter(|_| kind == Some(FileKind::Video));
        let (stage, of) = (self.stage.clone(), id.clone());
        let (open, press, right) = (a.clone(), a.id.clone(), a.id.clone());
        let selector = id.clone();
        frame(width, ringed, ticked)
            .id(SharedString::from(format!("asset-card-{id}")))
            .debug_selector(move || format!("asset-{selector}"))
            .group(group)
            .role(Role::Cell)
            .aria_label(words::spoken(a, None, ticked))
            .aria_selected(ticked)
            .aria_description("Enter opens it, Space selects it, the menu key shows more")
            .track_focus(&handle)
            .cursor_pointer()
            .when(!ringed && !ticked, |d| {
                d.hover(|s| s.border_color(theme::color(tk::ColorRole::BorderHover)))
            })
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                let keys = e.modifiers();
                this.grid.touch(&open.id.as_str().to_owned().into());
                // Space on a card selects it; Enter and the mouse open it.
                if let ClickEvent::Keyboard(k) = e
                    && k.button == KeyboardButton::Space
                {
                    return this.tick(&open.id, window.modifiers().shift, cx);
                }
                if keys.shift || keys.secondary(cx) {
                    return this.tick(&open.id, keys.shift, cx);
                }
                this.go(super::Place::Asset(open.id.clone(), None), window, cx);
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    cx.stop_propagation();
                    this.menu(&right, e.position, window, cx);
                }),
            )
            .on_key_down(cx.listener(move |this, e: &KeyDownEvent, window, cx| {
                this.card_key(&press, e, window, cx)
            }))
            .when(!deleted, |d| {
                let label = format!("@{}", a.name);
                d.on_drag(AssetDrag(a.clone()), move |_, held, _, cx| {
                    cx.new(|_| DragGhost {
                        held,
                        label: label.clone(),
                    })
                })
            })
            .when_some(film, |d, film| {
                d.on_hover(move |over, window, cx| {
                    let scale = window.scale_factor();
                    stage.update(cx, |stage, cx| match over {
                        true => stage.enter(of.clone(), &film, scale, cx),
                        false => stage.leave(&of, cx),
                    });
                })
            })
            .child(
                face.when_some(alt, |d, alt| {
                    d.child(
                        div()
                            .id("picture")
                            .role(Role::Image)
                            .aria_label(alt)
                            .absolute()
                            .inset_0(),
                    )
                })
                .children(play)
                .when(ringed, |d| d.child(inner_line()))
                .child(tick)
                .child(over),
            )
            .child(about(a, self.right(a, seen.as_ref())))
    }

    /// The round sign on a film, or on a sound: a press plays it.
    fn play_sign(
        &self,
        a: &AssetSummary,
        id: &SharedString,
        tab: bool,
        plays: bool,
        path: Option<std::path::PathBuf>,
    ) -> Stateful<Div> {
        let video = shown(a).is_some_and(|f| f.kind == FileKind::Video);
        let (stage, of) = (self.stage.clone(), id.clone());
        let glyph = if plays {
            Icon::PauseFilled
        } else {
            Icon::PlayFilled
        };
        let verb = if plays { "Pause" } else { "Play" };
        let cursor = self.grid.is_cursor(id);
        play_plate(glyph)
            .id(SharedString::from(format!("play-{id}")))
            .debug_selector({
                let id = id.clone();
                move || format!("play-{id}")
            })
            .role(Role::Button)
            .aria_label(format!("{verb} @{}", a.name))
            .when(tab && cursor, |d| d.tab_index(0))
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Foreground)))
            .cursor_pointer()
            .when_some(path, |d, path| {
                d.on_click(move |_, window, cx| {
                    cx.stop_propagation();
                    let scale = window.scale_factor();
                    stage.update(cx, |s, cx| match video {
                        true => s.play(of.clone(), &path, scale, cx),
                        false => s.press(of.clone(), &path, cx),
                    });
                })
            })
    }
}
