//! A model in the grid: its picture, what it is good for, whether it fits, and the one button.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{CardVersionInfo, Preparation};
use graft_tokens as tk;
use std::sync::Arc;

use super::catalog::{self, Entry, section};
use super::{LibraryView, Place, try_it};
use crate::gallery::cover::{Cover, Sound, cover};
use crate::gallery::pictures;
use crate::models::controls::{self, about_line, size_line, small};
use crate::models::words;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button};

/// A small picture beside a name: the model's cover, and the maker's initials where there is none. `card` is its id, with
/// or without the plugin.
#[derive(IntoElement)]
pub(crate) struct Tile {
    card: Option<SharedString>,
    maker: SharedString,
    side: f32,
}

pub(crate) fn tile(card: Option<&str>, maker: &str, side: f32) -> Tile {
    Tile {
        card: card.map(|c| c.to_owned().into()),
        maker: maker.to_owned().into(),
        side,
    }
}

impl RenderOnce for Tile {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let art = self.card.as_deref().and_then(catalog::art);
        let Some(art) = art else {
            return controls::initials(&self.maker, self.side).into_any_element();
        };
        let side = theme::scaled(self.side);
        let picture = pictures::picture(&art.cover, size(side, side), window, cx);
        let radius = theme::px_radius(tk::Radius::Medium);
        div()
            .flex_none()
            .size(side)
            .rounded(radius)
            .bg(theme::color(tk::ColorRole::Field))
            .children(picture.map(|p| {
                img(p)
                    .size_full()
                    .object_fit(ObjectFit::Cover)
                    .rounded(radius)
            }))
            .into_any_element()
    }
}

impl LibraryView {
    /// The download this card started, while it goes on or waits for something.
    pub(super) fn going(&self, key: &str, cx: &App) -> Option<Preparation> {
        let mut all = self.bridge.read(cx).downloads().iter().rev();
        let of = |p: &&Preparation| p.card.as_deref() == Some(key) && p.had_work();
        all.find(|p| of(p) && (!p.state.is_over() || p.state == graft_core::PrepareState::Failed))
            .cloned()
    }

    /// The cover's sound and its button.
    pub(super) fn sound<'a>(
        &self,
        e: &'a Arc<Entry>,
        tab: bool,
        cx: &mut Context<Self>,
    ) -> Option<Sound<'a>> {
        let path = e.art?.sound.as_deref()?;
        let (stage, id, file) = (self.stage.clone(), e.key.clone(), path.to_path_buf());
        Some(Sound {
            path,
            plays: self.stage.read(cx).plays(&e.key, cx),
            name: e.info.title.clone().into(),
            tab,
            press: Box::new(move |_, cx| {
                stage.update(cx, |s, cx| s.press(id.clone(), &file, cx));
            }),
        })
    }

    /// What a card says to someone who hears it.
    fn said(e: &Entry, version: &CardVersionInfo) -> SharedString {
        let i = &e.info;
        let fit = match version.fit {
            graft_core::Fit::Fits => "Fits your card",
            graft_core::Fit::Slower => "Slower on your card",
            graft_core::Fit::NoCard => "Needs a graphics card",
        };
        let licence = i.license.as_ref().map(words::licence_short);
        let size = match e.is_ready() {
            true => "Installed".to_owned(),
            false => format!(
                "{} to download",
                graft_types::fs_util::size_label(version.download_bytes)
            ),
        };
        let mut said = vec![format!("{}, {}", i.title, i.maker)];
        said.extend((!i.summary.is_empty()).then(|| i.summary.clone()));
        said.push(fit.into());
        said.extend(licence.map(str::to_owned));
        said.push(size);
        said.join(". ").into()
    }

    pub(super) fn card(
        &mut self,
        e: &Arc<Entry>,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let (key, version) = (e.key.clone(), e.best());
        let handle = self.grid.handle(&key, cx);
        let on = self.grid.is_cursor(&key);
        let line = theme::px_size(tk::Size::Hairline);
        let inner = width - line * 2.0;
        let radius = theme::px_radius(tk::Radius::Large) - line;
        let art = e.art;
        let sound = self.sound(e, on, cx);
        let picture = cover(
            Cover {
                id: key.clone(),
                path: art.map(|a| a.cover.as_path()),
                alt: art.map(|a| a.alt.clone().into()).unwrap_or_default(),
                icon: section(&e.info.section).icon,
                mark: e.is_drawn().then_some("Drawn"),
                size: size(inner, inner * tk::library::COVER_RATIO),
                corners: Corners {
                    top_left: radius,
                    top_right: radius,
                    ..Corners::default()
                },
                sound,
            },
            &self.places,
            window,
            cx,
        )
        .bg(theme::color(tk::ColorRole::Field))
        .rounded_t(radius);

        let name = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            // Its cover stands right above; without one the maker's initials help to find it again.
            .when(art.is_none(), |d| {
                d.child(tile(None, &e.info.maker, tk::library::TILE_CARD))
            })
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .truncate()
                            .type_role(tk::TypeRole::Title)
                            .child(e.info.title.clone()),
                    )
                    .child(small(e.info.maker.clone(), tk::ColorRole::Muted).truncate()),
            );
        let licence = e.info.license.as_ref();
        let film = art.and_then(|a| a.loop_clip.clone());
        let (stage, of) = (self.stage.clone(), key.clone());
        let page = Place::Card(key.clone());
        let selector = key.clone();
        div()
            .id(SharedString::from(format!("card-{key}")))
            .debug_selector(move || format!("card-{selector}"))
            .role(Role::Link)
            .aria_label(Self::said(e, version))
            .track_focus(&handle)
            .w(width)
            .flex_none()
            .flex()
            .flex_col()
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .cursor_pointer()
            .hover(|s| s.border_color(theme::color(tk::ColorRole::BorderHover)))
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .on_click(cx.listener(move |this, _, window, cx| {
                this.grid.touch(&key);
                this.go(page.clone(), window, cx);
            }))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                let keys = &e.keystroke;
                if keys.modifiers.modified() {
                    return;
                }
                if let Some(to) = this.grid.step(&keys.key) {
                    this.grid.go(to, window, cx);
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .when_some(film, |d, film| {
                d.on_hover(move |over, window, cx| {
                    let scale = window.scale_factor();
                    stage.update(cx, |stage, cx| match over {
                        true => stage.enter(of.clone(), &film, scale, cx),
                        false => stage.leave(&of, cx),
                    });
                })
            })
            .child(picture)
            .child(
                div()
                    .flex_1()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::S))
                    .p(theme::px_space(tk::Space::M))
                    .child(name)
                    .child(
                        div()
                            .min_h(theme::scaled(tk::library::SUMMARY))
                            .line_clamp(2)
                            .child(e.info.summary.clone()),
                    )
                    .child(about_line(Some(version.fit), licence))
                    .child(div().flex_1())
                    .child(self.foot(e, on, cx)),
            )
    }

    /// The size and the button, or how far the download is.
    fn foot(&self, e: &Arc<Entry>, on: bool, cx: &mut Context<Self>) -> Div {
        let row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(theme::px_space(tk::Space::S))
            .min_h(theme::px_size(tk::Size::Control));
        if let Some(p) = self.going(&e.key, cx) {
            let now = words::standing(&p);
            let text = match p.state {
                graft_core::PrepareState::Downloading => {
                    format!("{}%", words::percent(p.done_bytes, p.total_bytes))
                }
                _ => now.line.clone(),
            };
            let show = button(
                SharedString::from(format!("going-{}", e.key)),
                "Show",
                ButtonKind::Secondary,
                true,
            )
            .aria_label(SharedString::from(format!(
                "Show the download of {}",
                e.info.title
            )))
            .tab_stop(on)
            .on_click(cx.listener(|this, _, window, cx| {
                cx.stop_propagation();
                this.go(Place::Downloads, window, cx)
            }));
            let state = div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .child(small(text, now.ink).truncate())
                .children(now.bar.map(|ink| controls::bar(&p, ink)));
            return row.child(state).child(show);
        }
        let version = e.best();
        let whole = version.models.iter().chain(&version.parts);
        let whole: u64 = whole.map(|m| m.bytes).sum();
        let left = match e.is_ready() {
            true => 0,
            false => version.download_bytes,
        };
        row.child(size_line(left, whole))
            .children(try_it::Press::of(e, version).map(|press| {
                let of = e.clone();
                let id = SharedString::from(format!("try-{}", e.key));
                let kind = match press {
                    try_it::Press::Open => ButtonKind::Secondary,
                    _ => ButtonKind::Primary,
                };
                button(id, press.label(), kind, true)
                    .aria_label(SharedString::from(format!(
                        "{} {}",
                        press.label(),
                        e.info.title
                    )))
                    .tab_stop(on)
                    .on_click(move |_, window, cx| {
                        cx.stop_propagation();
                        try_it::start(&of, of.info.recommended, window, cx)
                    })
            }))
    }
}
