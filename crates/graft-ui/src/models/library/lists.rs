//! The downloads of the library, and Installed while nothing is.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{Preparation, PrepareState};
use graft_tokens as tk;
use std::rc::Rc;
use std::sync::Arc;

use super::catalog::Entry;
use super::page::sign;
use super::{LibraryView, Place};
use crate::icons::Icon;
use crate::models::controls::{self, Open, small, table};
use crate::models::downloads::sorted;
use crate::prefs::Page;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, with_icon};

/// The first ones for somebody who has no model yet: small, free, and each makes something else.
const FIRST: [&str; 3] = ["z-image-turbo", "wan-2-2-5b", "kokoro"];

impl LibraryView {
    /// A download under the name of its model, and what opens after it.
    fn known(&self, p: &Preparation) -> (Preparation, Option<String>, Option<SharedString>) {
        let entry = p.card.as_deref().and_then(|key| self.catalog.get(key));
        let mut shown = p.clone();
        let mut then = None;
        if let Some(e) = entry
            && !p.is_download()
        {
            shown.title = e.info.title.clone();
            then = Some(format!("Then opens “{}”", p.title).into());
        }
        (shown, entry.map(|e| e.info.maker.clone()), then)
    }

    pub(super) fn downloads(&mut self, _: &mut Window, cx: &mut Context<Self>) -> Div {
        let all = self.bridge.read(cx).downloads().to_vec();
        let (open, over) = sorted(&all);
        let nothing = open.is_empty() && over.is_empty();
        let cards = open.into_iter().map(|p| {
            let (p, maker, then) = self.known(p);
            controls::download_card(&p, maker.as_deref(), then)
        });
        let cards: Vec<_> = cards.collect();
        let rows = over.iter().map(|p| {
            let (shown, maker, _) = self.known(p);
            let id = p.id.clone();
            let opens = p.state == PrepareState::Done && !p.is_download();
            let open: Option<Open> = opens.then(|| -> Open {
                Rc::new(move |window, cx| {
                    let open = crate::actions::OpenPrepared { id: id.clone() };
                    window.dispatch_action(Box::new(open), cx);
                })
            });
            controls::finished_row(&shown, maker.as_deref(), open)
        });
        let rows: Vec<Div> = rows.collect();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .children(cards)
            .when(!rows.is_empty(), |d| {
                d.child(controls::finished_heading().pt(theme::px_space(tk::Space::M)))
                    .child(table(rows))
            })
            .when(nothing, |d| {
                d.child(self.blank(
                    Icon::Download,
                    "No downloads",
                    "What you try or add shows here, with how far it is.",
                    cx,
                ))
            })
    }

    /// A page with nothing on it yet, and the way to something.
    fn blank(
        &self,
        glyph: Icon,
        title: &'static str,
        text: &'static str,
        cx: &mut Context<Self>,
    ) -> Div {
        div()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xxl))
            .child(sign(glyph))
            .child(div().type_role(tk::TypeRole::PageTitle).child(title))
            .child(
                div()
                    .text_center()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(text),
            )
            .child(
                div().pt(theme::px_space(tk::Space::S)).child(
                    button(
                        "library-see-all",
                        "See all models",
                        ButtonKind::Primary,
                        true,
                    )
                    .on_click(
                        cx.listener(|this, _, window, cx| this.go(Place::Discover, window, cx)),
                    ),
                ),
            )
    }

    /// Installed, with nothing in it: three to begin with, and the ways to models one has already.
    pub(super) fn nothing_yet(
        &mut self,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let gap = theme::px_space(tk::Space::L);
        let room = width.min(theme::scaled(tk::library::EMPTY));
        let first: Vec<Arc<Entry>> = (FIRST.iter())
            .filter_map(|id| {
                self.catalog
                    .cards
                    .iter()
                    .find(|e| e.info.id == *id)
                    .cloned()
            })
            .collect();
        let (columns, card) =
            crate::gallery::grid::columns(room, theme::scaled(tk::library::CARD_MIN), gap);
        let columns = columns.min(first.len().max(1));
        let cards = first.iter().take(columns);
        let cards: Vec<_> = cards.map(|e| self.card(e, card, window, cx)).collect();
        let folders = |window: &mut Window, cx: &mut App| {
            let page = Page::Models;
            window.dispatch_action(Box::new(crate::actions::ShowPreferences { page }), cx)
        };
        div()
            .flex()
            .flex_col()
            .items_center()
            .gap(theme::px_space(tk::Space::M))
            .child(sign(Icon::Stack))
            .child(
                div()
                    .type_role(tk::TypeRole::PageTitle)
                    .child("No models yet"),
            )
            .child(
                div()
                    .text_center()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child("Pick one to start with. Graft downloads everything it needs and opens a working workflow."),
            )
            .child(
                div()
                    .flex()
                    .gap(gap)
                    .py(theme::px_space(tk::Space::S))
                    .children(cards),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        button("library-see-all", "See all models", ButtonKind::Secondary, true)
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.go(Place::Discover, window, cx)
                            })),
                    )
                    .child(
                        with_icon(
                            button(
                                "library-have",
                                "I already have models: add their folder…",
                                ButtonKind::Secondary,
                                true,
                            ),
                            Icon::FolderOpen,
                            tk::ColorRole::Foreground,
                        )
                        .on_click(move |_, window, cx| folders(window, cx)),
                    ),
            )
            .child(small(
                "From ComfyUI or another app? Graft reads its folder where it is and copies nothing.",
                tk::ColorRole::Muted,
            ))
    }
}
