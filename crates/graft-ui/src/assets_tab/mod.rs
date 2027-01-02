//! Assets: the user's own pictures, sounds, films and texts under a name, for every workflow (`docs/assets.md`).
//!
//! The tab is [`AssetsView`]. What other parts of the window use of it:
//!
//! - [`dialog`]: Add asset and Edit. [`dialog::add`] with the files of a result is "Save as asset…".
//! - [`picker`]: [`picker::choose`], a dialog to choose one, and [`picker::items`], the same assets as rows of the shared
//!   list (the "@" list, "From Assets…").
//! - [`at_list`]: the "@" list of a prompt and of the chat.
//! - [`thumbs`]: the small picture of a file of an asset.
//! - [`after`]: what is said after a change, with its Undo; [`after::delete`] with its question.
//! - [`import`]: what is in a file of assets, before anything of it is taken.
//! - [`AssetDrag`]: a card on its way to the canvas, a prompt or a file field.
//!
//! [`words`] has every sentence, [`draft`], [`guess`] and [`shelf`] know what the dialog and the tab know, without a window.

pub mod after;
pub mod at_list;
mod card;
pub mod dialog;
mod draft;
mod export;
mod files;
pub mod from;
mod guess;
pub mod import;
mod page;
pub mod picker;
mod samples;
pub mod share;
mod shelf;
mod tab;
pub mod thumbs;
pub(crate) mod words;

use gpui_kit::*;
use graft_core::LocalEngine;
use graft_tokens as tk;
use graft_types::{AssetSummary, FileKind};
use std::sync::Arc;

use crate::canvas::CanvasView;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

pub(crate) use files::start_dir;
pub(crate) use shelf::Kept;
pub use shelf::Place;
pub use tab::AssetsView;

/// A card that is dragged: drop it on the canvas for an Asset node, on a prompt for its @name.
#[derive(Clone)]
pub struct AssetDrag(pub Arc<AssetSummary>);

struct Canvas(WeakEntity<CanvasView>);

impl Global for Canvas {}

/// The window's canvas, for what assets do in workflows.
pub fn attach(canvas: &Entity<CanvasView>, cx: &mut App) {
    cx.set_global(Canvas(canvas.downgrade()));
}

pub(crate) fn canvas(cx: &App) -> Option<Entity<CanvasView>> {
    cx.try_global::<Canvas>()?.0.upgrade()
}

pub(crate) fn engine(cx: &App) -> Option<Arc<LocalEngine>> {
    crate::models::downloads::engine(cx)
}

/// The file that stands for an asset in a small place: its first picture or film, else its first file.
pub(crate) fn face_file(asset: &graft_types::Asset) -> Option<&graft_types::AssetFile> {
    let files = &asset.now()?.files;
    let seen = |f: &&graft_types::AssetFile| matches!(f.kind, FileKind::Picture | FileKind::Video);
    files.iter().find(seen).or_else(|| files.first())
}

/// The small picture of a file of an asset, `side` high and wide; a sign for what has none.
pub(crate) fn small_picture(
    asset: &graft_types::Asset,
    file: Option<&graft_types::AssetFile>,
    side: Pixels,
    window: &mut Window,
    cx: &mut App,
) -> Div {
    let seen = file.and_then(|f| thumbs::seen(&asset.id, f, window, cx));
    let drawn = match seen.as_ref().map(|s| &s.small) {
        Some(small @ (thumbs::Small::Picture(_) | thumbs::Small::Wave(_))) => {
            let corners = Corners::all(theme::px_radius(tk::Radius::Small));
            let kind = file.map_or(FileKind::Other, |f| f.kind);
            thumbs::face(
                Some(small),
                kind,
                size(side, side),
                corners,
                false,
                window,
                cx,
            )
            .into_any_element()
        }
        _ => icon(
            words::icon(asset.kind),
            tk::Size::Icon,
            tk::ColorRole::Muted,
        )
        .into_any_element(),
    };
    div()
        .size(side)
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .child(drawn)
}

/// "48 assets".
pub(crate) fn how_many(assets: usize) -> String {
    words::assets(assets)
}

/// "Character · 3 pictures, voice".
pub(crate) fn summed_up(asset: &graft_types::Asset) -> String {
    let files = asset.now().map(|v| v.files.as_slice()).unwrap_or_default();
    format!("{} · {}", words::kind(asset.kind), words::holds(files))
}

/// Puts an Asset node for the asset into the workflow on screen, or the one opened last, and goes there.
pub fn use_in_workflow(id: graft_types::AssetId, window: &mut Window, cx: &mut App) {
    let (Some(engine), Some(canvas)) = (engine(cx), canvas(cx)) else {
        return;
    };
    let Some(asset) = engine.asset_library().get(&id) else {
        return after::failed("It is not in the library any more", cx);
    };
    let added = canvas.update(cx, |c, cx| {
        c.use_asset(&asset, None, cx).map(|_| c.workflow_title())
    });
    match added {
        Ok(_) => {
            window.dispatch_action(Box::new(crate::actions::ShowGraph), cx);
            after::say(format!("Added @{} to the workflow.", asset.name), cx);
        }
        Err(e) => after::failed(format!("@{} was not added: {e}", asset.name), cx),
    }
}

struct Tab(WeakEntity<AssetsView>);

impl Global for Tab {}

/// Shows the page of an asset.
pub fn open_page(id: graft_types::AssetId, window: &mut Window, cx: &mut App) {
    let Some(tab) = cx.try_global::<Tab>().and_then(|t| t.0.upgrade()) else {
        return;
    };
    window.dispatch_action(Box::new(crate::actions::ShowAssets), cx);
    tab.update(cx, |t, cx| t.go(Place::Asset(id, None), window, cx));
}

/// A text that a screen reader finds too: what is only drawn, it does not know of.
pub(super) fn read_out(
    id: impl Into<ElementId>,
    of: Div,
    text: impl Into<SharedString>,
) -> Stateful<Div> {
    let text = text.into();
    of.id(id)
        .role(Role::Paragraph)
        .aria_label(text.clone())
        .child(text)
}

/// The same, small and quiet: what a page or a dialog explains.
pub(super) fn explains(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Stateful<Div> {
    let small = div()
        .min_w_0()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted));
    read_out(id, small, text)
}

/// Runs `then` with the answer of a call, on the window's thread.
pub(super) fn when<T: Send + 'static>(
    answer: async_channel::Receiver<T>,
    cx: &mut App,
    then: impl FnOnce(T, &mut App) + 'static,
) {
    cx.spawn(async move |cx| {
        if let Ok(answer) = answer.recv().await {
            cx.update(|cx| then(answer, cx));
        }
    })
    .detach();
}

/// The same with the window.
pub(super) fn when_in<T: Send + 'static>(
    answer: async_channel::Receiver<T>,
    window: &mut Window,
    cx: &mut App,
    then: impl FnOnce(T, &mut Window, &mut App) + 'static,
) {
    window
        .spawn(cx, async move |cx| {
            if let Ok(answer) = answer.recv().await {
                cx.update(|window, cx| then(answer, window, cx)).ok();
            }
        })
        .detach();
}

/// A tag as a card shows it.
pub(super) fn tag(text: impl Into<SharedString>) -> Div {
    div()
        .flex_none()
        .max_w_full()
        .px(theme::px_space(tk::Space::Gutter))
        .py(theme::px_space(tk::Space::Xxs))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::Field))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Foreground).opacity(tk::assets::TEXT_INK))
        .truncate()
        .child(text.into())
}

/// A tag with the button that takes it away.
pub(super) fn tag_chip(
    id: impl Into<ElementId>,
    text: String,
    remove: impl Fn(&mut Window, &mut App) + 'static,
) -> Div {
    let id: ElementId = id.into();
    let selector = id.clone();
    div()
        .flex_none()
        .flex()
        .items_center()
        .h(theme::px_size(tk::Size::Control))
        .pl(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::ChromeLit))
        .child(text.clone())
        .child(
            div()
                .id(id)
                .debug_selector(move || selector.to_string())
                .role(Role::Button)
                .aria_label(format!("Remove the tag {text}"))
                .tab_index(0)
                .size(theme::px_size(tk::Size::Control))
                .flex()
                .items_center()
                .justify_center()
                .rounded(theme::px_radius(tk::Radius::Small))
                .border_1()
                .border_color(transparent_black())
                .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::AccentHover)))
                .hover(|s| s.bg(theme::color(tk::ColorRole::BorderHover)))
                .cursor_pointer()
                .child(icon(Icon::Close, tk::Size::IconSmall, tk::ColorRole::Muted))
                .on_click(move |_, window, cx| {
                    cx.stop_propagation();
                    remove(window, cx)
                }),
        )
}
