//! Model downloads in the app: the board of running and finished downloads (fed by
//! `EngineEvent::ModelDownload` and the outcome of `download_models`) and the floating card that shows
//! them with per-file progress, speed, Cancel, Retry and Dismiss. The consent prompt itself is the
//! approval dialog (size, source, licence and its page). The first-run setup screen can host the same
//! card: it only needs the bridge.
//!
//! The same card hosts Get models ([`get`]): the starter models per family (offered on first run, and
//! in the Models window) and install by Hugging Face repo, Civitai version or link.
//!
//! When a workflow opens, the card lists the models it needs that are not installed ([`needs`]), with
//! the sources the workflow recorded; before a save, [`stamp_models`] records each model's hash, size
//! and download sources in the workflow (`graft_core::sources::origins`).

mod get;
mod needs;

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_registry::download::{DownloadProgress, DownloadState};
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use crate::bridge::EngineBridge;
use crate::theme::{self, StyledExt};
use crate::widgets::{progress_bar, text_button};
use std::cell::Cell;
use std::rc::Rc;

thread_local! {
    /// Where the card was laid out last (window coordinates), while it shows.
    static CARD: Cell<Option<Bounds<Pixels>>> = const { Cell::new(None) };
}

/// The card's bounds while it shows, so the toasts stack above it instead of under it.
pub fn card_bounds() -> Option<Bounds<Pixels>> {
    CARD.with(Cell::get)
}

/// Room a toast needs above the card to be lifted there (a two-line notice with its padding and a margin).
const TOAST_ROOM: f32 = 104.0;

/// How far above the bottom of `container` (window coordinates) a bottom toast sits so the card does not cover
/// it: `base`, or just above the card's top edge when the card reaches into the container's bottom strip and leaves
/// room above it. A card that leaves no such room (a small window: the card fills the canvas height) keeps the toast
/// at `base`, where it is painted over the card (`canvas::notice_toast` draws deferred) instead of being pushed
/// past the container's top edge and cut off.
pub fn toast_lift(container: Bounds<Pixels>, base: Pixels) -> Pixels {
    match card_bounds() {
        Some(card)
            if card.origin.x < container.right()
                && card.right() > container.origin.x
                && card.origin.y < container.bottom() - base
                && card.origin.y - container.origin.y >= px(TOAST_ROOM) =>
        {
            base.max(container.bottom() - card.origin.y + theme::px_space(tk::Space::S))
        }
        _ => base,
    }
}

#[derive(Clone, Debug)]
pub struct DownloadItem {
    pub plugin: String,
    pub model: String,
    pub title: String,
    pub progress: Option<DownloadProgress>,
    /// The last message (resume, retry) or the error of a failed download.
    pub message: Option<String>,
    pub failed: bool,
    pub finished: bool,
    /// Asked for; the consent prompt or the first event has not arrived yet.
    pub waiting: bool,
}

#[derive(Default)]
pub struct DownloadBoard {
    pub items: Vec<DownloadItem>,
}

impl DownloadBoard {
    fn item(&mut self, plugin: &str, model: &str) -> &mut DownloadItem {
        if let Some(i) = self
            .items
            .iter()
            .position(|i| i.plugin == plugin && i.model == model)
        {
            return &mut self.items[i];
        }
        self.items.push(DownloadItem {
            plugin: plugin.into(),
            model: model.into(),
            title: model.into(),
            progress: None,
            message: None,
            failed: false,
            finished: false,
            waiting: true,
        });
        self.items.last_mut().expect("just pushed")
    }

    /// A download was asked for (the consent prompt comes next).
    pub fn requested(&mut self, plugin: &str, model: &str, title: &str) {
        let item = self.item(plugin, model);
        item.title = title.into();
        item.waiting = true;
        item.failed = false;
        item.finished = false;
        item.message = Some("Waiting for your consent".into());
    }

    pub fn apply(&mut self, p: &DownloadProgress) {
        let item = self.item(&p.plugin, &p.model);
        item.title = p.title.clone();
        if item.waiting {
            item.message = None; // consent given: "Waiting for your consent" no longer applies
        }
        item.waiting = false;
        if p.message.is_some() {
            item.message = p.message.clone();
        }
        item.failed = matches!(p.state, DownloadState::Failed | DownloadState::Cancelled);
        item.finished = matches!(p.state, DownloadState::Done);
        item.progress = Some(p.clone());
    }

    /// The outcome of the request: `Err` is shown with Retry.
    pub fn outcome(&mut self, plugin: &str, model: &str, result: Result<bool, String>) {
        let item = self.item(plugin, model);
        item.waiting = false;
        match result {
            Ok(installed) => {
                item.finished = installed;
                if installed {
                    item.failed = false;
                    item.message = Some("Installed; the model picker lists it now".into());
                }
            }
            Err(e) => {
                item.failed = true;
                item.message = Some(e);
            }
        }
    }

    pub fn dismiss(&mut self, plugin: &str, model: &str) {
        self.items
            .retain(|i| !(i.plugin == plugin && i.model == model));
    }

    pub fn is_running(&self, plugin: &str, model: &str) -> bool {
        self.items
            .iter()
            .any(|i| i.plugin == plugin && i.model == model && !i.failed && !i.finished)
    }
}

/// The card listing the downloads on the board, or nothing when there are none to show. `models_open`:
/// the Models window or a model picker is open; when neither is, only downloads still running show, so
/// the card closes with the window (finished and failed ones are in the Log). `corner`: how far the card
/// stays from the window's right and bottom edges.
pub fn downloads_card(
    bridge: &Entity<EngineBridge>,
    models_open: bool,
    corner: Point<Pixels>,
    cx: &App,
) -> Option<AnyElement> {
    get::set_bridge(bridge);
    let get_view = get::view().filter(|v| v.read(cx).visible(models_open, cx));
    let needs_view = needs::view().filter(|v| v.read(cx).visible());
    let board = bridge.read(cx).downloads();
    let shown: Vec<(usize, &DownloadItem)> = board
        .items
        .iter()
        .enumerate()
        .filter(|(_, i)| models_open || !(i.finished || i.failed))
        .collect();
    if shown.is_empty() && get_view.is_none() && needs_view.is_none() {
        CARD.with(|c| c.set(None));
        return None;
    }
    let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::M));
    for (ix, item) in &shown {
        list = list.child(item_view(*ix, item, bridge));
    }
    Some(
        div()
            .id("model-downloads")
            .absolute()
            .right(corner.x)
            .bottom(corner.y)
            .w(theme::px_size(tk::Size::ModelsDetailWidth))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::M))
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(tk::ColorRole::BorderHover))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Dialog)
            .occlude()
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(
                canvas(|b, _, _| CARD.with(|c| c.set(Some(b))), |_, _, _, _| {})
                    .absolute()
                    .inset_0(),
            )
            .children(get::target(cx).filter(|_| needs_view.is_some() || get_view.is_some()))
            .children(needs_view.map(|v| v.into_any_element()))
            .children(get_view.map(|v| v.into_any_element()))
            .when(!shown.is_empty(), |d| {
                d.child(
                    div()
                        .type_role(tk::TypeRole::Title)
                        .child("Model downloads"),
                )
                .child(list)
            })
            .into_any_element(),
    )
}

/// What the buttons of a download row do (each gets the window and the app).
pub(super) type Act = Rc<dyn Fn(&mut Window, &mut App)>;

pub(super) struct Actions {
    pub retry: Act,
    pub cancel: Act,
    pub dismiss: Act,
}

fn item_view(ix: usize, item: &DownloadItem, bridge: &Entity<EngineBridge>) -> Div {
    let (plugin, model) = (item.plugin.clone(), item.model.clone());
    let act = |f: fn(&mut EngineBridge, &str, &str, &mut Context<EngineBridge>)| -> Act {
        let (b, plugin, model) = (bridge.clone(), plugin.clone(), model.clone());
        Rc::new(move |_, cx| b.update(cx, |b, cx| f(b, &plugin, &model, cx)))
    };
    item_row(
        ix,
        item,
        Actions {
            retry: act(|b, p, m, cx| b.download_model_clicked(p, m, cx)),
            cancel: act(|b, p, m, cx| b.cancel_download(p, m, cx)),
            dismiss: act(|b, p, m, cx| b.dismiss_download(p, m, cx)),
        },
    )
}

pub(super) fn item_row(ix: usize, item: &DownloadItem, actions: Actions) -> Div {
    let (done, total, rate) = item.progress.as_ref().map_or((0, 0, 0), |p| {
        (p.done_bytes, p.total_bytes, p.bytes_per_sec)
    });
    let fraction = if total > 0 {
        done as f32 / total as f32
    } else {
        0.0
    };
    let state = match (&item.progress, item.waiting, item.failed, item.finished) {
        (_, true, _, _) => "Waiting".to_owned(),
        (_, _, true, _) => "Stopped".to_owned(),
        (_, _, _, true) => "Installed".to_owned(),
        (Some(p), ..) => match p.state {
            DownloadState::Checking => "Checking".to_owned(),
            DownloadState::Downloading => format!("file {} of {}", p.file_index + 1, p.files),
            DownloadState::Verifying => "Verifying".to_owned(),
            DownloadState::Installing => "Installing".to_owned(),
            DownloadState::Done => "Installed".to_owned(),
            DownloadState::Failed | DownloadState::Cancelled => "Stopped".to_owned(),
        },
        (None, ..) => "Starting".to_owned(),
    };
    let file = item
        .progress
        .as_ref()
        .and_then(|p| p.file.clone())
        .unwrap_or_default();
    let sizes = if total > 0 {
        format!(
            "{} of {}{}",
            size_label(done),
            size_label(total),
            if rate > 0 && !item.finished && !item.failed {
                format!(" · {}/s", size_label(rate))
            } else {
                String::new()
            }
        )
    } else {
        String::new()
    };
    let ink = if item.failed {
        tk::ColorRole::Error
    } else if item.finished {
        tk::ColorRole::Ok
    } else {
        tk::ColorRole::Accent
    };
    let Actions {
        retry,
        cancel,
        dismiss,
    } = actions;
    let action = if item.failed {
        text_button(("download-retry", ix), "Retry".to_owned(), false, true)
            .on_click(move |_, window, cx| retry(window, cx))
    } else if item.finished {
        let dismiss = dismiss.clone();
        text_button(("download-dismiss", ix), "Dismiss".to_owned(), false, true)
            .on_click(move |_, window, cx| dismiss(window, cx))
    } else {
        text_button(
            ("download-cancel", ix),
            "Cancel".to_owned(),
            false,
            !item.waiting,
        )
        .on_click(move |_, window, cx| cancel(window, cx))
    };
    let dismiss = item.failed.then(|| {
        text_button(("download-close", ix), "Dismiss".to_owned(), false, true)
            .on_click(move |_, window, cx| dismiss(window, cx))
    });
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xxs))
        .child(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .type_role(tk::TypeRole::UiSmallStrong)
                        .child(item.title.clone()),
                )
                .child(
                    div()
                        .flex_none()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(state),
                ),
        )
        .child(progress_bar(fraction, ink))
        .child(
            div()
                .flex()
                .gap(theme::px_space(tk::Space::S))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .child(file),
                )
                .child(
                    div()
                        .flex_none()
                        .type_role(tk::TypeRole::Value)
                        .child(sizes),
                ),
        )
        .children(item.message.clone().map(|m| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(if item.failed {
                    tk::ColorRole::Error
                } else {
                    tk::ColorRole::Faint
                }))
                .child(m)
        }))
        .child(
            div()
                .flex()
                .justify_end()
                .gap(theme::px_space(tk::Space::S))
                .children(dismiss)
                .child(action),
        )
}

// Mount points from C0-ui (SM21).
pub(crate) fn install(cx: &mut App) {
    get::install(cx);
    needs::install(cx);
}

/// The engine may be attached now: a workflow that opened before it gets its needs read.
pub(crate) fn settle_needs(cx: &mut App) {
    needs::settle(cx);
}

/// A workflow was opened (a file, a bundle, a PNG, a document another client opened): the card lists
/// the models it names that are not installed, with download offers.
pub(crate) fn workflow_opened(doc: &graft_graph::GraphDoc, cx: &mut App) {
    needs::opened(doc, cx);
}

/// Before a save or an export: every model reference records the hash, size and download sources of
/// the file it resolves to.
pub(crate) fn stamp_models(engine: &graft_core::LocalEngine, doc: &mut graft_graph::GraphDoc) {
    let n = graft_core::sources::origins::stamp(doc, &engine.models());
    if n > 0 {
        tracing::debug!("recorded hashes and sources of {n} model reference(s)");
    }
}

pub(crate) fn menu_items(_section: crate::mounts::Section) -> Vec<gpui_kit::MenuItem> {
    Vec::new()
}

#[cfg(test)]
mod toast_tests {
    use super::{CARD, TOAST_ROOM, toast_lift};
    use gpui_kit::{Bounds, Pixels, point, px, size};

    fn bounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<Pixels> {
        Bounds::new(point(px(x), px(y)), size(px(w), px(h)))
    }

    #[test]
    fn a_toast_is_lifted_above_the_card_only_when_it_fits_there() {
        let container = bounds(0.0, 0.0, 600.0, 400.0);
        let base = px(16.0);
        CARD.with(|c| c.set(None));
        assert_eq!(
            toast_lift(container, base),
            base,
            "no card: the toast stays at its place"
        );
        CARD.with(|c| c.set(Some(bounds(300.0, 250.0, 250.0, 150.0))));
        let lifted = toast_lift(container, base);
        assert!(
            lifted > px(150.0) && lifted < px(400.0) - px(TOAST_ROOM),
            "a short card: the toast sits just above it ({lifted:?})"
        );
        CARD.with(|c| c.set(Some(bounds(300.0, 40.0, 250.0, 360.0))));
        assert_eq!(
            toast_lift(container, base),
            base,
            "a card that fills the height: the toast stays (painted over the card)"
        );
        CARD.with(|c| c.set(Some(bounds(700.0, 250.0, 250.0, 150.0))));
        assert_eq!(
            toast_lift(container, base),
            base,
            "a card beside the container: no lift"
        );
        CARD.with(|c| c.set(None));
    }
}
