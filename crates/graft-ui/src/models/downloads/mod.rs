//! Model downloads in the app: the board of running and finished downloads (fed by
//! `EngineEvent::ModelDownload` and the outcome of `download_models`) and their rows in the Models panel,
//! with per-file progress, speed, Cancel, Retry and Dismiss. The consent prompt itself is the approval
//! dialog (size, source, licence and its page).
//!
//! Two more parts of that panel are here: Get models ([`get`]), the starter models per family and install
//! by Hugging Face repo, Civitai version or link; and the models the workflow on screen needs that are not
//! installed ([`needs`]), with the sources the workflow recorded. Before a save, [`stamp_models`] records
//! each model's hash, size and download sources in the workflow (`graft_core::sources::origins`).

mod get;
mod needs;

use gpui_kit::*;
use graft_registry::download::{DownloadProgress, DownloadState};
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use crate::bridge::EngineBridge;
use crate::theme::{self, StyledExt};
use crate::widgets::{progress_bar, text_button};
use std::rc::Rc;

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

impl DownloadItem {
    /// The user stopped it: not an error, so it is not shown in red.
    pub fn cancelled(&self) -> bool {
        self.progress
            .as_ref()
            .is_some_and(|p| matches!(p.state, DownloadState::Cancelled))
    }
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

/// What the Models button of the status bar says.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Status {
    /// Models the workflow on screen needs that are not installed.
    pub missing: usize,
    /// How far the running downloads are, in percent.
    pub percent: Option<u64>,
}

pub(crate) fn status(bridge: &EngineBridge, cx: &App) -> Status {
    let get = get::view();
    let own = get.iter().flat_map(|v| v.read(cx).items());
    let running = bridge.downloads().items.iter().chain(own);
    let running: Vec<(u64, u64)> = running
        .filter(|i| !(i.failed || i.finished || i.waiting))
        .map(|i| {
            let p = i.progress.as_ref();
            p.map_or((0, 0), |p| (p.done_bytes, p.total_bytes))
        })
        .collect();
    let (done, total) = running
        .iter()
        .fold((0, 0), |(a, b), (done, total)| (a + done, b + total));
    Status {
        missing: needs::count(cx),
        percent: (!running.is_empty()).then(|| (done * 100 / total.max(1)).min(100)),
    }
}

/// The downloads of this session that were not dismissed, as rows.
pub(super) fn rows(bridge: &Entity<EngineBridge>, cx: &mut App) -> Vec<Div> {
    let items = bridge.read(cx).downloads().items.iter().enumerate();
    let mut rows: Vec<Div> = items.map(|(ix, i)| item_view(ix, i, bridge)).collect();
    if let Some(view) = get::view() {
        rows.extend(view.update(cx, |v, cx| v.rows(cx)));
    }
    rows
}

pub(super) fn count(bridge: &Entity<EngineBridge>, cx: &App) -> usize {
    let own = get::view().map_or(0, |v| v.read(cx).items().count());
    bridge.read(cx).downloads().items.len() + own
}

pub(super) fn attach(bridge: &Entity<EngineBridge>, cx: &mut App) {
    get::attach(bridge, cx);
}

pub(in crate::models) use get::view as get_view;
#[cfg(test)]
pub(crate) use needs::preset as need;
pub(in crate::models) use needs::{count as needed, view as needs_view};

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
        (_, _, true, _) if item.cancelled() => "Cancelled".to_owned(),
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
    let ink = if item.cancelled() {
        tk::ColorRole::Muted
    } else if item.failed {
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
                .text_color(theme::color(if item.failed && !item.cancelled() {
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

/// The workflow on screen, after every change of it: the panel lists the models it names that are not
/// installed, with download offers.
pub(crate) fn workflow_shown(doc: std::sync::Arc<graft_graph::GraphDoc>, cx: &mut App) {
    needs::shown(doc, cx);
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
mod tests {
    use super::DownloadBoard;
    use graft_registry::download::{DownloadProgress, DownloadState};

    fn progress(state: DownloadState) -> DownloadProgress {
        DownloadProgress {
            plugin: "p".into(),
            model: "m".into(),
            title: "A model".into(),
            state,
            file: None,
            file_index: 0,
            files: 1,
            done_bytes: 10,
            total_bytes: 100,
            bytes_per_sec: 0,
            message: Some("cancelled".into()),
        }
    }

    #[test]
    fn a_cancelled_download_is_stopped_but_not_an_error() {
        let mut board = DownloadBoard::default();
        board.apply(&progress(DownloadState::Cancelled));
        let item = &board.items[0];
        assert!(
            item.failed && item.cancelled(),
            "it can be retried or dismissed, and it is shown as cancelled"
        );
        board.apply(&progress(DownloadState::Failed));
        assert!(
            !board.items[0].cancelled(),
            "a failure still reads as an error"
        );
    }
}
