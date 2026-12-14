//! Model downloads in the app: the board of running and finished downloads (fed by
//! `EngineEvent::ModelDownload` and the outcome of `download_models`) and the floating card that shows
//! them with per-file progress, speed, Cancel, Retry and Dismiss. The consent prompt itself is the
//! approval dialog (size, source, licence and its page). The first-run setup screen can host the same
//! card: it only needs the bridge.

use gpui_kit::*;
use graft_registry::download::{DownloadProgress, DownloadState};
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use crate::bridge::EngineBridge;
use crate::theme::{self, StyledExt};
use crate::widgets::{progress_bar, text_button};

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
/// the card closes with the window (finished and failed ones are in the Log).
pub fn downloads_card(
    bridge: &Entity<EngineBridge>,
    models_open: bool,
    cx: &App,
) -> Option<AnyElement> {
    let board = bridge.read(cx).downloads();
    let shown: Vec<(usize, &DownloadItem)> = board
        .items
        .iter()
        .enumerate()
        .filter(|(_, i)| models_open || !(i.finished || i.failed))
        .collect();
    if shown.is_empty() {
        return None;
    }
    let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::M));
    for (ix, item) in shown {
        list = list.child(item_view(ix, item, bridge));
    }
    Some(
        div()
            .id("model-downloads")
            .absolute()
            .right(theme::px_space(tk::Space::L))
            .bottom(crate::chrome::title_bar_height() + theme::px_space(tk::Space::S))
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
                div()
                    .type_role(tk::TypeRole::Title)
                    .child("Model downloads"),
            )
            .child(list)
            .into_any_element(),
    )
}

fn item_view(ix: usize, item: &DownloadItem, bridge: &Entity<EngineBridge>) -> Div {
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
    let (plugin, model) = (item.plugin.clone(), item.model.clone());
    let action = if item.failed {
        let b = bridge.clone();
        text_button(("download-retry", ix), "Retry".to_owned(), false, true).on_click(
            move |_, _, cx| b.update(cx, |b, cx| b.download_model_clicked(&plugin, &model, cx)),
        )
    } else if item.finished {
        let b = bridge.clone();
        text_button(("download-dismiss", ix), "Dismiss".to_owned(), false, true)
            .on_click(move |_, _, cx| b.update(cx, |b, cx| b.dismiss_download(&plugin, &model, cx)))
    } else {
        let b = bridge.clone();
        text_button(
            ("download-cancel", ix),
            "Cancel".to_owned(),
            false,
            !item.waiting,
        )
        .on_click(move |_, _, cx| b.update(cx, |b, cx| b.cancel_download(&plugin, &model, cx)))
    };
    let dismiss = item.failed.then(|| {
        let (b, plugin, model) = (bridge.clone(), item.plugin.clone(), item.model.clone());
        text_button(("download-close", ix), "Dismiss".to_owned(), false, true)
            .on_click(move |_, _, cx| b.update(cx, |b, cx| b.dismiss_download(&plugin, &model, cx)))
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

// Mount points from C0-ui (SM21); lane UIC fills them.
pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: crate::mounts::Section) -> Vec<gpui_kit::MenuItem> {
    Vec::new()
}
