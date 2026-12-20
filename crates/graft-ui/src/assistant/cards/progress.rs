//! The progress of getting what a workflow needs: one card with all the files, the one that comes now with its speed
//! and time left, and the buttons of its state. It goes on when the chat is closed, and after a restart.

use gpui_kit::component::marker::{Marker, MarkerContent, MarkerIcon, MarkerLoadingStyle};
use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{
    EngineApi as _, Preparation, PrepareAction, PrepareFile, PrepareFileState, PrepareHelp,
    PrepareState,
};
use graft_tokens as tk;

use super::{button, buttons, frame, head, note, size, time_left};
use crate::assistant::panel::AssistantPanel;
use crate::icons::{Icon, icon};
use crate::prefs::Page;
use crate::theme::{self, StyledExt as _};
use crate::widgets::progress_bar;

type Cx<'a> = Context<'a, AssistantPanel>;

/// The card of preparation `id`; a calm skeleton until the engine has told of it.
pub(in crate::assistant) fn progress(panel: &AssistantPanel, id: &str, cx: &mut Cx) -> AnyElement {
    let engine = panel.bridge.read(cx).engine().cloned();
    let card = engine
        .as_ref()
        .and_then(|e| e.preparations().into_iter().find(|p| p.id == id));
    let Some(card) = card else {
        return waiting().into_any_element();
    };
    let me = cx.entity();
    let act = |id: &'static str, label: &'static str, main: bool, action: PrepareAction| {
        let (engine, card_id) = (engine.clone(), card.id.clone());
        button(id, label, main).on_click(move |_, _, _| {
            let (Some(engine), id) = (engine.clone(), card_id.clone()) else {
                return;
            };
            // The engine does it; the card follows its events.
            drop(crate::rt::spawn(async move {
                engine.prepare_control(id, action).await
            }));
        })
    };
    let (glyph, ink, title) = title(&card);
    let working = matches!(
        card.state,
        PrepareState::Downloading | PrepareState::Paused | PrepareState::Finishing
    );
    let fraction = match card.total_bytes {
        0 => 0.0,
        total => card.done_bytes as f32 / total as f32,
    };
    let speed = (card.bytes_per_sec > 0).then(|| format!("{}/s", size(card.bytes_per_sec)));
    let left = card
        .seconds_left
        .filter(|_| card.state == PrepareState::Downloading);
    let overall = [
        Some(format!(
            "{} of {}",
            size(card.done_bytes),
            size(card.total_bytes)
        )),
        speed,
        left.map(time_left),
    ];
    let overall: Vec<String> = overall.into_iter().flatten().collect();
    let files: Vec<&PrepareFile> = card.files.iter().chain(card.python.iter()).collect();
    let help = card
        .files
        .iter()
        .chain(card.python.iter())
        .find_map(|f| f.problem.as_ref())
        .map(|p| p.help.clone());
    let run = card.state == PrepareState::Done && card.ready;
    frame()
        .child(head(glyph, ink, title))
        .when(working, |c| {
            c.child(
                div()
                    .w_full()
                    .pl(theme::px_space(tk::Space::Gutter))
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(progress_bar(fraction, tk::ColorRole::Accent))
                    .child(
                        div()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(overall.join(" · ")),
                    ),
            )
        })
        .child(
            div()
                .w_full()
                .pl(theme::px_space(tk::Space::Gutter))
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xxs))
                .children(files.into_iter().map(file_row)),
        )
        .children(
            card.problems
                .iter()
                .map(|p| note(p.clone(), tk::ColorRole::Warn)),
        )
        .child(
            buttons()
                .when(card.state == PrepareState::Downloading, |b| {
                    b.child(act("prepare-pause", "Pause", false, PrepareAction::Pause))
                })
                .when(card.state == PrepareState::Paused, |b| {
                    b.child(act("prepare-resume", "Resume", true, PrepareAction::Resume))
                })
                .when(card.state == PrepareState::Failed, |b| {
                    b.child(act("prepare-retry", "Retry", true, PrepareAction::Resume))
                })
                .when(
                    matches!(
                        card.state,
                        PrepareState::Downloading | PrepareState::Paused | PrepareState::Failed
                    ),
                    |b| {
                        b.child(act(
                            "prepare-cancel",
                            "Cancel",
                            false,
                            PrepareAction::Cancel,
                        ))
                    },
                )
                .children(helper(&help, &me))
                .when(run, |b| {
                    b.child(
                        button("prepare-run", "Run", true).on_click(|_, window, cx| {
                            window.dispatch_action(Box::new(crate::actions::RunGraph), cx)
                        }),
                    )
                }),
        )
        .into_any_element()
}

/// The glyph, colour and words of the card's first line.
fn title(card: &Preparation) -> (Icon, tk::ColorRole, String) {
    use tk::ColorRole as C;
    match (card.state, card.ready) {
        (PrepareState::Downloading, _) => (
            Icon::Cube,
            C::Muted,
            format!("Getting {} ready", card.title),
        ),
        (PrepareState::Paused, _) => (Icon::Pause, C::Muted, "Paused".to_owned()),
        (PrepareState::Finishing, _) => (Icon::Cube, C::Muted, "Filling in the models".to_owned()),
        (PrepareState::Done, true) => (Icon::Check, C::Ok, "Ready to run".to_owned()),
        (PrepareState::Done, false) => (
            Icon::Warning,
            C::Warn,
            "Everything is here, but the workflow cannot run yet".to_owned(),
        ),
        (PrepareState::Failed, _) => (
            Icon::ErrorCircle,
            C::Error,
            "Some files did not arrive. The others are here".to_owned(),
        ),
        (PrepareState::Cancelled, _) => (
            Icon::Close,
            C::Muted,
            "Cancelled. What had not arrived was removed".to_owned(),
        ),
    }
}

/// One file: where it stands, and for the one that comes now its own bar.
fn file_row(file: &PrepareFile) -> Div {
    use tk::ColorRole as C;
    let (glyph, ink) = match file.state {
        PrepareFileState::Done => (Icon::Check, C::Ok),
        PrepareFileState::Downloading => (Icon::Cube, C::Foreground),
        PrepareFileState::Waiting => (Icon::Clock, C::Faint),
        PrepareFileState::Failed => (Icon::ErrorCircle, C::Error),
    };
    let amount = match file.state {
        PrepareFileState::Downloading => {
            format!("{} of {}", size(file.done_bytes), size(file.bytes))
        }
        _ => size(file.bytes),
    };
    let now = file.state == PrepareFileState::Downloading;
    div()
        .w_full()
        .flex()
        .flex_col()
        .child(
            div()
                .w_full()
                .flex()
                .items_start()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .h(theme::px_size(tk::Size::ChatLine))
                        .flex_none()
                        .flex()
                        .items_center()
                        .child(icon(glyph, tk::Size::ChatIcon, ink)),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .min_h(theme::px_size(tk::Size::ChatLine))
                        .flex()
                        .items_center()
                        .type_role(tk::TypeRole::Ui)
                        .text_color(theme::color(match file.state {
                            PrepareFileState::Waiting => C::Muted,
                            _ => C::Foreground,
                        }))
                        .child(file.title.clone()),
                )
                .child(
                    div()
                        .flex_none()
                        .min_h(theme::px_size(tk::Size::ChatLine))
                        .flex()
                        .items_center()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(C::Muted))
                        .child(amount),
                ),
        )
        .when(now && file.bytes > 0, |r| {
            r.child(
                div()
                    .pl(theme::px_space(tk::Space::L))
                    .pb(theme::px_space(tk::Space::Xxs))
                    .child(progress_bar(
                        file.done_bytes as f32 / file.bytes as f32,
                        tk::ColorRole::Accent,
                    )),
            )
        })
        .children(file.note.clone().map(|n| line_under(n, C::Muted)))
        .children(
            file.problem
                .as_ref()
                .map(|p| line_under(p.message.clone(), C::Error)),
        )
}

fn line_under(text: String, ink: tk::ColorRole) -> Div {
    div()
        .pl(theme::px_space(tk::Space::L))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(ink))
        .child(text)
}

/// The button a problem asks for beside Retry: where the user changes what is in the way.
fn helper(help: &Option<PrepareHelp>, me: &Entity<AssistantPanel>) -> Vec<Stateful<Div>> {
    let _ = me;
    let page = |id: &'static str, label: &'static str, page: Page| {
        button(id, label, false).on_click(move |_, window, cx| {
            window.dispatch_action(Box::new(crate::actions::ShowPreferences { page }), cx)
        })
    };
    match help {
        Some(PrepareHelp::DownloadFolder) => {
            vec![page("prepare-folder", "Change folder", Page::Models)]
        }
        Some(PrepareHelp::Network) => {
            vec![page("prepare-network", "Network settings", Page::Network)]
        }
        Some(PrepareHelp::Token { page: url }) => {
            let url = url.clone();
            vec![
                button("prepare-terms", "Open the terms page", false)
                    .on_click(move |_, _, cx| cx.open_url(&url)),
                page("prepare-token", "Preferences", Page::Models),
            ]
        }
        Some(PrepareHelp::Setup) => {
            vec![
                button("prepare-setup", "Python setup", false).on_click(|_, window, cx| {
                    window.dispatch_action(Box::new(crate::actions::ShowSetup), cx)
                }),
            ]
        }
        Some(PrepareHelp::Retry) | None => Vec::new(),
    }
}

/// Before the engine has told of the preparation: the shape of the card.
fn waiting() -> Div {
    let bone = |share: f32| {
        Skeleton::new()
            .w(relative(share))
            .h(theme::px_size(tk::Size::IconSmall))
            .rounded(theme::px_radius(tk::Radius::Small))
    };
    frame()
        .child(
            Marker::new()
                .loading(true)
                .with_loading_style(MarkerLoadingStyle::Shimmer)
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Muted))
                .icon(MarkerIcon::new().child(icon(
                    Icon::Cube,
                    tk::Size::ChatIcon,
                    tk::ColorRole::Muted,
                )))
                .content(MarkerContent::new().text("Getting ready")),
        )
        .child(bone(0.9))
        .child(bone(0.6))
}
