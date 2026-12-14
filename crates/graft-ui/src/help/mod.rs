//! TR: the first-run tour and Help content; `overlay` draws over the canvas.
//!
//! The tour is a short dismissable card over the canvas: Add Node, Run, the gallery and the models.
//! It shows once (a marker file under the data directory records that it was seen) and Help > Take
//! the Tour opens it again.
//!
//! Mounts: `install` runs once at start-up (register actions and key handlers there) and
//! `menu_items` adds rows to the menu named by the section (`crate::mounts`).

use std::path::PathBuf;

use gpui_kit::prelude::FluentBuilder;
use gpui_kit::*;
use graft_tokens as tk;

use crate::{layout_store, mounts::Section, theme, widgets};

actions!(graft, [ShowTour]);

/// Each step: a title and one or two sentences.
const STEPS: [(&str, &str); 4] = [
    (
        "Add a node",
        "Press Space or Shift+A on the canvas, or choose Graph > Add Node, to search every node. Drag from a socket to connect two nodes.",
    ),
    (
        "Run the graph",
        "Press Ctrl+Enter (Cmd+Enter on macOS) or use the Run menu. Progress shows on the nodes and in the queue, and Ctrl+. cancels.",
    ),
    (
        "Find your results",
        "Finished images, video and audio collect in the gallery in the sidebar. Open one to view it, reuse it or drag it back onto the canvas.",
    ),
    (
        "Get models",
        "Press Ctrl+5 for the Models panel to see what is installed and download more. Help > Take the Tour shows this again.",
    ),
];

/// Where the tour stands: the step on screen (`None` = closed) and the marker file.
struct Tour {
    step: Option<usize>,
    marker: PathBuf,
}

impl Global for Tour {}

fn marker_path() -> PathBuf {
    layout_store::resolve_data_dir(None)
        .join("ui")
        .join("tour-seen")
}

fn mark_seen(tour: &Tour) {
    if let Some(dir) = tour.marker.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = std::fs::write(&tour.marker, b"1") {
        tracing::warn!("could not record that the tour was seen: {e}");
    }
}

pub(crate) fn install(cx: &mut App) {
    let marker = marker_path();
    let skip = std::env::var_os("GRAFT_NO_TOUR").is_some();
    let step = (!skip && !marker.exists()).then_some(0);
    cx.set_global(Tour { step, marker });
    cx.on_action(|_: &ShowTour, cx| {
        cx.global_mut::<Tour>().step = Some(0);
        cx.refresh_windows();
    });
}

pub(crate) fn menu_items(section: Section) -> Vec<MenuItem> {
    match section {
        Section::Help => vec![MenuItem::action("Take the Tour", ShowTour)],
        _ => Vec::new(),
    }
}

fn set_step(step: Option<usize>, cx: &mut App) {
    let tour = cx.global_mut::<Tour>();
    tour.step = step;
    if step.is_none() {
        mark_seen(tour);
    }
    cx.refresh_windows();
}

fn button(
    id: &'static str,
    label: &'static str,
    primary: bool,
    on: impl Fn(&mut App) + 'static,
) -> Stateful<Div> {
    let (ink, fill) = if primary {
        (tk::ColorRole::OnAccent, tk::ColorRole::Accent)
    } else {
        (tk::ColorRole::Muted, tk::ColorRole::Field)
    };
    div()
        .id(id)
        .cursor_pointer()
        .px(theme::px_space(tk::Space::M))
        .py(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .bg(theme::color(fill))
        .text_color(theme::color(ink))
        .child(label)
        .on_click(move |_, _, cx| on(cx))
}

/// A dismissable overlay over the canvas (the first-run tour). The shell draws it above the canvas; `None` draws nothing.
pub(crate) fn overlay(_window: &mut Window, cx: &mut App) -> Option<AnyElement> {
    let step = cx.try_global::<Tour>()?.step?;
    let (title, text) = STEPS[step.min(STEPS.len() - 1)];
    let last = step + 1 >= STEPS.len();
    let body = div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::M))
        .child(widgets::section_title(title))
        .child(
            div()
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(format!("{} of {}", step + 1, STEPS.len())),
                )
                .child(
                    div()
                        .flex()
                        .gap(theme::px_space(tk::Space::S))
                        .child(button(
                            "tour-skip",
                            if last { "Close" } else { "Skip" },
                            false,
                            |cx| set_step(None, cx),
                        ))
                        .when(!last, |d| {
                            d.child(button("tour-next", "Next", true, move |cx| {
                                set_step(Some(step + 1), cx)
                            }))
                        }),
                ),
        );
    Some(widgets::modal("tour", 1.4, body).into_any_element())
}
