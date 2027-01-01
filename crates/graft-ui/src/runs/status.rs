//! The running-node segment of the status bar: the node's name and step, a thin progress bar and the
//! ETA. Clicking it pans the canvas to the node.

use gpui_kit::*;
use graft_tokens::{ColorRole, Radius, Size, Space};

use super::board::Running;
use crate::chrome::status_text;
use crate::icons::{Icon, icon};
use crate::theme::{self, px_radius, px_size, px_space};

/// The status bar's warning when the built-in node packs were not found; a click opens the Log, which
/// names the folders searched.
pub fn packs_missing() -> Stateful<Div> {
    crate::chrome::status_item("packs-missing")
        .tooltip(|window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(
                "Most nodes cannot load. Your workflows keep them. Press to repair; the Log says where Graft looked.",
            )
            .build(window, cx)
        })
        .on_click(|_, window, cx| window.dispatch_action(Box::new(crate::actions::RepairPython), cx))
        .child(crate::chrome::status_note(
            Icon::Warning,
            crate::repair::PARTS_MISSING,
            true,
        ))
}

/// What a running node is doing: "decode 3/10" or "step 3/10" with a step count, else its activity,
/// else "running" (a node that just started reports no activity yet).
pub fn running_words(step: u32, total: u32, activity: &str) -> String {
    // What a run does before its own work: the engine says "start" while a worker starts, the worker "load" (the
    // Assistant also "place") while a model is read or moved to the card.
    let activity = match activity {
        "start" => return "Starting Python".to_owned(),
        "load" | "place" => "loading",
        other => other,
    };
    match (total > 1, activity.is_empty()) {
        (true, true) => format!("step {step}/{total}"),
        (true, false) => format!("{activity} {step}/{total}"),
        (false, true) => "running".to_owned(),
        (false, false) => activity.to_owned(),
    }
}

/// "Sampler · step 12/28" (or its activity when it has no step count), the ETA, and the bar.
pub fn running_text(r: &Running, title: &str) -> String {
    format!("{title} · {}", running_words(r.step, r.total, &r.activity))
}

/// What the segment says.
#[derive(Clone, Debug, PartialEq)]
pub struct RunSegment {
    pub text: String,
    /// The bar; none for Run Until Cancelled, which has no end.
    pub fraction: Option<f32>,
    pub left: Option<String>,
    /// The jobs behind this one, or behind its batch.
    pub queued: usize,
}

/// The clickable segment: glyph, text, bar, the time left, and "+N queued" when more jobs wait.
pub fn running_segment(
    now: RunSegment,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let bar = |fraction: f32| {
        div()
            .flex_none()
            .w(px_size(Size::StatusProgressWidth))
            .h(px_size(Size::StatusProgressHeight))
            .rounded(px_radius(Radius::Small))
            .bg(theme::color(ColorRole::ChromeLit))
            .child(
                div()
                    .h_full()
                    .w(relative(fraction.clamp(0.0, 1.0)))
                    .rounded(px_radius(Radius::Small))
                    .bg(theme::color(ColorRole::Foreground)),
            )
    };
    div()
        .id("status-running")
        .min_w_0()
        .overflow_hidden()
        .flex()
        .items_center()
        .gap(px_space(Space::S))
        .cursor_pointer()
        .child(icon(Icon::Play, Size::IconSmall, ColorRole::Foreground))
        .child(
            crate::chrome::status_text_shrink(now.text)
                .text_color(theme::color(ColorRole::Foreground)),
        )
        .children(now.fraction.map(bar))
        .children(now.left.map(crate::chrome::status_value))
        .children((now.queued > 0).then(|| status_text(format!("+{} queued", now.queued))))
        .on_click(on_click)
}
