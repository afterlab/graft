//! The running-node segment of the status bar: the node's name and step, a thin progress bar and the
//! ETA. Clicking it pans the canvas to the node.

use gpui_kit::*;
use graft_tokens::activity::{self as act, ActivityPhase};
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space};

use super::board::Running;
use crate::canvas::duration_text;
use crate::chrome::status_text;
use crate::icons::{Icon, icon};
use crate::theme::{self, px_radius, px_size, px_space};

/// The status bar's warning when the built-in node packs were not found; a click opens the Log, which
/// names the folders searched.
pub fn packs_missing() -> Stateful<Div> {
    crate::chrome::status_item("packs-missing")
        .tooltip(|window, cx| {
            gpui_kit::component::tooltip::Tooltip::new(
                "Only the Rust nodes loaded. The Log says where Graft looked.",
            )
            .build(window, cx)
        })
        .on_click(|_, window, cx| window.dispatch_action(Box::new(crate::actions::ShowLog), cx))
        .child(icon(Icon::Warning, Size::IconSmall, ColorRole::Warn))
        .child(status_text("Built-in nodes not found").text_color(theme::color(ColorRole::Warn)))
}

/// What a running node is doing: "decode 3/10" or "step 3/10" with a step count, else its activity,
/// else "running" (a node that just started reports no activity yet).
pub fn running_words(step: u32, total: u32, activity: &str) -> String {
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

/// The clickable segment: pulse dot, text, bar, ETA, and "+N queued" when more jobs wait.
pub fn running_segment(
    r: &Running,
    title: &str,
    waiting: usize,
    on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let accent = theme::color(act::phase_role(ActivityPhase::Running));
    let frac = if r.total > 0 {
        (r.step as f32 / r.total as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let bar = div()
        .w(px_size(Size::StatusProgressWidth))
        .h(px_size(Size::StatusProgressHeight))
        .rounded(px_radius(Radius::Small))
        .bg(accent.opacity(act::PROGRESS_TRACK_ALPHA))
        .child(
            div()
                .h_full()
                .w(relative(frac))
                .rounded(px_radius(Radius::Small))
                .bg(accent),
        );
    div()
        .id("status-running")
        .min_w_0()
        .overflow_hidden()
        .flex()
        .items_center()
        .gap(px_space(Space::S))
        .cursor_pointer()
        .child(icon(Icon::Play, Size::IconSmall, ColorRole::AccentHover))
        .child(
            crate::chrome::status_text_shrink(running_text(r, title))
                .text_color(theme::color(ColorRole::Foreground)),
        )
        .child(bar)
        .children(
            r.eta_ms
                .map(|ms| crate::chrome::status_value(format!("~{}", duration_text(ms)))),
        )
        .children((waiting > 0).then(|| {
            status_text(format!("+{waiting} queued")).text_color(theme::color(tk::ColorRole::Warn))
        }))
        .on_click(on_click)
}
