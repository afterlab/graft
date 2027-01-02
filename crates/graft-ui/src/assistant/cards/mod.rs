//! The cards of the chat that ask something or show work: the question of a download, a setup or a node that sends
//! something out, the list of what a workflow needs, the progress of getting it, and the run with its results.
//!
//! | Module | Role |
//! |---|---|
//! | `ask` | the words of a question (pure) |
//! | `question` | a question as a card, and its answer |
//! | `plan` | "Install what this workflow needs": the list, with ticks, another size, licences, total and free space |
//! | `progress` | the progress of that: Pause, Resume, Cancel, Retry, "Ready to run" with Run |
//! | `run` | a run with its step, its pictures and its other results |

pub(super) mod ask;
pub(crate) mod asset;
mod plan;
mod progress;
mod question;
mod run;

pub(super) use asset::card as asset;
pub(super) use plan::Choices;
pub(super) use progress::progress;
pub(super) use question::question;
pub(super) use run::run;

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::collections::HashMap;

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};

/// What the cards remember beside the chat: what the user ticked, what was answered, where the keyboard goes.
pub(super) struct Cards {
    /// The list of a plan, as the user changed it, by the question's id.
    pub(super) plans: HashMap<String, Choices>,
    /// "Do not ask again", by the question's id.
    pub(super) remember: std::collections::HashSet<String>,
    /// What was answered in the chat: the sentence left under the tool that asked, by (turn, part).
    pub(super) answered: HashMap<(String, usize), String>,
    /// The card that asks takes the keyboard when a question comes.
    pub(super) focus: FocusHandle,
    pub(super) focused: Option<String>,
    /// An answer was given: the keyboard goes back to the box at the next draw.
    pub(super) refocus: bool,
    /// What the cards of the runs under way show.
    runs: Vec<run::Now>,
    /// Looks at which chat works, for the tab's mark and the status bar's button, while one does.
    pub(super) work: Option<Task<()>>,
}

impl Cards {
    pub(super) fn new(cx: &mut App) -> Self {
        Self {
            plans: HashMap::new(),
            remember: Default::default(),
            answered: HashMap::new(),
            // Among its buttons, which Tab goes to from here.
            focus: cx.focus_handle().tab_index(1).tab_stop(false),
            focused: None,
            refocus: false,
            runs: Vec::new(),
            work: None,
        }
    }
}

/// A card that asks or shows work: a column in a quiet frame.
pub(super) fn frame() -> Div {
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .py(theme::px_space(tk::Space::M))
        .px(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Foreground))
}

/// The first line of a card: an icon and what it is about.
pub(super) fn head(glyph: Icon, ink: tk::ColorRole, title: impl Into<SharedString>) -> Div {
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
                .type_role(tk::TypeRole::Title)
                .child(div().w_full().min_w_0().child(title.into())),
        )
}

/// A label and its value under a card's title.
pub(super) fn fact(label: &str, value: impl Into<SharedString>) -> Div {
    div()
        .w_full()
        .flex()
        .flex_wrap()
        .items_start()
        .gap_x(theme::px_space(tk::Space::S))
        .pl(theme::px_space(tk::Space::Gutter))
        .child(
            div()
                .w(theme::px_size(tk::Size::ChatDetailLabel))
                .flex_none()
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(label.to_owned()),
        )
        .child(beside(value))
}

/// What stands beside a label; under it where a word or two would fill the line (a narrow panel at 200 %).
pub(in crate::assistant) fn beside(value: impl Into<SharedString>) -> Div {
    div()
        .flex_1()
        .min_w(theme::px_size(tk::Size::ChatDetailLabel))
        .child(value.into())
}

/// A sentence under a card's title, muted.
pub(super) fn note(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div()
        .w_full()
        .pl(theme::px_space(tk::Space::Gutter))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(ink))
        .child(text.into())
}

/// The buttons of a card, under it or beside its sentence when there is room.
pub(super) fn buttons() -> Div {
    div()
        .w_full()
        .flex()
        .flex_wrap()
        .justify_end()
        .gap(theme::px_space(tk::Space::Xs))
        .pt(theme::px_space(tk::Space::Xxs))
}

/// The answer the card is for, when it takes something away.
pub(super) fn danger(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Stateful<Div> {
    button(id, label, false)
        .bg(theme::color(tk::ColorRole::SurfaceRaised))
        .border_color(theme::color(tk::ColorRole::Error))
        .text_color(theme::color(tk::ColorRole::Error))
}

/// A button with words of any length. `main`: the answer the card is for.
pub(super) fn button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    main: bool,
) -> Stateful<Div> {
    let label: SharedString = label.into();
    let (fill, ink, edge) = match main {
        true => (
            tk::ColorRole::Accent,
            tk::ColorRole::OnAccent,
            tk::ColorRole::Accent,
        ),
        false => (
            tk::ColorRole::Surface,
            tk::ColorRole::Foreground,
            tk::ColorRole::Border,
        ),
    };
    div()
        .id(id)
        .role(Role::Button)
        .aria_label(label.clone())
        .tab_index(1)
        .h(theme::px_size(tk::Size::ChatAction))
        .flex_none()
        .flex()
        .items_center()
        .px(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(edge))
        .bg(theme::color(fill))
        .text_color(theme::color(ink))
        .cursor_pointer()
        .when(main, |b| {
            b.hover(|s| s.bg(theme::color(tk::ColorRole::AccentHover)))
        })
        .when(!main, |b| {
            b.hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
        })
        .focus_visible(move |s| {
            // On the blue button the edge of the others is hardly seen.
            s.border_color(theme::color(match main {
                true => tk::ColorRole::OnAccent,
                false => tk::ColorRole::BorderActive,
            }))
        })
        .type_role(tk::TypeRole::Ui)
        .child(label)
}

/// A number of bytes for a card: "11.4 GB".
pub(super) fn size(bytes: u64) -> String {
    graft_types::fs_util::size_label(bytes)
}

/// "5 min left", "40 s left": only when the speed is known.
pub(super) fn time_left(seconds: u64) -> String {
    match seconds {
        0..=59 => format!("{seconds} s left"),
        60..=3599 => format!("{} min left", seconds.div_ceil(60)),
        _ => format!(
            "{} h {} min left",
            seconds / 3600,
            (seconds % 3600).div_ceil(60) % 60
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::time_left;

    #[test]
    fn time_is_said_in_the_unit_that_fits() {
        assert_eq!(time_left(40), "40 s left");
        assert_eq!(time_left(61), "2 min left");
        assert_eq!(time_left(3600 + 600), "1 h 10 min left");
    }
}
