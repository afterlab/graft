//! The window's message with something to press: what was just done and its way back ("Moved a.png to the trash. Undo"),
//! or what went wrong and where to go from there. One at a time, over whatever is on screen, for a few seconds.

use gpui_kit::*;
use graft_tokens as tk;
use std::rc::Rc;

use crate::bridge::Severity;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::viewer::ui::text_button;

type Act = Rc<dyn Fn(&mut Window, &mut App)>;

/// One button of a message.
#[derive(Clone)]
pub struct Action {
    label: SharedString,
    run: Act,
}

impl Action {
    pub fn new(
        label: impl Into<SharedString>,
        run: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Self {
        Self {
            label: label.into(),
            run: Rc::new(run),
        }
    }
}

#[derive(Clone)]
struct Snack {
    severity: Severity,
    text: SharedString,
    actions: Vec<Action>,
}

#[derive(Default)]
struct Current {
    shown: Option<Snack>,
    /// Counts the messages: a timer only takes its own away.
    serial: u64,
}

impl Global for Current {}

/// Shows `text` with `actions` in place of the message before it. One with buttons stays three times as long.
pub fn show(severity: Severity, text: impl Into<SharedString>, actions: Vec<Action>, cx: &mut App) {
    let text = text.into();
    tracing::info!(target: "graft_ui::snack", "{text}");
    let stays = if actions.is_empty() {
        tk::timing::TOAST
    } else {
        tk::timing::TOAST * 3
    };
    let current = cx.default_global::<Current>();
    current.serial += 1;
    current.shown = Some(Snack {
        severity,
        text,
        actions,
    });
    let serial = current.serial;
    cx.refresh_windows();
    cx.spawn(async move |cx| {
        cx.background_executor().timer(stays).await;
        cx.update(|cx| {
            if cx.default_global::<Current>().serial == serial {
                hide(cx);
            }
        });
    })
    .detach();
}

/// Takes the message away.
pub fn hide(cx: &mut App) {
    if cx.default_global::<Current>().shown.take().is_some() {
        cx.refresh_windows();
    }
}

/// Whether the message on screen begins with `text`.
pub fn says(text: &str, cx: &App) -> bool {
    let shown = cx.try_global::<Current>().and_then(|c| c.shown.as_ref());
    shown.is_some_and(|s| s.text.starts_with(text))
}

/// The message on screen and its buttons, for the tests.
#[cfg(test)]
pub fn shown(cx: &App) -> Option<(String, Vec<String>)> {
    let snack = cx.try_global::<Current>()?.shown.as_ref()?;
    Some((
        snack.text.to_string(),
        snack.actions.iter().map(|a| a.label.to_string()).collect(),
    ))
}

/// Presses the button called `label`, as a click does; false when there is none.
#[cfg(test)]
pub fn press(label: &str, window: &mut Window, cx: &mut App) -> bool {
    let snack = cx.try_global::<Current>().and_then(|c| c.shown.clone());
    let act = snack.and_then(|s| s.actions.into_iter().find(|a| a.label == label));
    act.map(|a| run(&a, window, cx)).is_some()
}

fn run(action: &Action, window: &mut Window, cx: &mut App) {
    hide(cx);
    (action.run)(window, cx);
}

/// The message, for the shell to draw at the bottom of the window; `lift`: how far above the status bar (over the widgets
/// of the canvas).
pub fn overlay(lift: Pixels, cx: &App) -> Option<AnyElement> {
    let snack = cx.try_global::<Current>()?.shown.clone()?;
    let (glyph, ink) = match snack.severity {
        Severity::Info | Severity::Debug => (Icon::Info, tk::ColorRole::Muted),
        Severity::Warn => (Icon::Warning, tk::ColorRole::Warn),
        Severity::Error => (Icon::ErrorCircle, tk::ColorRole::Error),
    };
    let buttons = snack.actions.into_iter().enumerate().map(|(i, action)| {
        text_button(("snack-act", i), action.label.clone(), false, true)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .on_click(move |_, window, cx| run(&action, window, cx))
    });
    let body = div()
        .id("snack")
        .debug_selector(|| "snack".into())
        .occlude()
        .max_w_full()
        .px(theme::px_space(tk::Space::M))
        .py(theme::px_space(tk::Space::S))
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .bg(theme::color(tk::ColorRole::SurfaceRaised))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .elevation(tk::Elevation::Popup)
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(div().flex_none().child(icon(glyph, tk::Size::Icon, ink)))
        .child(div().min_w_0().child(snack.text))
        .children(buttons)
        .child(
            icon_button("snack-close", Icon::Close, false, true)
                .aria_label("Close")
                .on_click(|_, _, cx| hide(cx)),
        );
    let bottom = crate::chrome::status_bar_height() + lift;
    let place = div()
        .absolute()
        .left_0()
        .right_0()
        .bottom(bottom)
        .px(theme::px_space(tk::Space::M))
        .flex()
        .justify_center()
        .child(body);
    Some(deferred(place).with_priority(8).into_any_element())
}
