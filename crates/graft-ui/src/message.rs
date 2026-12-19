//! A small window with one message, for an app that failed before its own window: on Linux a program
//! started from the menu has no console to print to.

use gpui_kit::*;
use graft_tokens as tk;

use crate::theme::{self, StyledExt};
use crate::widgets::text_button;

struct Message {
    text: SharedString,
    focus: FocusHandle,
}

impl Render for Message {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .p(theme::px_space(tk::Space::L))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .on_key_down(|e, _, cx| {
                if matches!(e.keystroke.key.as_str(), "escape" | "enter") {
                    cx.quit();
                }
            })
            .child(
                div()
                    .type_role(tk::TypeRole::Title)
                    .child("Graft could not start"),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .type_role(tk::TypeRole::Ui)
                    .child(self.text.clone()),
            )
            .child(div().flex().justify_end().child(
                text_button("message-close", "Close", true, true).on_click(|_, _, cx| cx.quit()),
            ))
    }
}

/// Shows `text` and returns once the window is closed. Call it instead of [`crate::run_with`], not after it.
pub fn show_start_failure(text: &str) {
    let text: SharedString = text.to_owned().into();
    gpui_kit::application()
        .with_assets(crate::assets::AppAssets)
        .run(move |cx: &mut App| {
            if let Err(e) = crate::assets::register_fonts(cx) {
                tracing::error!("could not register the vendored fonts: {e}");
            }
            gpui_kit::init(cx);
            theme::apply(cx);
            cx.on_window_closed(|cx, _| cx.quit()).detach();
            let area = size(px(tk::dock::DIALOG_WIDTH), px(tk::dock::DIALOG_WIDTH * 0.4));
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, area, cx))),
                app_id: Some("graft".into()),
                titlebar: Some(TitlebarOptions {
                    title: Some(crate::about::PRODUCT.into()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let opened = gpui_kit::open_window(options, cx, move |window, cx| {
                cx.new(|cx| {
                    let focus = cx.focus_handle();
                    window.focus(&focus, cx);
                    Message { text, focus }
                })
            });
            cx.spawn(async move |cx| {
                if let Err(e) = opened.await {
                    tracing::error!("could not show the message: {e}");
                    let _ = cx.update(|cx| cx.quit());
                }
            })
            .detach();
        });
}
