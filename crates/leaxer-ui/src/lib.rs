//! The native UI on gpui-kit. Draws and turns input into edit operations; it never owns graph state
//! (the core session does). Panels: graph canvas, outputs (viewer/gallery/compare), inspector,
//! queue, model browser, log console; app mode. See `docs/PLAN.md` lane "app".

use gpui_kit::*;
use leaxer_core::LocalEngine;
use leaxer_tokens as tk;
use std::sync::Arc;

pub mod theme;

/// The root view. The app lane replaces the placeholder with the dock layout.
pub struct Shell {
    /// `None` only for the engine-less shell used before the engine lands (A1–A4 evidence).
    pub engine: Option<Arc<LocalEngine>>,
}

impl Render for Shell {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(theme::color(tk::ColorRole::Background))
            .text_color(theme::color(tk::ColorRole::Muted))
            .child("Leaxer")
    }
}

/// Open the main window on `engine` and run the event loop. Blocks until the app quits.
///
/// The binary (`crates/leaxer`, M3) builds the `LocalEngine` and the `IpcServer` and calls this with
/// `Some`; until M3 lands the app lane launches through `examples/dev_app.rs`, which builds the engine
/// itself (or passes `None` with `--no-engine` before K7). The UI never constructs an engine.
pub fn run(engine: Option<Arc<LocalEngine>>) {
    gpui_kit::application().with_assets(gpui_kit::assets::Assets).run(|cx: &mut App| {
        gpui_kit::init(cx);
        theme::apply(cx);
        let bounds = Bounds::centered(
            None,
            size(px(tk::window::DEFAULT_WIDTH), px(tk::window::DEFAULT_HEIGHT)),
            cx,
        );
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(tk::window::MIN_WIDTH), px(tk::window::MIN_HEIGHT))),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, |_, cx| cx.new(|_| Shell { engine })).detach_and_log_err(cx);
    });
}
