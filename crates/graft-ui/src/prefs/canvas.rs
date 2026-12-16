//! Preferences > Canvas: the wire style, minimap, snapping and grid (the same settings as the View menu),
//! with Reset to Defaults.

use gpui_kit::*;
use graft_tokens as tk;

use super::ui::{group, heading, row, segment, switch, text_button};
use super::PrefsWindow;
use crate::canvas::settings::CanvasSettings;
use crate::canvas::WireStyle;
use crate::theme;

impl PrefsWindow {
    fn change_canvas(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut CanvasSettings)) {
        let mut s = self.canvas.read(cx).canvas_settings();
        f(&mut s);
        self.canvas.update(cx, |c, cx| c.set_canvas_settings(s, cx));
        self.say("Saved.", tk::ColorRole::Ok, cx);
    }

    pub(super) fn canvas_page(&mut self, cx: &mut Context<Self>) -> Div {
        let s = self.canvas.read(cx).canvas_settings();
        let mut wires = div().flex().gap(theme::px_space(tk::Space::Xxs));
        for (i, style) in WireStyle::ALL.into_iter().enumerate() {
            wires = wires.child(segment(("prefs-wire", i), style.label(), s.wire_style == style).on_click(cx.listener(move |this, _, _, cx| this.change_canvas(cx, |s| s.wire_style = style))));
        }
        let toggle = |id: &'static str, on: bool, label: &'static str, cx: &mut Context<Self>, f: fn(&mut CanvasSettings)| {
            switch(id, on, label).on_click(cx.listener(move |this, _, _, cx| this.change_canvas(cx, f)))
        };
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Canvas", ""))
            .child(
                group("Drawing")
                    .child(row("Wire style", wires))
                    .child(toggle("prefs-minimap", s.minimap, "Show the minimap", cx, |s| s.minimap = !s.minimap))
                    .child(toggle("prefs-grid", s.show_grid, "Show the grid", cx, |s| s.show_grid = !s.show_grid))
                    .child(toggle("prefs-snap", s.snap_to_grid, "Snap nodes to the grid", cx, |s| s.snap_to_grid = !s.snap_to_grid)),
            )
            .child(group("Prompts").child(toggle("prefs-prompt-complete", s.prompt_complete, "Suggest embeddings, wildcards and LoRAs while typing", cx, |s| s.prompt_complete = !s.prompt_complete)))
            .child(group("Workflow tabs").child(toggle("prefs-preview-tabs", s.preview_tabs, "Preview a workflow with a single click in the Workflows panel", cx, |s| s.preview_tabs = !s.preview_tabs)))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(text_button("prefs-canvas-reset", "Reset to Defaults", false, s != CanvasSettings::default()).on_click(cx.listener(|this, _, _, cx| this.change_canvas(cx, |s| *s = CanvasSettings::default())))),
            )
    }
}
