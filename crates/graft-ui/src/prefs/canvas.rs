//! Preferences > Canvas: wires and the grid, the widgets over the canvas and where they are, and what typing and the
//! Workflows panel do (the same settings as the View menu).

use gpui_kit::*;

use super::PrefsWindow;
use super::rows::{Choice, Row, Section, choice, section};
use crate::canvas::WireStyle;
use crate::canvas::run_dock::RunDock;
use crate::canvas::settings::CanvasSettings;

impl PrefsWindow {
    fn change_canvas(&mut self, row: &'static str, cx: &mut Context<Self>, f: impl FnOnce(&mut CanvasSettings)) {
        let mut s = self.canvas.read(cx).canvas_settings();
        f(&mut s);
        let kept = self.canvas.update(cx, |c, cx| c.set_canvas_settings(s, cx));
        self.done(row, kept, cx);
    }

    /// A row with a switch for one canvas setting.
    fn canvas_switch(&self, id: &'static str, title: &'static str, about: &'static str, get: fn(&CanvasSettings) -> bool, set: fn(&mut CanvasSettings, bool), cx: &Context<Self>) -> Row {
        let (on, default) = (get(&self.canvas_seen), get(&CanvasSettings::default()));
        self.row(id, title, about, cx)
            .switch(on, move |this, on, cx| this.change_canvas(id, cx, |s| set(s, on)))
            .reset(on != default, move |this, _, cx| this.change_canvas(id, cx, |s| set(s, default)))
    }

    pub(super) fn canvas_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let (s, default) = (self.canvas_seen, CanvasSettings::default());
        let place = |p: RunDock, now: RunDock, offered: bool| Choice { label: p.label().into(), on: p == now, offered };
        let drawing = [
            self.row("wire-style", "Wire style", "How the connections between nodes are drawn.", cx)
                .words("link noodle spline straight angled connection")
                .dropdown(WireStyle::ALL.into_iter().map(|w| choice(w.label(), w == s.wire_style)).collect(), |this, i, cx| this.change_canvas("wire-style", cx, |s| s.wire_style = WireStyle::ALL[i]))
                .reset(s.wire_style != default.wire_style, move |this, _, cx| this.change_canvas("wire-style", cx, |s| s.wire_style = default.wire_style)),
            self.canvas_switch("grid", "Show the grid", "Dots behind the nodes.", |s| s.show_grid, |s, on| s.show_grid = on, cx).words("dots background"),
            self.canvas_switch("living-wires", "Living wires", "While a workflow runs, dashes show where a node gets its data from and a pulse shows where its result goes.", |s| s.living_wires, |s, on| s.living_wires = on, cx)
                .words("animate animation motion flow connection noodle glow"),
            self.canvas_switch("snap", "Snap to the grid", "Nodes and frames land on the grid when you move them. Alt ignores it while dragging.", |s| s.snap_to_grid, |s, on| s.snap_to_grid = on, cx).words("align magnet"),
        ];
        let widgets = [
            self.canvas_switch("run-widget", "Run widget", "Run, the number of runs and the Run menu, on the canvas.", |s| s.run_widget_shown, CanvasSettings::set_run_shown, cx).words("show hide play button queue"),
            self.row("run-widget-place", "Run widget position", "An edge or a corner of the canvas. You can also drag it there.", cx)
                .words("place corner move")
                .dropdown(RunDock::ALL.into_iter().map(|p| place(p, s.run_widget, s.run_place_offered(p))).collect(), |this, i, cx| {
                    this.change_canvas("run-widget-place", cx, |s| {
                        s.set_run_place(RunDock::ALL[i]);
                    })
                })
                .reset(s.run_widget != default.run_widget, move |this, _, cx| {
                    this.change_canvas("run-widget-place", cx, |s| {
                        s.set_run_place(default.run_widget);
                    })
                }),
            self.canvas_switch("minimap", "Minimap", "The whole workflow in small, with what runs and what failed. In a canvas with little room it folds into its button.", |s| s.minimap, CanvasSettings::set_minimap_shown, cx).words("show hide overview map"),
            self.row("minimap-place", "Minimap position", "The corner for the minimap and the zoom controls. The corner the Run widget is in cannot be chosen.", cx)
                .words("place corner move controls zoom")
                .dropdown(RunDock::CORNERS.into_iter().map(|p| place(p, s.minimap_place, s.group_place_offered(p))).collect(), |this, i, cx| {
                    this.change_canvas("minimap-place", cx, |s| {
                        s.set_group_place(RunDock::CORNERS[i]);
                    })
                })
                .reset(s.minimap_place != default.minimap_place, move |this, _, cx| {
                    this.change_canvas("minimap-place", cx, |s| {
                        s.set_group_place(default.minimap_place);
                    })
                }),
            self.canvas_switch("canvas-controls", "Zoom controls", "Snap to Grid, Fit and the zoom, under the minimap.", |s| s.controls_shown, CanvasSettings::set_controls_shown, cx).words("show hide zoom fit bar"),
        ];
        let editing = [
            self.canvas_switch("prompt-complete", "Suggest while typing a prompt", "Embeddings, wildcards and LoRAs by name.", |s| s.prompt_complete, |s, on| s.prompt_complete = on, cx).words("autocomplete completion suggestions"),
            self.canvas_switch("preview-tabs", "Preview workflows", "A single click in the Workflows panel shows a workflow in one tab that the next click reuses.", |s| s.preview_tabs, |s, on| s.preview_tabs = on, cx)
                .words("tab single click open"),
        ];
        vec![section("Drawing", drawing), section("Widgets", widgets), section("Prompts and tabs", editing)]
    }
}
