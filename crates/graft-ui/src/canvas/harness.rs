//! The development examples' canvas harness (`--features dev`, never in the shipped app): the
//! synthetic fixture, the frame-time overlay (Ctrl+Alt+F) with its automatic pan and once-a-second
//! log, the edit history list (Ctrl+H), and the probes that evidence scripts read from stdout.

use gpui_kit::*;
use graft_tokens as tk;
use std::time::Instant;

use super::controls::Key;
use super::geometry;
use super::gesture::Gesture;
use super::probe;
use super::view::CanvasView;
use super::viewport::{Lod, Viewport};
use crate::actions;

/// What the dev launcher's flags switch on.
#[derive(Clone, Debug, Default)]
pub struct Harness {
    /// Open the synthetic fixture with this many nodes.
    pub fixture: Option<usize>,
    /// Show the frame-time overlay from the start (also Ctrl+Alt+F).
    pub overlay: bool,
    /// Show the history list from the start (also Ctrl+H).
    pub history: bool,
    /// Pan continuously (overlay readings while the view moves).
    pub auto_pan: bool,
    /// Print the overlay readings to stdout once a second.
    pub frame_log: bool,
    /// Print screen positions of nodes, sockets, links and probed controls, and every gesture,
    /// selection, edit, value and focus change.
    pub probe: bool,
}

/// What the harness keeps between frames.
#[derive(Default)]
pub struct HarnessState {
    /// When the canvas began this frame: the overlay's "canvas" time.
    pub started: Option<Instant>,
    pan_origin: Option<(Instant, Point<f32>)>,
    probed: Option<(Bounds<Pixels>, Viewport, u64, u64)>,
    /// Preview images released from the atlas so far.
    pub released: usize,
}

impl HarnessState {
    pub fn new(_: &Harness) -> Self {
        Self::default()
    }
}

impl CanvasView {
    /// Before the cards: the automatic pan (a circle around the starting centre at a constant screen
    /// speed) and, once per still view, the probe printout of what is on screen.
    pub(super) fn harness_frame(&mut self, bounds: Option<Bounds<Pixels>>) {
        if self.options.harness.auto_pan {
            let (start, origin) = *self.harness.pan_origin.get_or_insert((Instant::now(), self.viewport.center));
            let radius = tk::canvas::LAYOUT_COLUMN_SPAN;
            let angle = start.elapsed().as_secs_f32() * tk::canvas::AUTO_PAN_SPEED / (radius * self.viewport.zoom);
            self.viewport.center = point(origin.x + radius * (angle.cos() - 1.0), origin.y + radius * angle.sin());
        }
        let Some(b) = bounds else { return };
        let seen = Some((b, self.viewport, self.editor.revision(), self.shared.generation.get()));
        if !self.options.harness.probe || !matches!(self.gesture, Gesture::Idle) || self.harness.probed == seen {
            return;
        }
        self.harness.probed = seen;
        let graph = self.shared.graph.borrow();
        probe::print(&graph, &self.viewport, b, self.options.widgets, self.wire_shape());
        let vis = self.viewport.visible(b);
        let visible: Vec<u32> = self.shared.nodes.query(vis).into_iter().filter(|i| geometry::node_bounds(&graph.nodes[*i as usize]).intersects(&vis)).collect();
        probe::nodes(&graph, &visible, &self.viewport, b, self.wire_shape());
    }

    /// Ctrl+Alt+F (the frame-time overlay).
    pub(super) fn harness_actions(&self, root: Stateful<Div>, cx: &mut Context<Self>) -> Stateful<Div> {
        root.on_action(cx.listener(|this, _: &actions::ToggleFrameOverlay, _, cx| {
            this.options.harness.overlay = !this.options.harness.overlay;
            cx.notify();
        }))
    }

    /// The focused card field changed (`before`: the one seen last).
    pub(super) fn probe_focus(&self, focused: Option<Key>, before: Option<Option<Key>>) {
        if self.options.harness.probe && before.is_none_or(|before| before != focused) {
            probe::focus(&self.shared.graph.borrow(), focused, before.flatten(), &self.widgets);
        }
    }

    /// After the canvas painted: the overlay's readings, the overlay itself, the frame log and the automatic
    /// pan's next frame.
    pub(super) fn harness_painted(&mut self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let harness = &self.options.harness;
        if harness.auto_pan {
            let canvas = cx.entity_id();
            window.on_next_frame(move |_, cx| cx.notify(canvas));
        }
        let mut stats = self.shared.stats.borrow_mut();
        let graph = self.shared.graph.borrow();
        stats.counts.nodes = self.shared.painted.borrow().nodes.len();
        stats.counts.nodes_total = graph.nodes.len();
        stats.counts.wires = self.shared.drawn_wires.borrow().len();
        stats.counts.wires_total = graph.wires.len();
        stats.zoom = self.viewport.zoom;
        stats.lod = Some(Lod::for_zoom(self.viewport.zoom));
        if harness.overlay {
            stats.paint(window, cx, bounds);
        }
        stats.record(self.harness.started.unwrap_or_else(Instant::now));
        if harness.frame_log {
            stats.maybe_log();
        }
    }
}
