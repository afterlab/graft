//! What moves on the canvas: the glow of running nodes, the data on the wires, the sweep of a progress bar without a
//! step count, the fading mark of an agent's edit and the swelling ring of a refused Run. It is drawn in two passes,
//! under and over the cards, at the display's own pace with every place computed from the clock. Only these two
//! passes are redrawn while something moves (`layers`); with nothing moving in view, in a window nobody sees or
//! with reduced motion no frame is asked for.

use gpui_kit::*;
use graft_engine::RunEvent;
use graft_tokens as tk;
use graft_tokens::activity as act;
use std::time::{Duration, Instant};

use super::activity_paint;
use super::borders::{self, Marks};
use super::geometry;
use super::living::{Living, Track};
use super::model::{CanvasGraph, CanvasNode};
use super::paint;
use super::runinfo::Visual;
use super::runpaths;
use super::view::CanvasView;
use super::viewport::{Lod, Viewport};
use super::wires;
use crate::theme;

/// When the moving parts are drawn again.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Next {
    /// Nothing moves.
    #[default]
    Never,
    /// Nothing moves until then.
    At(Instant),
    /// Something is moving.
    Frame,
}

impl Next {
    fn sooner(&mut self, other: Next) {
        *self = match (*self, other) {
            (Next::Frame, _) | (_, Next::Frame) => Next::Frame,
            (Next::At(a), Next::At(b)) => Next::At(a.min(b)),
            (Next::Never, next) | (next, Next::Never) => next,
        };
    }
}

/// The view behind the moving parts: telling it to redraw redraws them and nothing else.
pub struct Moving {
    canvas: WeakEntity<CanvasView>,
    alarm: Option<(Instant, Task<()>)>,
    pace: Pace,
    /// The display was asked to tell of its next refresh.
    asked: bool,
}

/// How many refreshes of the display one redraw of what moves stays: one up to 60 Hz and a little above, more on a faster
/// display, so that it never takes much more than 60 redraws a second.
#[derive(Default)]
struct Pace {
    last: Option<Instant>,
    /// Refreshes in a row that came fast enough to leave some out, and the longest time between two of them.
    fast: u32,
    refresh: Duration,
    /// Refreshes since the last redraw, where the display tells of each one.
    left_out: u32,
}

impl Pace {
    /// So many fast refreshes in a row are no accident, such as one that follows a late one closely.
    const SURE: u32 = 8;

    /// Takes in the refresh at `now`, the next one after a redraw.
    fn learn(&mut self, now: Instant) {
        let gap = self.last.replace(now).map_or(Duration::MAX, |last| now - last);
        if self.fast >= Self::SURE && gap < act::MOTION_PACE * 10 {
            return;
        }
        if gap <= act::MOTION_PACE / 2 {
            self.fast += 1;
            self.refresh = self.refresh.max(gap);
        } else {
            (self.fast, self.refresh) = (0, Duration::ZERO);
        }
    }

    /// How many refreshes one redraw stays.
    fn stays(&self) -> u32 {
        if self.fast < Self::SURE { 1 } else { act::MOTION_PACE.div_duration_f32(self.refresh) as u32 }
    }

    /// Whether to redraw at this refresh, where the display tells of each one.
    fn due(&mut self) -> bool {
        self.left_out += 1;
        let due = self.left_out >= self.stays();
        if due {
            self.left_out = 0;
        }
        due
    }
}

impl Moving {
    pub fn new(canvas: WeakEntity<CanvasView>, _: &mut Context<Self>) -> Self {
        Self { canvas, alarm: None, pace: Pace::default(), asked: false }
    }

    /// Redraws with one of the display's next refreshes.
    fn ask(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if std::mem::replace(&mut self.asked, true) {
            return;
        }
        let this = cx.weak_entity();
        window.on_next_frame(move |window, cx| this.update(cx, |this, cx| this.refreshed(window, cx)).unwrap_or_default());
    }

    fn refreshed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.asked = false;
        self.pace.learn(Instant::now());
        // Wayland tells of a refresh only after a redraw: wait until the last one before the redraw has to be there.
        let left_out = self.pace.stays() - 1;
        if left_out > 0 && cx.compositor_name() == "Wayland" {
            self.asked = true;
            let wait = self.pace.refresh * left_out;
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(wait).await;
                this.update(cx, |this, cx| {
                    this.asked = false;
                    cx.notify();
                })
                .ok();
            })
            .detach();
        } else if self.pace.due() {
            cx.notify();
        } else {
            self.ask(window, cx);
        }
    }

    fn wake_at(&mut self, at: Instant, cx: &mut Context<Self>) {
        if self.alarm.as_ref().is_some_and(|(set, _)| *set == at) {
            return;
        }
        let wait = at.saturating_duration_since(Instant::now());
        let task = cx.spawn(async move |this, cx| {
            cx.background_executor().timer(wait).await;
            this.update(cx, |this, cx| {
                this.alarm = None;
                cx.notify();
            })
            .ok();
        });
        self.alarm = Some((at, task));
    }
}

impl Render for Moving {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        pass(self.canvas.clone(), CanvasView::paint_under_cards)
    }
}

/// An element over the whole canvas that only paints.
fn pass(canvas: WeakEntity<CanvasView>, paint: fn(&mut CanvasView, &mut Window, &mut Context<CanvasView>)) -> impl IntoElement {
    let draw = move |bounds: Bounds<Pixels>, (): (), window: &mut Window, cx: &mut App| {
        window.with_content_mask(Some(ContentMask { bounds }), |window| canvas.update(cx, |v, cx| paint(v, window, cx)).ok());
    };
    gpui_kit::canvas(|_, _, _| (), draw).absolute().size_full()
}

/// One stroked path through several lines (graph units).
fn strokes(window: &mut Window, lines: impl Iterator<Item = Vec<Point<f32>>>, width: Pixels, round: bool, ink: Hsla, vp: &Viewport, canvas: Bounds<Pixels>) {
    let line_cap = if round { LineCap::Round } else { LineCap::Butt };
    let mut path = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions { line_width: width.into(), line_cap, line_join: LineJoin::Round, ..StrokeOptions::default() }));
    let mut any = false;
    for line in lines {
        for (i, p) in line.into_iter().enumerate() {
            let p = vp.to_screen(p, canvas);
            if i == 0 { path.move_to(p) } else { path.line_to(p) }
            any = true;
        }
    }
    if any && let Ok(path) = path.build() {
        window.paint_path(path, ink);
    }
}

/// Where dashes start along a wire `length` long, `t` seconds into the run of the app.
fn dashes(length: f32, t: f64) -> impl Iterator<Item = f32> {
    let period = act::FLOW_DASH + act::FLOW_GAP;
    let first = ((t * f64::from(act::FLOW_SPEED)) % f64::from(period)) as f32 - period;
    (0..).map(move |i| first + i as f32 * period).take_while(move |s| *s < length)
}

/// A wire that feeds a running node: its line steps back, dashes glide along it. `strength` 0 is the wire as the
/// back layer draws it.
fn flow(window: &mut Window, track: &Track, ink: tk::Rgba, strength: f32, swell: f32, t: f64, vis: Bounds<f32>, vp: &Viewport, canvas: Bounds<Pixels>) {
    let width = wires::stroke_width(false, vp.zoom);
    let whole = || std::iter::once(track.stretch(0.0, track.length()));
    let faded = |alpha: f32| theme::hsla(ink.with_alpha(ink.a * alpha));
    strokes(window, whole(), width, false, faded(1.0 - (1.0 - act::FLOW_LINE_ALPHA) * strength), vp, canvas);
    if strength <= 0.0 {
        return;
    }
    let glow = act::FLOW_GLOW_LOW + (act::FLOW_GLOW_HIGH - act::FLOW_GLOW_LOW) * swell;
    strokes(window, whole(), width * act::FLOW_GLOW_WIDTH, false, faded(glow * strength), vp, canvas);
    let near = vis.dilate(act::FLOW_DASH);
    let shown = dashes(track.length(), t).filter(|s| near.contains(&track.place(*s)));
    strokes(window, shown.map(|s| track.stretch(s, s + act::FLOW_DASH)), width * act::FLOW_DASH_WIDTH, true, faded(strength), vp, canvas);
}

/// A pulse `t` (0 to 1) of its way along a wire: a bright head with a tail that fades behind it.
fn travel(window: &mut Window, track: &Track, ink: tk::Rgba, t: f32, vp: &Viewport, canvas: Bounds<Pixels>) {
    let width = wires::stroke_width(false, vp.zoom);
    let head = t * (track.length() + act::TRAVEL_TAIL);
    let step = act::TRAVEL_TAIL / act::TRAVEL_TAIL_STEPS as f32;
    let bright = tk::hover_of(ink);
    for i in 0..act::TRAVEL_TAIL_STEPS {
        let share = 1.0 - (i as f32 + 0.5) / act::TRAVEL_TAIL_STEPS as f32;
        let to = head - i as f32 * step;
        strokes(window, std::iter::once(track.stretch(to - step, to)), width * act::TRAVEL_TAIL_WIDTH, false, theme::hsla(bright.with_alpha(share * share)), vp, canvas);
    }
    if head > track.length() {
        return;
    }
    let (c, d) = (vp.to_screen(track.place(head), canvas), width * act::TRAVEL_HEAD);
    let dot = Bounds::new(point(c.x - d / 2.0, c.y - d / 2.0), size(d, d));
    let light = BoxShadow {
        color: theme::hsla(bright.with_alpha(act::TRAVEL_GLOW_ALPHA)),
        offset: point(Pixels::ZERO, Pixels::ZERO),
        blur_radius: px(act::TRAVEL_GLOW_BLUR * vp.zoom),
        spread_radius: px(act::TRAVEL_GLOW_SPREAD * vp.zoom),
        inset: false,
    };
    window.paint_drop_shadows(dot, Corners::all(d / 2.0), &[light]);
    window.paint_quad(quad(dot, Corners::all(d / 2.0), theme::hsla(bright), Edges::default(), transparent_black(), BorderStyle::Solid));
}

impl CanvasView {
    /// The pass over the cards, for the canvas's stack.
    pub(super) fn moving_on_cards(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        pass(cx.weak_entity(), Self::paint_over_cards)
    }

    /// The moving parts go on once somebody sees the window again.
    pub(super) fn watch_visibility(&mut self, window: &mut Window, _: &mut Context<Self>) {
        let live = self.live.entity_id();
        self.visibility.get_or_insert_with(|| {
            window.observe_window_visibility(move |visibility, _, cx| {
                if visibility.is_visible() {
                    cx.notify(live);
                }
            })
        });
    }

    /// Data on the wires follows the run (and stops with its setting).
    pub(super) fn sync_living(&mut self, activity: &super::activity::Activity) {
        if !self.settings.living_wires {
            self.living = Living::default();
            return;
        }
        let drawn = (self.shared.generation.get(), self.settings.wire_style);
        let graph = self.shared.graph.clone();
        let scope = self.editor.scope().clone();
        let mut living = std::mem::take(&mut self.living);
        living.update(Instant::now(), &scope, &graph.borrow(), drawn, activity, || self.run_prefixes());
        self.living = living;
    }

    fn paint_under_cards(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.next = Next::Never;
        let Some(canvas) = self.shared.bounds.get() else { return };
        let vp = self.viewport;
        if Lod::for_zoom(vp.zoom) == Lod::Silhouette {
            return;
        }
        let still = cx.reduce_motion();
        let (now, vis) = (Instant::now(), vp.visible(canvas));
        let swell = if still { act::GLOW_STILL } else { activity_paint::pulse() };
        let t = if still { 0.0 } else { activity_paint::clock().as_secs_f64() };
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        for &ix in self.glowing.iter() {
            let Some(node) = graph.nodes.get(ix as usize) else { continue };
            // The glow reaches past the card.
            if !geometry::node_bounds(node).dilate(act::GLOW_BLUR * 2.0).intersects(&vis) {
                continue;
            }
            paint::shadow(window, node, self.scene.decor.selection.nodes.contains(&ix), &vp, canvas);
            if self.scene.activity.is_running(ix) {
                activity_paint::glow(window, node, &vp, canvas, swell);
                if !still {
                    self.next = Next::Frame;
                }
            }
            if let Some(strength) = self.agent.strength(self.editor.scope(), &node.id, still) {
                activity_paint::agent_glow(window, node, strength, &vp, canvas);
                if let Some(at) = self.agent.changes_at(self.editor.scope(), &node.id, still) {
                    self.next.sooner(if at > now { Next::At(at) } else { Next::Frame });
                }
            }
        }
        // Over the glow, so a wire stays clear up to the socket it feeds.
        self.paint_wires_in_motion(&graph, now, still, swell, t, window, canvas);
    }

    fn paint_wires_in_motion(&mut self, graph: &CanvasGraph, now: Instant, still: bool, swell: f32, t: f64, window: &mut Window, canvas: Bounds<Pixels>) {
        let (vp, vis) = (self.viewport, self.viewport.visible(canvas));
        for &w in self.lifted.clone().iter() {
            // A wire picked up by its end is drawn at the pointer.
            let Some(wire) = graph.wires.get(w as usize).filter(|_| self.scene.decor.hidden_wire != Some(w)) else { continue };
            let track = self.living.track(graph, w);
            if !track.bounds.dilate(act::FLOW_DASH).intersects(&vis) {
                continue;
            }
            let strength = self.living.strength(w, now, still);
            flow(window, &track, tk::socket(wire.role), strength, swell, t, vis, &vp, canvas);
            for r in &wire.route {
                paint::reroute(window, &graph.reroutes[*r as usize], &vp, canvas);
            }
            if strength > 0.0 && !still {
                self.next = Next::Frame;
            }
        }
        if still {
            return;
        }
        for (w, t) in self.living.travelling(graph, now) {
            let track = self.living.track(graph, w);
            if track.bounds.dilate(act::TRAVEL_GLOW_BLUR * 2.0).intersects(&vis) {
                travel(window, &track, tk::socket(graph.wires[w as usize].role), t, &vp, canvas);
                self.next = Next::Frame;
            }
        }
        if let Some(at) = self.living.next_start(now) {
            self.next.sooner(Next::At(at));
        }
    }

    /// What the card of `node` shows of its run at this moment.
    fn visual_now(&self, node: &CanvasNode) -> Option<Visual> {
        let paths: Vec<String> = self.scene.prefixes.iter().map(|p| super::activity::join(p, &node.id)).collect();
        self.runs.visual_any(&paths, node.call.is_some())
    }

    /// Whether `event` changes nothing but the marks of a running node that `motion` paints: no layer has to be drawn
    /// again for it. `before`: the size of the preview the node showed until now.
    pub(super) fn only_moves(&self, event: &RunEvent, before: Option<(u32, u32)>) -> bool {
        let (path, same) = match event {
            RunEvent::NodeProgress { node, .. } => (node, true),
            RunEvent::NodePreview { node, width, height, .. } => (node, before == Some((*width, *height))),
            _ => return false,
        };
        // The hover card tells how far the node is.
        if !same || self.card_rect.get().is_some() || self.seen != (self.editor.revision(), self.editor.scope().clone()) {
            return false;
        }
        let graph = self.shared.graph.borrow();
        let ix = runpaths::locate(&self.scene.prefixes, graph.nodes.iter().map(|n| &*n.id), path).and_then(|id| graph.find(id));
        ix.is_some_and(|ix| graph.nodes[ix as usize].media.is_none() && self.scene.activity.is_running(ix) && self.shared.painted.borrow().moving.contains(&ix))
    }

    fn paint_over_cards(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // Pictures no layer shows any more leave the GPU atlas.
        for image in self.take_retired_previews() {
            if window.drop_image(image).is_ok() {
                super::runinfo::count_dropped();
            }
        }
        if let Some(canvas) = self.shared.bounds.get() {
            if Lod::for_zoom(self.viewport.zoom) != Lod::Silhouette {
                self.paint_on_cards(canvas, window, cx);
            }
            #[cfg(feature = "dev")]
            self.harness_painted(canvas, window, cx);
        }
        // Something changed the graph while this frame was drawn and no layer took part: all of them do in the next.
        if !self.frame_begun && self.stamp != Some(self.stamp_now()) {
            let canvas = cx.entity_id();
            window.on_next_frame(move |_, cx| cx.notify(canvas));
        }
        self.move_on(window, cx);
    }

    fn paint_on_cards(&mut self, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let (vp, still) = (self.viewport, cx.reduce_motion());
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        let painted = self.shared.painted.borrow();
        for &ix in painted.nodes.iter().filter(|ix| painted.moving.contains(ix)) {
            let Some(node) = graph.nodes.get(ix as usize) else { continue };
            // As the run log has it now: a step does not draw the cards again.
            if let Some(v) = self.visual_now(node).filter(|_| self.scene.activity.is_running(ix)) {
                activity_paint::preview(window, &v, node, &vp, canvas);
                activity_paint::mark(window, cx, node, &v, !still, &vp, canvas);
                if activity_paint::sweeps(&v) && !still {
                    activity_paint::sweep(window, node, &vp, canvas);
                }
            }
            let agent = self.agent.strength(self.editor.scope(), &node.id, still);
            borders::paint(window, node, Marks::of(node, ix, &self.scene, self.hover.node, agent), &vp, canvas);
            paint::sockets(window, &graph, ix, &vp, canvas, self.scene.decor.snap.or(self.hover.socket), &self.scene.decor.dim, &self.scene.lit);
        }
        if let Some((socket, t)) = self.socket_pulse() {
            let seen = painted.nodes.contains(&socket.node);
            if seen {
                paint::refused(window, &graph, socket, if still { 0.0 } else { t }, &vp, canvas);
            }
            let left = act::MISSING_PULSE.mul_f32(1.0 - t);
            self.next.sooner(if seen && !still { Next::Frame } else { Next::At(Instant::now() + left) });
        }
    }

    /// Asks for the next frame of what moves, if anything does and somebody can see it.
    fn move_on(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.covered || !window.is_visible() {
            self.next = Next::Never;
        }
        match self.next {
            Next::Frame => self.live.update(cx, |live, cx| live.ask(window, cx)),
            Next::At(at) => self.live.update(cx, |live, cx| live.wake_at(at, cx)),
            Next::Never => {}
        }
    }
}

/// The light around an output that feeds a running node, under its dot of diameter `d` at `c`.
pub fn lit_socket(window: &mut Window, c: Point<Pixels>, d: f32, ink: tk::Rgba) {
    let h = px(d * act::FLOW_SOCKET_HALO);
    let halo = Bounds::new(point(c.x - h / 2.0, c.y - h / 2.0), size(h, h));
    window.paint_quad(quad(halo, Corners::all(h / 2.0), theme::hsla(ink.with_alpha(act::FLOW_SOCKET_ALPHA)), Edges::default(), transparent_black(), BorderStyle::Solid));
}

#[cfg(test)]
mod tests {
    use super::Pace;
    use std::time::{Duration, Instant};

    /// How many refreshes a redraw stays on a display at `hertz`.
    fn stays(hertz: u32) -> u32 {
        let (start, mut pace) = (Instant::now(), Pace::default());
        (0..20).for_each(|i| pace.learn(start + Duration::from_secs(1) * i / hertz));
        pace.stays()
    }

    #[test]
    fn a_fast_display_leaves_refreshes_out() {
        for (hertz, expected) in [(30, 1), (60, 1), (75, 1), (90, 1), (120, 2), (144, 2), (165, 2), (240, 4)] {
            assert_eq!(stays(hertz), expected, "{hertz} Hz");
        }
    }

    #[test]
    fn a_redraw_comes_with_every_second_refresh_at_120_hertz() {
        let mut pace = Pace { fast: Pace::SURE, refresh: Duration::from_micros(8_333), ..Pace::default() };
        assert_eq!([0; 6].map(|_| pace.due()), [false, true, false, true, false, true]);
    }

    #[test]
    fn a_late_refresh_costs_no_other_one() {
        let (start, mut pace) = (Instant::now(), Pace::default());
        for ms in [0, 16, 33, 50, 75, 83, 100, 116, 141, 150, 166] {
            pace.learn(start + Duration::from_millis(ms));
            assert!(pace.due(), "{ms} ms");
        }
    }

    #[test]
    fn another_display_is_learned_after_a_rest() {
        let (start, mut pace) = (Instant::now(), Pace::default());
        (0..20).for_each(|i| pace.learn(start + Duration::from_millis(8) * i));
        assert_eq!(pace.stays(), 2);
        pace.learn(start + Duration::from_secs(5));
        assert_eq!(pace.stays(), 1);
    }
}
