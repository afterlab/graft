//! The minimap: every node as a block in its colour and every frame, with the visible viewport as
//! a rectangle, in the canvas's bottom-right corner. A press or drag in it pans the view there, the
//! wheel over it zooms; View › Minimap and Ctrl+Alt+M toggle it (kept in the canvas settings). The
//! blocks are computed once per graph change (`Shared::generation`), not per frame, so it stays
//! cheap at 1,200+ nodes. The map shows the content and the visible area together, so the viewport
//! rectangle is always inside it, also when the view holds all the content (Fit, far zoom); a press
//! holds that map still until the drag ends, so the rectangle stays under the pointer.

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, zoom};

use super::element::Shared;
use super::geometry;
use super::model::CanvasGraph;
use super::view::CanvasView;
use super::viewport::Viewport;
use crate::theme;

/// What the minimap draws, in graph units, for one graph generation.
pub struct MinimapCache {
    generation: u64,
    /// The scope's content (`geometry::content_bounds`: nodes, frames and reroutes).
    content: Option<Bounds<f32>>,
    /// The map a minimap press fixed for the rest of its drag.
    held: Option<Bounds<f32>>,
    nodes: Vec<(Bounds<f32>, Option<u8>)>,
    frames: Vec<(Bounds<f32>, u8)>,
}

impl MinimapCache {
    fn build(graph: &CanvasGraph, generation: u64) -> Self {
        let nodes: Vec<(Bounds<f32>, Option<u8>)> = graph.nodes.iter().map(|n| (geometry::node_bounds(n), n.label)).collect();
        let frames: Vec<(Bounds<f32>, u8)> = graph.frames.iter().map(|f| (f.bounds, f.label)).collect();
        Self { generation, content: geometry::content_bounds(graph), held: None, nodes, frames }
    }

    /// The graph area the minimap shows: the held map during a drag, else the content together
    /// with the visible area.
    fn world(&self, vp: &Viewport, canvas: Bounds<Pixels>) -> Bounds<f32> {
        let visible = vp.visible(canvas);
        self.held.unwrap_or_else(|| self.content.map_or(visible, |c| c.union(&visible)))
    }
}

/// Where the minimap sits: the canvas's bottom-right corner, inset by the panel margin.
pub fn rect(canvas: Bounds<Pixels>) -> Bounds<Pixels> {
    let (w, h) = (theme::px_size(Size::MinimapWidth), theme::px_size(Size::MinimapHeight));
    let m = theme::px_space(Space::M);
    Bounds::new(point(canvas.right() - m - w, canvas.bottom() - m - h), size(w, h))
}

/// Graph units ⇄ minimap pixels: the content fitted, centred, inside the minimap's padding.
struct Map {
    scale: f32,
    origin: Point<Pixels>,
    world: Point<f32>,
}

impl Map {
    fn new(world: Bounds<f32>, r: Bounds<Pixels>) -> Self {
        let inner = r.dilate(-theme::px_space(Space::S));
        let (iw, ih) = (f32::from(inner.size.width), f32::from(inner.size.height));
        let scale = (iw / world.size.width.max(1.0)).min(ih / world.size.height.max(1.0));
        let used = size(px(world.size.width * scale), px(world.size.height * scale));
        let origin = point(inner.origin.x + (inner.size.width - used.width) / 2.0, inner.origin.y + (inner.size.height - used.height) / 2.0);
        Self { scale, origin, world: world.origin }
    }

    fn to_mini(&self, p: Point<f32>) -> Point<Pixels> {
        point(self.origin.x + px((p.x - self.world.x) * self.scale), self.origin.y + px((p.y - self.world.y) * self.scale))
    }

    fn to_world(&self, s: Point<Pixels>) -> Point<f32> {
        point(f32::from(s.x - self.origin.x) / self.scale + self.world.x, f32::from(s.y - self.origin.y) / self.scale + self.world.y)
    }

    /// A graph rectangle on the minimap, never smaller than a hairline.
    fn rect(&self, b: Bounds<f32>) -> Bounds<Pixels> {
        let line = theme::px_size(Size::Hairline);
        Bounds::new(self.to_mini(b.origin), size(px(b.size.width * self.scale).max(line), px(b.size.height * self.scale).max(line)))
    }
}

/// The cache for the current graph generation (rebuilt only when the graph changed).
fn current(shared: &Shared) -> std::cell::RefMut<'_, Option<MinimapCache>> {
    let generation = shared.generation.get();
    let mut slot = shared.minimap.borrow_mut();
    if slot.as_ref().is_none_or(|c| c.generation != generation) {
        *slot = Some(MinimapCache::build(&shared.graph.borrow(), generation));
    }
    slot
}

pub fn paint(window: &mut Window, shared: &Shared, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = rect(canvas);
    let slot = current(shared);
    let Some(cache) = slot.as_ref() else { return };
    let radius = theme::px_radius(Radius::Medium);
    let backdrop = theme::hsla(tk::color(ColorRole::SurfaceSunken).with_alpha(tk::canvas::MINIMAP_OPACITY));
    let line = theme::px_size(Size::Hairline);
    window.paint_quad(quad(r, Corners::all(radius), backdrop, Edges::all(line), theme::color(ColorRole::Border), BorderStyle::Solid));
    let map = Map::new(cache.world(vp, canvas), r);
    window.with_content_mask(Some(ContentMask { bounds: r }), |window| {
        for (b, label) in &cache.frames {
            let ink = tk::color(ColorRole::Label(*label)).with_alpha(tk::canvas::MINIMAP_FRAME_OPACITY);
            window.paint_quad(fill(map.rect(*b), theme::hsla(ink)));
        }
        let plain = theme::hsla(tk::color(ColorRole::Muted).with_alpha(tk::canvas::MINIMAP_NODE_OPACITY));
        for (b, label) in &cache.nodes {
            let ink = label.map_or(plain, |l| theme::color(ColorRole::Label(l)));
            window.paint_quad(fill(map.rect(*b), ink));
        }
        let view = map.rect(vp.visible(canvas));
        let accent = tk::color(ColorRole::Accent);
        let wash = theme::hsla(accent.with_alpha(tk::canvas::MINIMAP_VIEW_FILL_OPACITY));
        window.paint_quad(quad(view, Corners::default(), wash, Edges::all(line), theme::hsla(accent), BorderStyle::Solid));
    });
}

impl CanvasView {
    /// Whether the minimap is on screen: switched on and the canvas wide enough. A narrow canvas
    /// (a 900 px window) collapses it so it never covers node content.
    pub(super) fn minimap_shown(&self) -> bool {
        // An empty workflow has nothing to map: the minimap waits for its first node.
        self.settings.minimap && !self.canvas_narrow() && !self.is_empty()
    }

    /// The minimap's corner is reserved (its setting is on and the canvas is wide enough), drawn yet or not.
    pub(super) fn minimap_room(&self) -> bool {
        self.settings.minimap && !self.canvas_narrow()
    }

    /// The canvas is narrower than `MINIMAP_MIN_CANVAS` logical px.
    pub(super) fn canvas_narrow(&self) -> bool {
        self.shared.bounds.get().is_some_and(|b| f32::from(b.size.width) < tk::canvas::MINIMAP_MIN_CANVAS)
    }

    /// Whether a window point is over the shown minimap.
    pub(super) fn over_minimap(&self, at: Point<Pixels>, canvas: Bounds<Pixels>) -> bool {
        self.minimap_shown() && rect(canvas).contains(&at)
    }

    /// A press in the minimap: hold the map it shows now for the drag, then pan there.
    pub(super) fn minimap_press(&mut self, at: Point<Pixels>, canvas: Bounds<Pixels>, cx: &mut Context<Self>) {
        if let Some(cache) = current(&self.shared).as_mut() {
            cache.held = Some(cache.world(&self.viewport, canvas));
        }
        self.minimap_pan(at, canvas, cx);
    }

    /// The minimap drag ended (release or Escape): the map follows the view again.
    pub(super) fn minimap_release(&mut self) {
        if let Some(cache) = self.shared.minimap.borrow_mut().as_mut() {
            cache.held = None;
        }
    }

    /// Centre the view on the graph point under a minimap point (press and drag), mapped by the
    /// same map the minimap is painted with.
    pub(super) fn minimap_pan(&mut self, at: Point<Pixels>, canvas: Bounds<Pixels>, cx: &mut Context<Self>) {
        let center = {
            let slot = current(&self.shared);
            let Some(cache) = slot.as_ref() else { return };
            Map::new(cache.world(&self.viewport, canvas), rect(canvas)).to_world(at)
        };
        self.viewport.center = center;
        cx.notify();
    }

    /// The wheel over the minimap zooms the view about its centre.
    pub(super) fn minimap_zoom(&mut self, lines: f32, canvas: Bounds<Pixels>, cx: &mut Context<Self>) {
        self.viewport.zoom_about(canvas.center(), zoom::WHEEL_STEP.powf(lines), canvas);
        cx.notify();
    }
}
