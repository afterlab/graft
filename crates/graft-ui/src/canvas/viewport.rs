//! Pan and zoom: the map between graph units and screen pixels, and the level-of-detail bands.

use gpui_kit::*;
use graft_tokens::{self as tk, zoom};

/// The visible part of the graph: the graph point at the canvas centre and the zoom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub center: Point<f32>,
    pub zoom: f32,
}

impl Default for Viewport {
    fn default() -> Self {
        Self { center: point(0.0, 0.0), zoom: 1.0 }
    }
}

impl Viewport {
    /// The same view as far as anybody can see.
    pub fn near(&self, other: &Self) -> bool {
        let off = |a: f32, b: f32| (a - b).abs() * self.zoom < 1.0;
        (self.zoom / other.zoom - 1.0).abs() < 1e-3 && off(self.center.x, other.center.x) && off(self.center.y, other.center.y)
    }

    pub fn to_screen(&self, p: Point<f32>, canvas: Bounds<Pixels>) -> Point<Pixels> {
        let c = canvas.center();
        point(c.x + px((p.x - self.center.x) * self.zoom), c.y + px((p.y - self.center.y) * self.zoom))
    }

    pub fn to_graph(&self, s: Point<Pixels>, canvas: Bounds<Pixels>) -> Point<f32> {
        let c = canvas.center();
        point(f32::from(s.x - c.x) / self.zoom + self.center.x, f32::from(s.y - c.y) / self.zoom + self.center.y)
    }

    pub fn rect_to_screen(&self, r: Bounds<f32>, canvas: Bounds<Pixels>) -> Bounds<Pixels> {
        Bounds { origin: self.to_screen(r.origin, canvas), size: size(px(r.size.width * self.zoom), px(r.size.height * self.zoom)) }
    }

    /// The graph rectangle the canvas shows.
    pub fn visible(&self, canvas: Bounds<Pixels>) -> Bounds<f32> {
        let origin = self.to_graph(canvas.origin, canvas);
        Bounds { origin, size: size(f32::from(canvas.size.width) / self.zoom, f32::from(canvas.size.height) / self.zoom) }
    }

    /// Zoom by `factor`, keeping the graph point under `anchor` where it is on screen.
    pub fn zoom_about(&mut self, anchor: Point<Pixels>, factor: f32, canvas: Bounds<Pixels>) {
        let before = self.to_graph(anchor, canvas);
        self.zoom = (self.zoom * factor).clamp(zoom::MIN, zoom::MAX);
        let after = self.to_graph(anchor, canvas);
        self.center = point(self.center.x + before.x - after.x, self.center.y + before.y - after.y);
    }

    /// Move the view with the pointer: the graph follows the drag.
    pub fn pan_by(&mut self, delta: Point<Pixels>) {
        self.center = point(self.center.x - f32::from(delta.x) / self.zoom, self.center.y - f32::from(delta.y) / self.zoom);
    }

    /// The viewport that shows `content` whole inside `canvas` with the fit margin, never zoomed in past
    /// 100 %: a small graph shows at its real size, centred.
    pub fn fit(content: Bounds<f32>, canvas: Bounds<Pixels>) -> Self {
        let margin = 2.0 * tk::canvas::FIT_MARGIN;
        let w = (f32::from(canvas.size.width) - margin).max(1.0) / content.size.width.max(1.0);
        let h = (f32::from(canvas.size.height) - margin).max(1.0) / content.size.height.max(1.0);
        Self { center: content.center(), zoom: w.min(h).clamp(zoom::MIN, 1.0) }
    }
}

/// Level of detail, from the zoom bands in the tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lod {
    /// Real gpui-kit widgets inside node cards (zoom ≥ `LOD_FULL`).
    Full,
    /// Painted labels and values (zoom ≥ `LOD_COMPACT`); only live nodes (pointer, focus, slider
    /// drag, open option list) get a card with widget entities.
    Compact,
    /// Header bar + body only, straight wires.
    Silhouette,
}

impl Lod {
    pub fn for_zoom(z: f32) -> Self {
        if z >= zoom::LOD_FULL {
            Lod::Full
        } else if z >= zoom::LOD_COMPACT {
            Lod::Compact
        } else {
            Lod::Silhouette
        }
    }

    #[cfg(feature = "dev")]
    pub fn name(self) -> &'static str {
        match self {
            Lod::Full => "full",
            Lod::Compact => "compact",
            Lod::Silhouette => "silhouette",
        }
    }
}
