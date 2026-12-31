//! Where new nodes go and what the view shows of a workflow. A node added from the palette or a wire
//! drop, and a duplicate, land in the nearest free spot inside the visible canvas, clear of the other
//! nodes and of the minimap and zoom controls. Fit (and a workflow just opened) shows the content clear
//! of those controls too; a saved view is kept when it shows all of the content.

use gpui_kit::*;
use graft_tokens::{self as tk, Size, Space};
use graft_types::NodeSpec;

use super::geometry;
use super::rows;
use super::values;
use super::view::CanvasView;
use super::viewport::Viewport;
use crate::theme::{px_size, px_space};

/// How many rings of candidate spots around the wanted one a free spot is looked for in.
const RINGS: i32 = 40;

/// The size a node of `spec` is drawn at before it exists: the card width, its rows and fields.
pub fn estimate(spec: &NodeSpec) -> gpui_kit::Size<f32> {
    let width = tk::size(Size::NodeCardWidth);
    let caption = tk::size(Size::NodeCaption) + tk::space(Space::Xs);
    let inputs: f32 = spec
        .inputs
        .iter()
        .filter(|p| !p.advanced)
        .map(|p| {
            let one = match values::widget_for(p, p.ty.concrete()) {
                Some(super::model::WidgetKind::Abc) => caption + super::controls::abc::empty_height(width),
                Some(kind) => caption + rows::control_height(&kind, &super::model::Value::Text("".into()), width),
                None => rows::row(),
            };
            match p.variadic {
                // Its first parts and the "+" row.
                Some(v) => one * v.min.max(1) as f32 + rows::row(),
                None => one,
            }
        })
        .sum();
    size(width, rows::body_top() + spec.fresh_outputs().count() as f32 * rows::row() + inputs + tk::space(Space::S))
}

impl CanvasView {
    /// The node on screen with the first field for a prompt (none: no such node, or it is out of view).
    pub(crate) fn prompt_place(&self) -> Option<Bounds<Pixels>> {
        use super::model::WidgetKind;
        let canvas = self.canvas_bounds()?;
        let graph = self.shared.graph.borrow();
        let asks = |n: &&super::model::CanvasNode| n.inputs.iter().any(|r| !r.linked && matches!(r.widget, Some(WidgetKind::Prompt | WidgetKind::Text { multiline: true })));
        let first = graph.nodes.iter().filter(asks).min_by(|a, b| (a.pos.y, a.pos.x).partial_cmp(&(b.pos.y, b.pos.x)).unwrap_or(std::cmp::Ordering::Equal))?;
        let place = self.viewport.rect_to_screen(geometry::node_bounds(first), canvas);
        (canvas.contains(&place.origin) && canvas.contains(&place.center())).then(|| place.intersect(&canvas))
    }

    /// The canvas corner the minimap group covers, with its margin (window px); none when it shows nothing.
    fn group_overlay(&self, canvas: Bounds<Pixels>) -> Option<Bounds<Pixels>> {
        let m = px_space(Space::M);
        self.group_geometry(canvas).map(|g| g.bounds.dilate(m))
    }

    /// The same, an empty rectangle in the bottom-right corner when there is none.
    fn overlay(&self, canvas: Bounds<Pixels>) -> Bounds<Pixels> {
        self.group_overlay(canvas).unwrap_or_else(|| Bounds::new(canvas.bottom_right(), size(Pixels::ZERO, Pixels::ZERO)))
    }

    /// The viewport that shows `content` whole and clear of the minimap group: the canvas beside it or above (below)
    /// it, whichever shows it larger.
    fn fit_clear(&self, content: Bounds<f32>, canvas: Bounds<Pixels>) -> Viewport {
        // Inside a group the breadcrumb sits at the top left: the content starts below it.
        let top = if self.crumbs().is_empty() { Pixels::ZERO } else { px_size(Size::Control) + px_space(Space::Xxs) * 2.0 + px_space(Space::S) };
        let origin = point(canvas.left(), canvas.top() + top);
        let whole = Bounds::from_corners(origin, canvas.bottom_right());
        let areas = match self.group_overlay(canvas) {
            None => vec![whole],
            Some(o) => {
                let beside = if o.center().x > canvas.center().x {
                    Bounds::from_corners(origin, point(o.left(), canvas.bottom()))
                } else {
                    Bounds::from_corners(point(o.right(), origin.y), canvas.bottom_right())
                };
                let above = if o.center().y > canvas.center().y {
                    Bounds::from_corners(origin, point(canvas.right(), o.top()))
                } else {
                    Bounds::from_corners(point(canvas.left(), o.bottom().max(origin.y)), canvas.bottom_right())
                };
                vec![beside, above]
            }
        };
        let in_area = |area: Bounds<Pixels>| {
            let fit = Viewport::fit(content, area);
            // The view's centre is the canvas centre: shift it so the content sits in the middle of `area`.
            let d = canvas.center() - area.center();
            Viewport { center: point(fit.center.x + f32::from(d.x) / fit.zoom, fit.center.y + f32::from(d.y) / fit.zoom), zoom: fit.zoom }
        };
        areas
            .into_iter()
            .filter(|a| a.size.width > px(1.0) && a.size.height > px(1.0))
            .map(in_area)
            .max_by(|a, b| a.zoom.total_cmp(&b.zoom))
            .unwrap_or_else(|| in_area(whole))
    }

    /// Fit the selected nodes, or the whole graph when none is selected.
    pub(super) fn fit(&mut self, cx: &mut Context<Self>) {
        let selected = {
            let graph = self.shared.graph.borrow();
            self.sel.nodes.iter().filter_map(|i| graph.nodes.get(*i as usize)).map(geometry::node_bounds).reduce(|a, b| a.union(&b))
        };
        if let (Some(content), Some(b)) = (selected.or_else(|| self.content_bounds()), self.shared.bounds.get()) {
            self.viewport = self.fit_clear(content, b);
            self.auto_fit = (selected.is_none()).then_some(self.viewport);
            cx.notify();
        }
    }

    /// Each frame: the canvas changed size by `shift` (graph units) last frame, or a workflow just opened.
    /// A view nobody moved since it was fitted is fitted again for the new size (the window settling at
    /// its real size right after opening, a dock opening); any other view keeps its content where it was
    /// on screen.
    pub(super) fn follow_resize(&mut self, shift: Point<f32>, canvas: Bounds<Pixels>) {
        if shift != point(0.0, 0.0) {
            if self.auto_fit == Some(self.viewport) {
                self.pending_fit = true;
            } else {
                self.viewport.center = point(self.viewport.center.x + shift.x, self.viewport.center.y + shift.y);
            }
        }
        if std::mem::take(&mut self.pending_fit) {
            self.fit_on_open(canvas);
            self.auto_fit = Some(self.viewport);
        }
    }

    /// A workflow just opened: fitted to its content, unless it saved a view that shows all of it clear
    /// of the minimap and zoom controls.
    pub(super) fn fit_on_open(&mut self, canvas: Bounds<Pixels>) {
        let Some(content) = self.content_bounds() else { return };
        let saved = self.editor.doc().scope_layout(self.editor.scope()).and_then(|l| l.viewport.clone()).is_some();
        let shown = self.viewport.rect_to_screen(content, canvas);
        let o = self.overlay(canvas);
        let inside = shown.left() >= canvas.left() && shown.top() >= canvas.top() && shown.right() <= canvas.right() && shown.bottom() <= canvas.bottom();
        if saved && inside && !shown.intersects(&o) {
            return;
        }
        self.viewport = self.fit_clear(content, canvas);
    }

    /// The nearest spot to `want` (a top-left corner, graph units) where a rectangle of `size` covers no
    /// node and stays inside the visible canvas, clear of the minimap and zoom controls. When every spot in
    /// view is taken, the nearest free spot anywhere, and the view pans just enough to show it.
    pub(super) fn free_spot(&mut self, want: Point<f32>, size: gpui_kit::Size<f32>) -> Point<f32> {
        let Some(canvas) = self.shared.bounds.get() else { return want };
        let gap = tk::size(Size::NodeGrid);
        let vis = self.viewport.visible(canvas);
        let overlay = {
            let o = self.overlay(canvas);
            Bounds::from_corners(self.viewport.to_graph(o.origin, canvas), self.viewport.to_graph(o.bottom_right(), canvas))
        };
        let (x0, y0) = (vis.left() + gap, vis.top() + gap);
        let (x1, y1) = ((vis.right() - gap - size.width).max(x0), (vis.bottom() - gap - size.height).max(y0));
        let start = point(want.x.clamp(x0, x1), want.y.clamp(y0, y1));
        let (spot, in_view) = {
            let graph = self.shared.graph.borrow();
            // Thousands of places are tried for a rectangle as large as the workflow (Duplicate of all of it): each
            // node once, not every cell of the index under it.
            let taken: Vec<Bounds<f32>> = graph.nodes.iter().map(geometry::node_bounds).collect();
            let free = |p: Point<f32>, clear: bool| {
                let r = Bounds::new(point(p.x - gap, p.y - gap), gpui_kit::size(size.width + 2.0 * gap, size.height + 2.0 * gap));
                !(clear && r.intersects(&overlay)) && !taken.iter().any(|b| b.intersects(&r))
            };
            let step = 2.0 * gap;
            let nearest = |from: Point<f32>, in_view: bool| {
                let mut spots: Vec<(f32, Point<f32>)> = (-RINGS..=RINGS)
                    .flat_map(|dx| (-RINGS..=RINGS).map(move |dy| point(from.x + dx as f32 * step, from.y + dy as f32 * step)))
                    .filter(|p| !in_view || ((x0..=x1).contains(&p.x) && (y0..=y1).contains(&p.y)))
                    .map(|p| ((p.x - from.x).hypot(p.y - from.y), p))
                    .collect();
                spots.sort_by(|a, b| a.0.total_cmp(&b.0));
                spots.into_iter().map(|(_, p)| p).find(|p| free(*p, in_view))
            };
            match nearest(start, true) {
                Some(p) => (p, true),
                None => (nearest(want, false).unwrap_or(start), false),
            }
        };
        if !in_view {
            let shift = |lo: f32, hi: f32, a: f32, b: f32| if a < lo { a - lo } else if b > hi { b - hi } else { 0.0 };
            let dx = shift(x0, vis.right() - gap, spot.x, spot.x + size.width);
            let dy = shift(y0, vis.bottom() - gap, spot.y, spot.y + size.height);
            self.viewport.center = point(self.viewport.center.x + dx, self.viewport.center.y + dy);
        }
        spot
    }
}
