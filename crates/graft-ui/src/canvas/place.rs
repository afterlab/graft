//! Where new nodes go and what the view shows of a workflow. A node added from the palette or a wire
//! drop, and a duplicate, land in the nearest free spot inside the visible canvas, clear of the other
//! nodes and of the minimap and zoom controls. Fit (and a workflow just opened) shows the content clear
//! of those controls too; a saved view is kept when it shows all of the content.

use gpui_kit::*;
use graft_tokens::{self as tk, Size, Space, zoom};
use graft_types::NodeSpec;

use super::geometry;
use super::rows;
use super::values;
use super::view::CanvasView;
use super::viewport::Viewport;
use crate::theme::{px_size, px_space};

/// How many rings of candidate spots around the wanted one a free spot is looked for in.
const RINGS: i32 = 40;

/// The view of `content` at the smallest zoom that still reads, from its left edge: the middle of its height, or
/// from the top when it is taller than `area`.
fn left_end(content: Bounds<f32>, area: Bounds<Pixels>, canvas: Bounds<Pixels>) -> Viewport {
    let z = zoom::LOD_COMPACT;
    let margin = tk::canvas::FIT_MARGIN;
    let x = content.left() + (f32::from(canvas.center().x - area.left()) - margin) / z;
    let tall = content.size.height * z > f32::from(area.size.height) - 2.0 * margin;
    let y = match tall {
        true => content.top() + (f32::from(canvas.center().y - area.top()) - margin) / z,
        false => content.center().y + f32::from(canvas.center().y - area.center().y) / z,
    };
    Viewport { center: point(x, y), zoom: z }
}

/// Whether `canvas` shows all of `r`.
pub(super) fn holds(canvas: Bounds<Pixels>, r: Bounds<Pixels>) -> bool {
    r.left() >= canvas.left() && r.top() >= canvas.top() && r.right() <= canvas.right() && r.bottom() <= canvas.bottom()
}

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

/// The first field for a prompt, from the top.
fn first_prompt(graph: &super::model::CanvasGraph) -> Option<super::controls::Key> {
    use super::model::WidgetKind;
    let asks = |n: &super::model::CanvasNode| n.inputs.iter().position(|r| !r.linked && matches!(r.widget, Some(WidgetKind::Prompt | WidgetKind::Text { multiline: true })));
    let with = graph.nodes.iter().enumerate().filter_map(|(ix, n)| Some((n.pos, (ix as u32, asks(n)? as u16))));
    let first = with.min_by(|(a, _), (b, _)| (a.y, a.x).partial_cmp(&(b.y, b.x)).unwrap_or(std::cmp::Ordering::Equal))?;
    Some(first.1)
}

impl CanvasView {
    /// The node on screen with the first field for a prompt (none: no such node, or it is out of view).
    pub(crate) fn prompt_place(&self) -> Option<Bounds<Pixels>> {
        let canvas = self.canvas_bounds()?;
        let graph = self.shared.graph.borrow();
        let (first, _) = first_prompt(&graph)?;
        let place = self.viewport.rect_to_screen(geometry::node_bounds(&graph.nodes[first as usize]), canvas);
        (canvas.contains(&place.origin) && canvas.contains(&place.center())).then(|| place.intersect(&canvas))
    }

    /// The cursor into that field.
    pub(crate) fn write_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let first = first_prompt(&self.shared.graph.borrow());
        if let Some(key) = first {
            self.go_to_text(key, window, cx);
        }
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

    /// The canvas without the breadcrumb's strip and the Run widget's edge: where content may be shown.
    fn open_area(&self, canvas: Bounds<Pixels>) -> Bounds<Pixels> {
        // Inside a group the breadcrumb sits at the top left: the content starts below it.
        let top = if self.crumbs().is_empty() { Pixels::ZERO } else { px_size(Size::Control) + px_space(Space::Xxs) * 2.0 + px_space(Space::S) };
        let (mut origin, mut end) = (point(canvas.left(), canvas.top() + top), canvas.bottom_right());
        let slot = self.run_widget.as_ref().filter(|_| self.settings.run_widget_shown);
        if let (Some(slot), Some((r, _))) = (slot, self.run_widget_rect(self.run_dock())) {
            let (h, v) = self.run_dock().anchor();
            // The most its deck takes, whether it is open or not: a run that starts covers no card.
            let gap = px_space(Space::S);
            let deck = super::run_dock::deck_room().max(slot.extent.deck.get());
            match (h, v) {
                (_, 1) => end.y = end.y.min(r.top() - deck - gap),
                (_, -1) => origin.y = origin.y.max(r.bottom() + deck + gap),
                (-1, _) => origin.x = origin.x.max(r.right() + gap),
                _ => end.x = end.x.min(r.left() - gap),
            }
        }
        Bounds::from_corners(origin, end)
    }

    /// Where content may be shown clear of the cards: all of the canvas without the Run widget's edge, the canvas beside the
    /// minimap group and above (below) it, and of each the parts around the Run widget's deck where that stands beside its
    /// column. A deck in the middle of a side covers little, so the whole parts are offered too: `covered` tells.
    fn clear_areas(&self, canvas: Bounds<Pixels>) -> Vec<Bounds<Pixels>> {
        let whole = self.open_area(canvas);
        let (origin, end) = (whole.origin, whole.bottom_right());
        let areas = match self.group_overlay(canvas) {
            None => vec![whole],
            Some(o) => {
                let beside = if o.center().x > canvas.center().x {
                    Bounds::from_corners(origin, point(o.left().min(end.x), end.y))
                } else {
                    Bounds::from_corners(point(o.right().max(origin.x), origin.y), end)
                };
                let above = if o.center().y > canvas.center().y {
                    Bounds::from_corners(origin, point(end.x, o.top().min(end.y)))
                } else {
                    Bounds::from_corners(point(origin.x, o.bottom().max(origin.y)), end)
                };
                vec![beside, above]
            }
        };
        let deck = self.side_deck(canvas);
        let around = |a: Bounds<Pixels>| {
            let parts = deck.map(|d| {
                let beyond = match d.center().x < canvas.center().x {
                    true => Bounds::from_corners(point(d.right().max(a.left()), a.top()), a.bottom_right()),
                    false => Bounds::from_corners(a.origin, point(d.left().min(a.right()), a.bottom())),
                };
                let above = Bounds::from_corners(a.origin, point(a.right(), d.top().min(a.bottom())));
                let below = Bounds::from_corners(point(a.left(), d.bottom().max(a.top())), a.bottom_right());
                [beyond, above, below]
            });
            parts.into_iter().flatten().chain([a])
        };
        let all = areas.into_iter().flat_map(around);
        let all: Vec<_> = all.filter(|a| a.size.width > px(1.0) && a.size.height > px(1.0)).collect();
        if all.is_empty() { vec![whole] } else { all }
    }

    /// The room of the deck beside the Run widget's column on the left or right edge, with a margin.
    fn side_deck(&self, canvas: Bounds<Pixels>) -> Option<Bounds<Pixels>> {
        self.run_covers(canvas).filter(|_| self.run_dock().vertical()).map(|[_, deck]| deck.dilate(px_space(Space::S)))
    }

    /// How many cards of nodes the minimap group, the Run widget and its deck cover in the view `v`.
    pub(super) fn covered(&self, v: &Viewport, canvas: Bounds<Pixels>) -> usize {
        let mut over: Vec<Bounds<Pixels>> = self.run_covers(canvas).into_iter().flatten().collect();
        over.extend(self.group_geometry(canvas).map(|g| g.bounds));
        let graph = self.shared.graph.borrow();
        let hit = |n: &&super::model::CanvasNode| {
            let r = v.rect_to_screen(geometry::node_bounds(n), canvas);
            over.iter().any(|o| o.intersects(&r))
        };
        graph.nodes.iter().filter(hit).count()
    }

    /// The viewport that shows `content` whole and clear of the Run widget and the minimap group, as large as that goes.
    pub(super) fn fit_clear(&self, content: Bounds<f32>, canvas: Bounds<Pixels>) -> Viewport {
        let deck = self.side_deck(canvas);
        let graph = self.shared.graph.borrow();
        let clear = |v: &Viewport| {
            let mut nodes = graph.nodes.iter().map(geometry::node_bounds).filter(|n| n.intersects(&content));
            deck.is_none_or(|d| !nodes.any(|n| v.rect_to_screen(n, canvas).intersects(&d)))
        };
        let in_area = |area: Bounds<Pixels>| {
            let fit = Viewport::fit(content, area);
            // The view's centre is the canvas centre: shift it so the content sits in the middle of `area`.
            let d = canvas.center() - area.center();
            Viewport { center: point(fit.center.x + f32::from(d.x) / fit.zoom, fit.center.y + f32::from(d.y) / fit.zoom), zoom: fit.zoom }
        };
        let areas = self.clear_areas(canvas);
        let views = areas.iter().map(|a| in_area(*a)).filter(clear);
        views.max_by(|a, b| a.zoom.total_cmp(&b.zoom)).unwrap_or_else(|| in_area(areas[0]))
    }

    /// Whether Fit would zoom to the selection, as the menus and the hint name it: not when that is what shows.
    pub fn fits_selection(&self) -> bool {
        !self.sel.nodes.is_empty() && self.travel.selection_fit != Some(self.viewport)
    }

    /// The view Fit goes to, and whether it is the selection's; none for an empty workflow.
    pub(super) fn next_fit(&self, canvas: Bounds<Pixels>) -> Option<(Viewport, bool)> {
        let selected = {
            let graph = self.shared.graph.borrow();
            let nodes = self.sel.nodes.iter().filter(|_| self.fits_selection());
            nodes.filter_map(|i| graph.nodes.get(*i as usize)).map(geometry::node_bounds).reduce(|a, b| a.union(&b))
        };
        let content = selected.or_else(|| self.content_bounds())?;
        Some((self.fit_clear(content, canvas), selected.is_some()))
    }

    /// Fit the selected nodes, or the whole graph when none is selected or the selection is what it shows.
    pub(super) fn fit(&mut self, cx: &mut Context<Self>) {
        let Some((to, selection)) = self.shared.bounds.get().and_then(|b| self.next_fit(b)) else { return };
        self.viewport = to;
        self.auto_fit = (!selection).then_some(to);
        self.travel.selection_fit = selection.then_some(to);
        cx.notify();
    }

    /// Fit the whole graph whatever is selected.
    pub(super) fn fit_everything(&mut self, cx: &mut Context<Self>) {
        let Some((canvas, content)) = self.shared.bounds.get().zip(self.content_bounds()) else { return };
        let to = self.fit_clear(content, canvas);
        self.auto_fit = Some(to);
        self.travel.selection_fit = None;
        self.jump(to, cx);
    }

    /// After the nodes were moved for the user: the view stays when all of it shows clear of the cards, else it is fitted.
    pub(super) fn show_all(&mut self, cx: &mut Context<Self>) {
        let Some((canvas, content)) = self.shared.bounds.get().zip(self.content_bounds()) else { return };
        let shown = self.viewport.rect_to_screen(content, canvas);
        if !holds(canvas, shown) || self.covered(&self.viewport, canvas) > 0 {
            self.fit_everything(cx);
        }
    }

    /// A widget moved, came or went: a view nobody moved since it was fitted is fitted around it.
    pub(super) fn refit(&mut self) {
        self.pending_fit |= self.auto_fit == Some(self.viewport);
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
        if saved && holds(canvas, shown) && !shown.intersects(&o) {
            return;
        }
        self.viewport = self.fit_clear(content, canvas);
        // A workflow too large to read does not open as blank blocks: it shows its left end, where it starts.
        if self.viewport.zoom < zoom::LOD_COMPACT {
            self.viewport = self.open_left(content, canvas);
        }
    }

    /// The view of a wide workflow's left end that hides the fewest cards: in the middle of the canvas if that does, else
    /// beside, above or below what is in the way.
    fn open_left(&self, content: Bounds<f32>, canvas: Bounds<Pixels>) -> Viewport {
        let areas = std::iter::once(self.open_area(canvas)).chain(self.clear_areas(canvas));
        let mut views: Vec<Viewport> = areas.map(|area| left_end(content, area, canvas)).collect();
        // The farther to the left it starts, the more of it shows.
        views.sort_by(|a, b| a.center.x.total_cmp(&b.center.x).reverse());
        let first = |views: &[Viewport]| views.iter().map(|v| (self.covered(v, canvas), *v)).min_by_key(|v| v.0);
        let Some((mut fewest, mut best)) = first(&views) else { return self.viewport };
        // Up and down in small steps, as long as its top (in the upper half, or with its foot when it is low enough) stays in the canvas; and when
        // that is not enough, in larger ones with the left end moved in, up to a third of the canvas.
        let gap = px_space(Space::S);
        let steps = (canvas.size.height / gap) as i32;
        let near = (1..steps).flat_map(|n| [(0, -n), (0, n)]);
        let aside = (1..=(canvas.size.width / 3.0 / (gap * 4.0)) as i32).flat_map(|x| (0..steps / 2).flat_map(move |n| [(x * 4, -n * 2), (x * 4, n * 2)]));
        for (right, by) in near.chain(aside) {
            if fewest == 0 {
                break;
            }
            for v in &views {
                let step = f32::from(gap) / v.zoom;
                let v = Viewport { center: point(v.center.x - step * right as f32, v.center.y + step * by as f32), zoom: v.zoom };
                let r = v.rect_to_screen(content, canvas);
                let low = r.size.height > canvas.size.height - gap * 2.0;
                if r.top() < canvas.top() + gap || if low { r.top() > canvas.center().y } else { r.bottom() > canvas.bottom() - gap } {
                    continue;
                }
                let hidden = self.covered(&v, canvas);
                if hidden < fewest {
                    (fewest, best) = (hidden, v);
                }
            }
        }
        best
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
