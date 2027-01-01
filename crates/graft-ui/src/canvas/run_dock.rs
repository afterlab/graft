//! Where the floating Run widget sits: one of eight places inside the canvas (an edge's centre or a corner), kept in
//! the canvas settings next to the minimap group's corner (`settings`, `widgets`): a place one holds is not offered
//! to the other. The widget is vertical on the left and right edges and horizontal elsewhere; it keeps clear of the
//! minimap group and of the subgraph breadcrumb by moving along its edge, or above (below) them.

use gpui_kit::*;
use graft_tokens::{Size, Space, canvas::run_pill as pill};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use super::view::CanvasView;
use crate::theme::{px_size, px_space, scaled};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunDock {
    TopLeft,
    Top,
    TopRight,
    Left,
    Right,
    BottomLeft,
    #[default]
    Bottom,
    BottomRight,
}

impl RunDock {
    pub const ALL: [RunDock; 8] = [
        RunDock::TopLeft,
        RunDock::Top,
        RunDock::TopRight,
        RunDock::Left,
        RunDock::Right,
        RunDock::BottomLeft,
        RunDock::Bottom,
        RunDock::BottomRight,
    ];

    /// The four places the minimap group can take.
    pub const CORNERS: [RunDock; 4] = [
        RunDock::TopLeft,
        RunDock::TopRight,
        RunDock::BottomLeft,
        RunDock::BottomRight,
    ];

    /// The View menu row.
    pub fn label(self) -> &'static str {
        match self {
            RunDock::TopLeft => "Top Left",
            RunDock::Top => "Top",
            RunDock::TopRight => "Top Right",
            RunDock::Left => "Left",
            RunDock::Right => "Right",
            RunDock::BottomLeft => "Bottom Left",
            RunDock::Bottom => "Bottom",
            RunDock::BottomRight => "Bottom Right",
        }
    }

    /// Laid out top to bottom (the left and right edges).
    pub fn vertical(self) -> bool {
        matches!(self, RunDock::Left | RunDock::Right)
    }

    /// The Run widget's deck stands above its row (else below it, at the top edge).
    pub fn grows_up(self) -> bool {
        self.anchor().1 > 0
    }

    pub fn is_corner(self) -> bool {
        Self::CORNERS.contains(&self)
    }

    /// Horizontal place: -1 left, 0 centre, 1 right; vertical place: -1 top, 0 middle, 1 bottom.
    pub(super) fn anchor(self) -> (i8, i8) {
        match self {
            RunDock::TopLeft => (-1, -1),
            RunDock::Top => (0, -1),
            RunDock::TopRight => (1, -1),
            RunDock::Left => (-1, 0),
            RunDock::Right => (1, 0),
            RunDock::BottomLeft => (-1, 1),
            RunDock::Bottom => (0, 1),
            RunDock::BottomRight => (1, 1),
        }
    }
}

/// What the widget tells the canvas about itself without a redraw.
#[derive(Default)]
pub struct RunExtent {
    /// How far the deck reaches beyond the Run row.
    pub deck: Cell<Pixels>,
}

/// The Run widget as the canvas holds it.
pub struct RunSlot {
    pub view: AnyView,
    pub extent: Rc<RunExtent>,
}

/// A canvas this narrow has the shorter card, without the word on Run.
pub fn narrow(canvas_width: Pixels) -> bool {
    canvas_width < scaled(pill::NARROW)
}

/// The size of the widget's Run row (its column on the left and right edges) in a canvas this wide. The deck comes on
/// top of it, away from the canvas edge, and never moves it.
pub fn pill_size(vertical: bool, canvas_width: Pixels) -> gpui_kit::Size<Pixels> {
    if vertical {
        size(scaled(pill::COLUMN), scaled(pill::COLUMN_LENGTH))
    } else {
        let long = match narrow(canvas_width) {
            true => pill::LENGTH_SHORT,
            false => pill::LENGTH,
        };
        size(scaled(long), scaled(pill::ROW + 2.0 * pill::HAIRLINE))
    }
}

/// What the Run widget can cover from its place `r`: its Run row or column, and the room its deck opens into.
fn covers(canvas: Bounds<Pixels>, dock: RunDock, r: Bounds<Pixels>) -> [Bounds<Pixels>; 2] {
    let deck = deck_room();
    let room = match dock.anchor() {
        (h, 0) => {
            let beside = r.size.width + scaled(pill::BESIDE);
            let long = scaled(pill::DECK_LENGTH).min(canvas.size.width - beside - scaled(2.0 * pill::INSET)).max(Pixels::ZERO);
            let x = if h < 0 { r.left() + beside } else { r.right() - beside - long };
            Bounds::new(point(x, r.top()), size(long, deck))
        }
        (_, 1) => Bounds::new(point(r.left(), r.top() - deck), size(r.size.width, deck)),
        _ => Bounds::new(point(r.left(), r.bottom()), size(r.size.width, deck)),
    };
    [r, room]
}

/// The most room the deck takes beyond the Run row, or beside the column.
pub(super) fn deck_room() -> Pixels {
    scaled(pill::DECK + pill::BAR + 4.0 * pill::HAIRLINE)
}

/// The Run widget in its place, moved so that neither its row nor its deck covers one of `obstacles` (the minimap card,
/// the breadcrumb strip): along a side edge up or down, along the top or bottom edge sideways while there is room, else
/// above (or below) the obstacle. Never outside the canvas.
pub fn place_run(
    canvas: Bounds<Pixels>,
    dock: RunDock,
    obstacles: &[Bounds<Pixels>],
) -> Bounds<Pixels> {
    let vertical = dock.vertical();
    let sz = pill_size(vertical, canvas.size.width);
    let inset = scaled(pill::INSET);
    let (h, v) = dock.anchor();
    let place = |lo: Pixels, extent: Pixels, len: Pixels, a: i8| match a {
        -1 => lo + inset,
        0 => lo + (extent - len) / 2.0,
        _ => lo + extent - inset - len,
    };
    let mut at = point(
        place(canvas.origin.x, canvas.size.width, sz.width, h),
        place(canvas.origin.y, canvas.size.height, sz.height, v),
    );
    let gap = px_space(Space::S);
    let deck = deck_room();
    for _ in 0..4 {
        let [row, room] = covers(canvas, dock, Bounds::new(at, sz));
        let hits = |o: &&Bounds<Pixels>| o.intersects(&row) || o.intersects(&room);
        let Some(hit) = obstacles.iter().find(hits) else {
            break;
        };
        let right_of_middle = hit.center().x > canvas.center().x;
        let left_room = hit.origin.x - gap - sz.width >= canvas.origin.x + inset;
        let right_room = hit.right() + gap + sz.width <= canvas.right() - inset;
        if !vertical && h == 0 && right_of_middle && left_room {
            at.x = hit.origin.x - gap - sz.width;
        } else if !vertical && h == 0 && !right_of_middle && right_room {
            at.x = hit.right() + gap;
        } else if hit.center().y > canvas.center().y {
            // Above it: with the whole column, or with the deck beside the column when only that is in the way.
            let low = match vertical {
                true if hit.intersects(&row) => sz.height,
                true => deck,
                false if v > 0 => sz.height,
                false => sz.height + deck,
            };
            at.y = hit.origin.y - gap - low;
        } else {
            at.y = hit.bottom() + gap + if !vertical && v > 0 { deck } else { Pixels::ZERO };
        }
    }
    at.x = at.x.min(canvas.right() - sz.width).max(canvas.origin.x);
    at.y = at.y.min(canvas.bottom() - sz.height).max(canvas.origin.y);
    // A canvas so low that the column stands beside it.
    if vertical && let Some(hit) = obstacles.iter().find(|o| o.size.width < canvas.size.width && o.intersects(&Bounds::new(at, sz))) {
        at.x = if h < 0 { hit.right() + gap } else { hit.left() - gap - sz.width };
        at.x = at.x.min(canvas.right() - sz.width).max(canvas.origin.x);
    }
    Bounds::new(at, sz)
}

impl CanvasView {
    pub fn run_dock(&self) -> RunDock {
        self.settings.run_widget
    }

    /// Dragged to a place or chosen in View > Run Widget Position; kept for the next session. A place the minimap
    /// group holds is refused (false).
    pub fn set_run_dock(&mut self, dock: RunDock, cx: &mut Context<Self>) -> bool {
        let ok = self.settings.set_run_place(dock);
        if ok {
            self.refit();
            self.save_settings();
        }
        cx.notify();
        ok
    }

    /// Whether the Run widget may be placed at `dock` (the minimap group does not hold it).
    pub fn run_dock_offered(&self, dock: RunDock) -> bool {
        self.settings.run_place_offered(dock)
    }

    pub fn run_widget_shown(&self) -> bool {
        self.settings.run_widget_shown
    }

    pub fn set_run_widget_shown(&mut self, on: bool, cx: &mut Context<Self>) {
        self.settings.set_run_shown(on);
        self.save_settings();
        cx.notify();
    }

    pub fn set_minimap_enabled(&mut self, on: bool, cx: &mut Context<Self>) {
        self.settings.set_minimap_shown(on);
        self.refit();
        self.save_settings();
        cx.notify();
    }

    pub fn controls_shown(&self) -> bool {
        self.settings.controls_shown
    }

    pub fn set_controls_shown(&mut self, on: bool, cx: &mut Context<Self>) {
        self.settings.set_controls_shown(on);
        self.refit();
        self.save_settings();
        cx.notify();
    }

    pub fn minimap_place(&self) -> RunDock {
        self.settings.minimap_place
    }

    /// The minimap group (minimap and controls box) to a corner; refused (false) for an edge or a corner the Run
    /// widget holds.
    pub fn set_minimap_place(&mut self, place: RunDock, cx: &mut Context<Self>) -> bool {
        let ok = self.settings.set_group_place(place);
        if ok {
            self.refit();
            self.save_settings();
        }
        cx.notify();
        ok
    }

    pub fn minimap_place_offered(&self, place: RunDock) -> bool {
        self.settings.group_place_offered(place)
    }

    pub fn set_run_widget(&mut self, view: AnyView, extent: Rc<RunExtent>) {
        self.run_widget = Some(RunSlot { view, extent });
    }

    /// The workflow on screen as it is now.
    pub fn work(&self) -> Arc<graft_graph::GraphDoc> {
        self.editor.doc()
    }

    #[cfg(test)]
    pub fn work_revision(&self) -> graft_graph::Revision {
        self.editor.revision()
    }

    /// The workflow a job runs, or ran a moment ago.
    pub fn tab_of_run(&self, job: &graft_engine::JobId) -> Option<u64> {
        self.owners.ran_in(job)
    }

    /// Runs of a workflow that were asked for and that the engine has not queued yet.
    pub fn runs_on_their_way(&self, uid: u64) -> u32 {
        self.owners.claimed(uid)
    }

    /// Whether a run of a workflow waits, goes or is on its way, as the canvas knows it: also in the moment between the
    /// engine's answer to a Run and its first event.
    pub fn has_runs(&self, uid: u64) -> bool {
        self.owners.live(uid).is_some()
    }

    /// The nodes of the workflow on screen that need a plugin: the shell offers to install it.
    pub fn ask_for_plugins(&mut self, cx: &mut Context<Self>) {
        cx.emit(super::events::CanvasEvent::InstallPlugins);
    }

    /// Whether the Run widget, moved out of the way of `card`, keeps clear of it.
    pub(super) fn run_clears(&self, canvas: Bounds<Pixels>, card: Bounds<Pixels>) -> bool {
        if !self.settings.run_widget_shown {
            return true;
        }
        let dock = self.run_dock();
        let mut obstacles = vec![card];
        obstacles.extend(self.crumb_strip(canvas));
        let r = place_run(canvas, dock, &obstacles);
        !covers(canvas, dock, r).iter().any(|part| part.intersects(&card) || part.top() < canvas.top())
    }

    /// What the Run widget covers: its row or column, and the room its deck opens into.
    pub(super) fn run_covers(&self, canvas: Bounds<Pixels>) -> Option<[Bounds<Pixels>; 2]> {
        self.run_widget.as_ref().filter(|_| self.settings.run_widget_shown)?;
        let (r, _) = self.run_widget_rect(self.run_dock())?;
        Some(covers(canvas, self.run_dock(), r))
    }

    /// The Run widget in its place (positions are the canvas's own: it follows the canvas's size).
    pub(super) fn run_widget_slot(&self) -> Option<AnyElement> {
        if !self.settings.run_widget_shown {
            return None;
        }
        let slot = self.run_widget.as_ref()?;
        // The canvas draws often; the widget only when it has something new.
        let view = crate::kept::kept(slot.view.clone(), StyleRefinement::default().size_full());
        let canvas = self.canvas_bounds()?;
        let (rect, _) = self.run_widget_rect(self.run_dock())?;
        let at = rect.origin - canvas.origin;
        Some(
            div()
                .absolute()
                .left(at.x)
                .top(at.y)
                .w(rect.size.width)
                .h(rect.size.height)
                .child(view)
                .into_any_element(),
        )
    }

    /// The canvas in window coordinates (none before its first layout).
    pub fn canvas_bounds(&self) -> Option<Bounds<Pixels>> {
        self.shared.bounds.get()
    }

    /// What the widget keeps clear of: the minimap group, and the breadcrumb strip.
    fn run_obstacles(&self, canvas: Bounds<Pixels>) -> Vec<Bounds<Pixels>> {
        let mut out: Vec<_> = self
            .group_geometry(canvas)
            .map(|g| g.bounds)
            .into_iter()
            .collect();
        out.extend(self.crumb_strip(canvas));
        out
    }

    fn crumb_strip(&self, canvas: Bounds<Pixels>) -> Option<Bounds<Pixels>> {
        let h = px_space(Space::S) + px_size(Size::Control) + px_space(Space::Xs) * 2.0;
        (!self.crumbs().is_empty()).then(|| Bounds::new(canvas.origin, size(canvas.size.width, h)))
    }

    /// The widget's place in `dock` (window coordinates) and whether it is vertical there.
    pub fn run_widget_rect(&self, dock: RunDock) -> Option<(Bounds<Pixels>, bool)> {
        let canvas = self.canvas_bounds()?;
        Some((
            place_run(canvas, dock, &self.run_obstacles(canvas)),
            dock.vertical(),
        ))
    }

    /// The offered place nearest to `center` (where a dragged widget's centre was let go).
    pub fn nearest_run_dock(&self, center: Point<Pixels>) -> RunDock {
        let dist = |d: RunDock| {
            self.run_widget_rect(d).map_or(f32::MAX, |(r, _)| {
                let c = r.center();
                let (dx, dy) = (f32::from(c.x - center.x), f32::from(c.y - center.y));
                dx * dx + dy * dy
            })
        };
        RunDock::ALL
            .into_iter()
            .filter(|d| self.run_dock_offered(*d))
            .min_by(|a, b| dist(*a).total_cmp(&dist(*b)))
            .unwrap_or(self.run_dock())
    }

    /// How far above the canvas bottom the toast sits: over the widgets on the bottom edge.
    pub(crate) fn notice_lift(&self) -> Pixels {
        let base = px_space(Space::L);
        let Some(canvas) = self.canvas_bounds() else {
            return base;
        };
        let near = canvas.bottom() - scaled(pill::INSET) * 2.0;
        let mut lift = base;
        if self.settings.run_widget_shown
            && let Some((r, false)) = self.run_widget_rect(self.run_dock())
            && r.bottom() > near
        {
            let deck = (self.run_widget.as_ref()).map_or(Pixels::ZERO, |w| w.extent.deck.get());
            lift = lift.max(canvas.bottom() - r.origin.y + deck + px_space(Space::S));
        }
        lift
    }
}

#[cfg(test)]
mod tests {
    use super::super::widgets;
    use super::{RunDock, covers, pill_size, place_run};
    use graft_tokens::canvas::minimap as mm;
    use gpui_kit::{Bounds, Pixels, point, px, size};

    fn canvas() -> Bounds<Pixels> {
        Bounds::new(point(px(0.0), px(0.0)), size(px(1000.0), px(600.0)))
    }

    #[test]
    fn a_narrow_canvas_has_the_shorter_card() {
        let wide = |w: f32| f32::from(pill_size(false, px(w)).width);
        assert_eq!((wide(1000.0), wide(340.0), wide(339.0)), (300.0, 300.0, 236.0));
    }

    /// Whatever the canvas' size, wherever both stand: neither the Run row nor its deck lies under the minimap card.
    #[test]
    fn neither_widget_covers_the_other() {
        let sizes = [
            (mm::MIN_CANVAS, 330.0, Some(mm::MIN)),
            (mm::MIN_CANVAS, 420.0, Some(mm::SIZE)),
            (1100.0, 620.0, Some(mm::MAX)),
            (1600.0, 900.0, Some(mm::MAX)),
            (3000.0, 700.0, Some(mm::SIZE)),
            (360.0, 260.0, None),
            (520.0, 300.0, None),
            (700.0, 190.0, None),
            (999.0, 500.0, None),
        ];
        for (w, h, map) in sizes {
            let canvas = Bounds::new(point(px(40.0), px(30.0)), size(px(w), px(h)));
            for corner in RunDock::CORNERS {
                let g = widgets::group(canvas, corner, map, true).unwrap().bounds;
                for dock in RunDock::ALL.into_iter().filter(|d| *d != corner) {
                    let r = place_run(canvas, dock, &[g]);
                    let covered = covers(canvas, dock, r).iter().any(|part| part.intersects(&g));
                    // Where there is no room for both, the map folds (`CanvasView::run_clears`).
                    assert!(!covered || map.is_some() && h < 500.0, "{corner:?} {dock:?} {w}x{h}: {r:?} {g:?}");
                    assert_eq!(r.intersect(&canvas), r, "{corner:?} {dock:?} {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn the_eight_places_hold_the_widget_at_its_edges() {
        for dock in RunDock::ALL {
            let r = place_run(canvas(), dock, &[]);
            assert!(
                canvas().contains(&r.origin) && canvas().contains(&point(r.right(), r.bottom())),
                "{dock:?}"
            );
            assert_eq!(dock.vertical(), r.size.height > r.size.width);
        }
        assert_eq!(
            place_run(canvas(), RunDock::Bottom, &[]).center().x,
            canvas().center().x
        );
    }

    #[test]
    fn a_narrow_canvas_moves_the_widget_clear_of_the_group() {
        let narrow = Bounds::new(point(px(0.0), px(0.0)), size(px(420.0), px(600.0)));
        let g = widgets::group(narrow, RunDock::BottomRight, Some(mm::SIZE), true)
            .unwrap()
            .bounds;
        let r = place_run(narrow, RunDock::Bottom, &[g]);
        assert!(!r.intersects(&g));
        let g = widgets::group(narrow, RunDock::BottomLeft, Some(mm::SIZE), true)
            .unwrap()
            .bounds;
        let r = place_run(narrow, RunDock::Bottom, &[g]);
        assert!(!r.intersects(&g));
        let g = widgets::group(narrow, RunDock::BottomRight, Some(mm::SIZE), true)
            .unwrap()
            .bounds;
        let r = place_run(narrow, RunDock::Right, &[g]);
        assert!(
            !r.intersects(&g),
            "an edge place steps up out of the corner"
        );
    }
}
