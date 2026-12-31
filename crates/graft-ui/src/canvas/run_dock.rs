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
use super::widgets;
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
    /// Its bar sweeps: it moves with every picture of the canvas.
    pub sweeps: Cell<bool>,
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

/// The Run widget in its place, moved clear of `obstacles` (the minimap group, the breadcrumb strip): along a side
/// edge up or down, along the top or bottom edge sideways while there is room, else above (or below) the obstacle.
/// Never outside the canvas.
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
    for _ in 0..3 {
        let rect = Bounds::new(at, sz);
        let Some(hit) = obstacles.iter().find(|o| o.intersects(&rect)) else {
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
            at.y = hit.origin.y - gap - sz.height;
        } else {
            at.y = hit.bottom() + gap;
        }
    }
    at.x = at.x.min(canvas.right() - sz.width).max(canvas.origin.x);
    at.y = at.y.min(canvas.bottom() - sz.height).max(canvas.origin.y);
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

    pub fn minimap_enabled(&self) -> bool {
        self.settings.minimap
    }

    pub fn set_minimap_enabled(&mut self, on: bool, cx: &mut Context<Self>) {
        self.settings.set_minimap_shown(on);
        self.save_settings();
        cx.notify();
    }

    pub fn controls_shown(&self) -> bool {
        self.settings.controls_shown
    }

    pub fn set_controls_shown(&mut self, on: bool, cx: &mut Context<Self>) {
        self.settings.set_controls_shown(on);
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

    /// The minimap group as drawn now: the minimap only when it has something to show, the controls box when it is on.
    pub(super) fn group_geometry(&self, canvas: Bounds<Pixels>) -> Option<widgets::Group> {
        widgets::group(
            canvas,
            self.settings.minimap_place,
            self.minimap_shown(),
            self.settings.controls_shown,
        )
    }

    /// The Run widget in its place (positions are the canvas's own: it follows the canvas's size).
    pub(super) fn run_widget_slot(&self) -> Option<AnyElement> {
        if !self.settings.run_widget_shown {
            return None;
        }
        let slot = self.run_widget.as_ref()?;
        // The canvas draws often; the widget only when it has something new, or with the canvas while its bar sweeps.
        let view = match slot.extent.sweeps.get() {
            true => slot.view.clone().into_any_element(),
            false => (slot.view.clone())
                .cached(StyleRefinement::default().size_full())
                .into_any_element(),
        };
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
        if !self.crumbs().is_empty() {
            let h = px_space(Space::S) + px_size(Size::Control) + px_space(Space::Xs) * 2.0;
            out.push(Bounds::new(canvas.origin, size(canvas.size.width, h)));
        }
        out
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
    use super::{RunDock, pill, pill_size, place_run, scaled, widgets};
    use gpui_kit::{Bounds, Pixels, point, px, size};

    fn canvas() -> Bounds<Pixels> {
        Bounds::new(point(px(0.0), px(0.0)), size(px(1000.0), px(600.0)))
    }

    #[test]
    fn a_narrow_canvas_has_the_shorter_card() {
        let wide = |w: f32| f32::from(pill_size(false, px(w)).width);
        assert_eq!((wide(1000.0), wide(340.0), wide(339.0)), (300.0, 300.0, 236.0));
    }

    /// The minimap group stands in a bottom corner: the longer card at the bottom, and its deck, stay clear of it.
    #[test]
    fn the_deck_stays_clear_of_the_minimap() {
        for corner in RunDock::CORNERS {
            for width in [360.0, 520.0, 700.0, 1000.0] {
                let canvas = Bounds::new(point(px(0.0), px(0.0)), size(px(width), px(700.0)));
                let g = widgets::group(canvas, corner, true, true).unwrap().bounds;
                let deck = scaled(pill::DECK + pill::BAR);
                for dock in [RunDock::Top, RunDock::Bottom] {
                    let mut r = place_run(canvas, dock, &[g]);
                    assert!(!r.intersects(&g), "{corner:?} {dock:?} {width}");
                    if dock == RunDock::Bottom {
                        r.origin.y -= deck;
                    }
                    r.size.height += deck;
                    assert!(!r.intersects(&g), "the deck, {corner:?} {dock:?} {width}");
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
        let g = widgets::group(narrow, RunDock::BottomRight, true, true)
            .unwrap()
            .bounds;
        let r = place_run(narrow, RunDock::Bottom, &[g]);
        assert!(!r.intersects(&g));
        let g = widgets::group(narrow, RunDock::BottomLeft, true, true)
            .unwrap()
            .bounds;
        let r = place_run(narrow, RunDock::Bottom, &[g]);
        assert!(!r.intersects(&g));
        let g = widgets::group(narrow, RunDock::BottomRight, true, true)
            .unwrap()
            .bounds;
        let r = place_run(narrow, RunDock::Right, &[g]);
        assert!(
            !r.intersects(&g),
            "an edge place steps up out of the corner"
        );
    }
}
