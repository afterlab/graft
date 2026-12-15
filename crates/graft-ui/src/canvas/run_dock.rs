//! Where the floating Run widget sits: one of eight docks inside the canvas (an edge's centre or a
//! corner), kept in the canvas settings. The widget is vertical on the left and right edges and
//! horizontal elsewhere; it keeps clear of the minimap and zoom controls (bottom-right) and of the
//! subgraph breadcrumb (top-left) by moving along its edge, or stacking above them in their corner.

use gpui_kit::*;
use graft_tokens::{Size, Space, canvas::run_pill as pill};
use serde::{Deserialize, Serialize};

use super::view::CanvasView;
use crate::theme::{px_size, px_space};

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

    /// The View > Run Widget Position row.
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

    /// Horizontal place: -1 left, 0 centre, 1 right; vertical place: -1 top, 0 middle, 1 bottom.
    fn anchor(self) -> (i8, i8) {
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

/// The widget's size in a dock.
pub fn pill_size(vertical: bool) -> gpui_kit::Size<Pixels> {
    let (long, thick) = (px(pill::length()), px(pill::THICKNESS));
    if vertical {
        size(thick, long)
    } else {
        size(long, thick)
    }
}

impl CanvasView {
    pub fn run_dock(&self) -> RunDock {
        self.settings.run_widget
    }

    /// Dragged to a dock or chosen in View > Run Widget Position; kept for the next session.
    pub fn set_run_dock(&mut self, dock: RunDock, cx: &mut Context<Self>) {
        if self.settings.run_widget != dock {
            self.settings.run_widget = dock;
            self.save_settings();
        }
        cx.notify();
    }

    pub fn set_run_widget(&mut self, view: AnyView) {
        self.run_widget = Some(view);
    }

    /// The Run widget in its dock (positions are the canvas's own: it follows the canvas's size).
    pub(super) fn run_widget_slot(&self) -> Option<AnyElement> {
        let view = self.run_widget.clone()?;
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

    /// What the widget keeps clear of: the minimap and zoom controls corner, and the breadcrumb strip.
    fn run_obstacles(&self, canvas: Bounds<Pixels>) -> Vec<Bounds<Pixels>> {
        let (m, s) = (px_space(Space::M), px_space(Space::S));
        let minimap = if self.minimap_room() {
            px_size(Size::MinimapHeight) + s
        } else {
            Pixels::ZERO
        };
        // The zoom controls: one row of quiet buttons; their width is the percentage with its chevron, the
        // Fit and Snap buttons and the gaps (Snap drops out on a narrow canvas).
        let zoom_h = px_size(Size::Control);
        let zoom_w = px_size(Size::ZoomPercent)
            + px_size(Size::Control) * if self.canvas_narrow() { 2.0 } else { 3.0 }
            + px_space(Space::S) * 4.0;
        let corner_h = m + minimap + zoom_h;
        let mut out = vec![Bounds::new(
            point(
                canvas.right() - m - zoom_w.max(px_size(Size::MinimapWidth)),
                canvas.bottom() - corner_h,
            ),
            size(zoom_w.max(px_size(Size::MinimapWidth)) + m, corner_h),
        )];
        if !self.crumbs().is_empty() {
            let h = px_space(Space::S) + px_size(Size::Control) + px_space(Space::Xs) * 2.0;
            out.push(Bounds::new(canvas.origin, size(canvas.size.width, h)));
        }
        out
    }

    /// The widget's place in `dock` (window coordinates) and whether it is vertical there.
    pub fn run_widget_rect(&self, dock: RunDock) -> Option<(Bounds<Pixels>, bool)> {
        let canvas = self.canvas_bounds()?;
        let vertical = dock.vertical();
        let sz = pill_size(vertical);
        let inset = px(pill::INSET);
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
        // Move away from what it would cover: along a side edge up or down, along the top or bottom edge
        // sideways while there is room, else above (or below) the obstacle.
        for _ in 0..3 {
            let rect = Bounds::new(at, sz);
            let Some(hit) = self
                .run_obstacles(canvas)
                .into_iter()
                .find(|o| o.intersects(&rect))
            else {
                break;
            };
            let sideways =
                !vertical && h == 0 && hit.origin.x - gap - sz.width >= canvas.origin.x + inset;
            if sideways {
                at.x = hit.origin.x - gap - sz.width;
            } else if hit.origin.y > canvas.origin.y + canvas.size.height / 2.0 {
                at.y = hit.origin.y - gap - sz.height;
            } else {
                at.y = hit.bottom() + gap;
            }
        }
        // Never outside the canvas, even when it is smaller than the widget wants.
        at.x = at.x.min(canvas.right() - sz.width).max(canvas.origin.x);
        at.y = at.y.min(canvas.bottom() - sz.height).max(canvas.origin.y);
        Some((Bounds::new(at, sz), vertical))
    }

    /// The dock whose place is nearest to `center` (where a dragged widget's centre was let go).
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
            .min_by(|a, b| dist(*a).total_cmp(&dist(*b)))
            .unwrap_or_default()
    }

    /// How far above the canvas bottom the toast sits: over the widget when the widget is on the bottom edge, and
    /// above the model downloads card when that card shows (small windows: the card covers the canvas bottom).
    pub(super) fn notice_lift(&self) -> Pixels {
        let base = px_space(Space::L);
        let Some(canvas) = self.canvas_bounds() else {
            return base;
        };
        let lift = match self.run_widget_rect(self.run_dock()) {
            Some((r, false)) if r.bottom() > canvas.bottom() - px(pill::INSET) * 2.0 => {
                base.max(canvas.bottom() - r.origin.y + px_space(Space::S))
            }
            _ => base,
        };
        crate::models::toast_lift(canvas, lift)
    }
}
