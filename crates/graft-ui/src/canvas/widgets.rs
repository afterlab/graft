//! The canvas widgets' shared placement: the minimap group (the minimap with its controls box on the outer side,
//! one of the four corners) and the press-and-drag both draggable widgets use. Pure geometry, so the rules are
//! tested without a window.

use gpui_kit::*;
use graft_tokens::{Size, Space, canvas::run_pill as pill};

use super::run_dock::RunDock;
use crate::theme::{px_size, px_space, scaled};

/// Where the minimap group's parts sit in a canvas (window coordinates).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Group {
    pub minimap: Option<Bounds<Pixels>>,
    pub controls: Option<Bounds<Pixels>>,
    /// Both together.
    pub bounds: Bounds<Pixels>,
}

/// The group in `corner`: the controls box as wide as the minimap and as high as the Run widget, on the outer side
/// (below the minimap in the bottom corners, above it in the top corners). Alone, either part sits at the edge.
pub fn group(
    canvas: Bounds<Pixels>,
    corner: RunDock,
    minimap: bool,
    controls: bool,
) -> Option<Group> {
    if !minimap && !controls {
        return None;
    }
    let (w, map_h, ctl_h) = (
        px_size(Size::MinimapWidth),
        px_size(Size::MinimapHeight),
        scaled(pill::THICKNESS),
    );
    let (m, gap) = (px_space(Space::M), px_space(Space::S));
    let (right, bottom) = (corner.anchor().0 > 0, corner.anchor().1 > 0);
    let x = if right {
        canvas.right() - m - w
    } else {
        canvas.left() + m
    };
    let zero = Pixels::ZERO;
    let total = (if minimap { map_h } else { zero })
        + (if minimap && controls { gap } else { zero })
        + (if controls { ctl_h } else { zero });
    let mut y = if bottom {
        canvas.bottom() - m - total
    } else {
        canvas.top() + m
    };
    let mut take = |h: Pixels| {
        let r = Bounds::new(point(x, y), size(w, h));
        y += h + gap;
        r
    };
    let (minimap, controls) = if bottom {
        let map = minimap.then(|| take(map_h));
        (map, controls.then(|| take(ctl_h)))
    } else {
        let ctl = controls.then(|| take(ctl_h));
        (minimap.then(|| take(map_h)), ctl)
    };
    let all = [minimap, controls]
        .into_iter()
        .flatten()
        .reduce(|a, b| a.union(&b))?;
    Some(Group {
        minimap,
        controls,
        bounds: all,
    })
}

/// A press on a draggable widget until it is let go: where in the widget it was grabbed and where the pointer is.
#[derive(Clone, Copy, Debug)]
pub struct Press {
    pub grab: Point<Pixels>,
    pub start: Point<Pixels>,
    pub at: Point<Pixels>,
    pub moved: bool,
}

/// The pointer must travel this far before a press becomes a drag (a click on a button stays a click).
const DRAG_START: f32 = 4.0;

impl Press {
    pub fn new(at: Point<Pixels>, origin: Point<Pixels>) -> Self {
        Self {
            grab: at - origin,
            start: at,
            at,
            moved: false,
        }
    }

    /// Follows the pointer; true while it is a drag.
    pub fn follow(&mut self, at: Point<Pixels>) -> bool {
        self.at = at;
        if !self.moved
            && f32::from(at.x - self.start.x).hypot(f32::from(at.y - self.start.y)) >= DRAG_START
        {
            self.moved = true;
        }
        self.moved
    }

    /// Where the widget's centre is, for a widget of `size`.
    pub fn center(&self, size: gpui_kit::Size<Pixels>) -> Point<Pixels> {
        self.at - self.grab + point(size.width / 2.0, size.height / 2.0)
    }
}

/// While a widget is pressed: follows the pointer anywhere in the window and ends the press on release.
pub fn tracker<T: 'static>(
    weak: WeakEntity<T>,
    on_move: fn(&mut T, Point<Pixels>, &mut Context<T>),
    on_up: fn(&mut T, Point<Pixels>, &mut Context<T>),
) -> AnyElement {
    canvas(
        |_, _, _| {},
        move |_, _, window, _| {
            let w = weak.clone();
            window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                if phase == DispatchPhase::Capture {
                    w.update(cx, |this, cx| on_move(this, e.position, cx)).ok();
                }
            });
            let w = weak.clone();
            window.on_mouse_event(move |e: &MouseUpEvent, phase, _, cx| {
                if phase == DispatchPhase::Capture && e.button == MouseButton::Left {
                    w.update(cx, |this, cx| on_up(this, e.position, cx)).ok();
                }
            });
        },
    )
    .absolute()
    .size_0()
    .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::{Press, RunDock, Space, group, pill, px_space, scaled};
    use gpui_kit::{Bounds, Pixels, point, px, size};

    fn canvas() -> Bounds<Pixels> {
        Bounds::new(point(px(100.0), px(50.0)), size(px(1200.0), px(700.0)))
    }

    #[test]
    fn the_controls_sit_on_the_outer_side_of_the_minimap() {
        for (corner, outer_is_below) in [
            (RunDock::BottomRight, true),
            (RunDock::BottomLeft, true),
            (RunDock::TopRight, false),
            (RunDock::TopLeft, false),
        ] {
            let g = group(canvas(), corner, true, true).unwrap();
            let (map, ctl) = (g.minimap.unwrap(), g.controls.unwrap());
            assert_eq!(ctl.size.width, map.size.width, "as wide as the minimap");
            assert_eq!(
                ctl.size.height,
                scaled(pill::THICKNESS),
                "as high as the Run widget"
            );
            assert_eq!(ctl.origin.x, map.origin.x);
            assert_eq!(ctl.origin.y > map.origin.y, outer_is_below, "{corner:?}");
            let edge = if outer_is_below {
                canvas().bottom() - ctl.bottom()
            } else {
                ctl.top() - canvas().top()
            };
            assert_eq!(
                edge,
                px_space(Space::M),
                "the controls are the part at the canvas edge"
            );
            assert!(!map.intersects(&ctl));
        }
    }

    #[test]
    fn the_group_follows_its_side() {
        let right = group(canvas(), RunDock::TopRight, true, true)
            .unwrap()
            .bounds;
        let left = group(canvas(), RunDock::TopLeft, true, true)
            .unwrap()
            .bounds;
        assert_eq!(canvas().right() - right.right(), px_space(Space::M));
        assert_eq!(left.left() - canvas().left(), px_space(Space::M));
    }

    #[test]
    fn the_controls_stay_alone_in_their_corner_when_there_is_no_minimap() {
        let g = group(canvas(), RunDock::BottomRight, false, true).unwrap();
        assert_eq!(g.minimap, None);
        let ctl = g.controls.unwrap();
        assert_eq!(
            ctl,
            group(canvas(), RunDock::BottomRight, true, true)
                .unwrap()
                .controls
                .unwrap(),
            "same place with or without the minimap"
        );
        let top = group(canvas(), RunDock::TopLeft, false, true)
            .unwrap()
            .controls
            .unwrap();
        assert_eq!(
            top,
            group(canvas(), RunDock::TopLeft, true, true)
                .unwrap()
                .controls
                .unwrap()
        );
        assert!(group(canvas(), RunDock::TopLeft, false, false).is_none());
        let map = group(canvas(), RunDock::BottomRight, true, false).unwrap();
        assert_eq!(
            (map.controls, map.minimap.unwrap().bottom()),
            (None, canvas().bottom() - px_space(Space::M))
        );
    }

    #[test]
    fn a_press_becomes_a_drag_after_a_few_pixels() {
        let mut p = Press::new(point(px(10.0), px(10.0)), point(px(0.0), px(0.0)));
        assert!(!p.follow(point(px(12.0), px(11.0))));
        assert!(p.follow(point(px(20.0), px(10.0))));
        assert!(p.follow(point(px(10.0), px(10.0))), "a drag stays a drag");
    }
}
