//! The canvas widgets' shared placement: the minimap card (the map with its bar on the outer side, in one of the four
//! corners) and the press-and-drag both draggable widgets use. Pure geometry, so the rules are
//! tested without a window.

use gpui_kit::*;
use graft_tokens::canvas::{minimap as mm, run_pill as pill};
use graft_tokens::{ColorRole, Radius};

use super::run_dock::RunDock;
use crate::theme::{self, scaled};

/// Where the parts of the minimap card sit in a canvas (window coordinates).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Group {
    pub minimap: Option<Bounds<Pixels>>,
    pub controls: Option<Bounds<Pixels>>,
    /// The card.
    pub bounds: Bounds<Pixels>,
}

impl Group {
    /// The bar with its first button alone, in its `corner`.
    pub fn one_button(self, corner: RunDock) -> Self {
        let wide = scaled(mm::BUTTON_NARROW + 2.0 * (pill::PAD + pill::HAIRLINE));
        let shrink = |r: Bounds<Pixels>| {
            let less = self.bounds.size.width - wide;
            let x = if corner.anchor().0 > 0 { r.left() + less } else { r.left() };
            Bounds::new(point(x, r.top()), size(r.size.width - less, r.size.height))
        };
        Self { minimap: None, controls: self.controls.map(shrink), bounds: shrink(self.bounds) }
    }
}

/// The bar with its line to the map and the card's own lines (design px): what the card is higher than its map.
pub fn bar_height() -> f32 {
    pill::ROW + 3.0 * pill::HAIRLINE
}

/// The card in `corner`: the map (`map`: its card's width and its height, design px) and the bar, as high as the Run
/// row, on the outer side: under the map in the bottom corners, over it in the top corners. The bar alone, or the map
/// alone, is a card too.
pub fn group(canvas: Bounds<Pixels>, corner: RunDock, map: Option<[f32; 2]>, controls: bool) -> Option<Group> {
    if map.is_none() && !controls {
        return None;
    }
    let line = scaled(pill::HAIRLINE);
    let inset = scaled(pill::INSET);
    let (right, bottom) = (corner.anchor().0 > 0, corner.anchor().1 > 0);
    let (w, map_h) = map.map_or((scaled(mm::SIZE[0]), Pixels::ZERO), |[w, h]| (scaled(w), scaled(h)));
    let bar_h = if controls { scaled(pill::ROW) } else { Pixels::ZERO };
    let between = if map.is_some() && controls { line } else { Pixels::ZERO };
    let h = map_h + between + bar_h + line * 2.0;
    let x = if right { canvas.right() - inset - w } else { canvas.left() + inset };
    let y = if bottom { canvas.bottom() - inset - h } else { canvas.top() + inset };
    let part = |top: Pixels, h: Pixels| Bounds::new(point(x + line, y + line + top), size(w - line * 2.0, h));
    let (map_top, bar_top) = if bottom { (Pixels::ZERO, map_h + between) } else { (bar_h + between, Pixels::ZERO) };
    Some(Group {
        minimap: map.map(|_| part(map_top, map_h)),
        controls: controls.then(|| part(bar_top, bar_h)),
        bounds: Bounds::new(point(x, y), size(w, h)),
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

/// The places a widget can be dropped at while it is dragged, the nearest one lit; `from`: the corner of what draws them.
pub fn drop_places(places: Vec<(bool, Bounds<Pixels>)>, from: Point<Pixels>) -> impl Iterator<Item = Div> {
    places.into_iter().map(move |(lit, r)| {
        let at = r.origin - from;
        let accent = theme::color(ColorRole::Accent);
        let edge = if lit { accent } else { theme::color(ColorRole::Border).opacity(pill::TARGET_ALPHA * 2.0) };
        div()
            .absolute()
            .left(at.x)
            .top(at.y)
            .w(r.size.width)
            .h(r.size.height)
            .rounded(theme::px_radius(Radius::Medium))
            .border_2()
            .border_color(edge)
            .bg(accent.opacity(if lit { pill::TARGET_ALPHA } else { 0.0 }))
    })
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
    use super::{Press, RunDock, group, mm, pill, scaled};
    use gpui_kit::{Bounds, Pixels, point, px, size};

    fn canvas() -> Bounds<Pixels> {
        Bounds::new(point(px(100.0), px(50.0)), size(px(1200.0), px(700.0)))
    }

    #[test]
    fn the_bar_is_on_the_outer_side_of_the_map_in_one_card() {
        for corner in RunDock::CORNERS {
            let g = group(canvas(), corner, Some(mm::SIZE), true).unwrap();
            let (map, bar) = (g.minimap.unwrap(), g.controls.unwrap());
            assert_eq!((map.size.width, map.left()), (bar.size.width, bar.left()));
            assert_eq!(bar.size.height, scaled(pill::ROW), "as high as the Run row");
            let (h, v) = corner.anchor();
            let apart = if v > 0 { bar.top() - map.bottom() } else { map.top() - bar.bottom() };
            assert_eq!(apart, scaled(pill::HAIRLINE), "{corner:?}");
            let edge = if v > 0 { canvas().bottom() - g.bounds.bottom() } else { g.bounds.top() - canvas().top() };
            let side = if h > 0 { canvas().right() - g.bounds.right() } else { g.bounds.left() - canvas().left() };
            assert_eq!((edge, side), (scaled(pill::INSET), scaled(pill::INSET)), "as far from the edge as the Run widget");
        }
    }

    #[test]
    fn the_bar_stays_where_it_is_without_the_map() {
        for corner in RunDock::CORNERS {
            let whole = group(canvas(), corner, Some(mm::SIZE), true).unwrap();
            let bar = group(canvas(), corner, None, true).unwrap();
            assert_eq!((bar.minimap, bar.controls), (None, whole.controls), "{corner:?}");
            assert!(group(canvas(), corner, None, false).is_none());
            let map = group(canvas(), corner, Some(mm::SIZE), false).unwrap();
            assert_eq!(map.controls, None);
        }
    }

    #[test]
    fn a_press_becomes_a_drag_after_a_few_pixels() {
        let mut p = Press::new(point(px(10.0), px(10.0)), point(px(0.0), px(0.0)));
        assert!(!p.follow(point(px(12.0), px(11.0))));
        assert!(p.follow(point(px(20.0), px(10.0))));
        assert!(p.follow(point(px(10.0), px(10.0))), "a drag stays a drag");
    }
}
