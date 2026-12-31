//! Where a dialog stands that points at something on screen ([`super::Dialog::beside`]), and the scrim around that.

use gpui_kit::*;

/// The room a dialog gets, and where in it it stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Place {
    pub area: Bounds<Pixels>,
    pub stands: Stands,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stands {
    /// Under what it points at.
    Top,
    /// Above it.
    Bottom,
    /// Beside it, or in the middle of the window when there is room nowhere.
    Middle,
}

/// The place for a dialog `width` wide beside `target` in a window of `room`: under or above it, whichever has more
/// room and at least `least`, else at its right or left, else the middle of the window.
pub(super) fn place(
    target: Bounds<Pixels>,
    room: Size<Pixels>,
    width: Pixels,
    gap: Pixels,
    least: Pixels,
) -> Place {
    let w = width.min(room.width - gap * 2.0);
    let (over, under) = (
        target.top() - gap * 2.0,
        room.height - target.bottom() - gap * 2.0,
    );
    if over.max(under) >= least {
        let x = (target.center().x - w / 2.0)
            .min(room.width - w - gap)
            .max(gap);
        return if under >= over {
            Place {
                area: Bounds::new(point(x, target.bottom() + gap), size(w, under)),
                stands: Stands::Top,
            }
        } else {
            Place {
                area: Bounds::new(point(x, gap), size(w, over)),
                stands: Stands::Bottom,
            }
        };
    }
    let tall = room.height - gap * 2.0;
    let x = if room.width - target.right() - gap * 2.0 >= w {
        target.right() + gap
    } else if target.left() - gap * 2.0 >= w {
        target.left() - gap - w
    } else {
        (room.width - w) / 2.0
    };
    Place {
        area: Bounds::new(point(x, gap), size(w, tall)),
        stands: Stands::Middle,
    }
}

/// The window without `target`: over it, under it, left and right of it.
pub(super) fn around(target: Bounds<Pixels>, room: Size<Pixels>) -> [Bounds<Pixels>; 4] {
    let zero = Pixels::ZERO;
    let (left, right) = (target.left().max(zero), target.right().min(room.width));
    let (top, bottom) = (target.top().max(zero), target.bottom().min(room.height));
    [
        Bounds::new(point(zero, zero), size(room.width, top)),
        Bounds::new(point(zero, bottom), size(room.width, room.height - bottom)),
        Bounds::new(point(zero, top), size(left, bottom - top)),
        Bounds::new(point(right, top), size(room.width - right, bottom - top)),
    ]
}

#[cfg(test)]
mod tests {
    use super::{Place, Stands, around, place};
    use gpui_kit::{Bounds, Pixels, point, px, size};

    fn at(x: f32, y: f32, w: f32, h: f32) -> Bounds<Pixels> {
        Bounds::new(point(px(x), px(y)), size(px(w), px(h)))
    }

    fn placed(target: Bounds<Pixels>, w: f32, h: f32) -> Place {
        place(target, size(px(w), px(h)), px(440.0), px(12.0), px(180.0))
    }

    #[test]
    fn a_dialog_never_covers_what_it_points_at_while_there_is_room() {
        for (target, stands) in [
            (at(700.0, 960.0, 40.0, 30.0), Stands::Bottom),
            (at(300.0, 60.0, 200.0, 80.0), Stands::Top),
            (at(100.0, 20.0, 300.0, 960.0), Stands::Middle),
            (at(1100.0, 20.0, 480.0, 960.0), Stands::Middle),
        ] {
            let p = placed(target, 1600.0, 1000.0);
            assert_eq!(p.stands, stands, "{target:?}");
            assert!(!p.area.intersects(&target), "{target:?}: {p:?}");
        }
    }

    #[test]
    fn it_stays_in_the_window() {
        // At the right edge, and in a window smaller than the dialog wants.
        for (target, w, h) in [
            (at(1570.0, 970.0, 28.0, 28.0), 1600.0, 1000.0),
            (at(20.0, 300.0, 40.0, 20.0), 400.0, 350.0),
            (at(0.0, 0.0, 400.0, 350.0), 400.0, 350.0),
        ] {
            let a = placed(target, w, h).area;
            assert!(
                a.left() >= px(0.0)
                    && a.top() >= px(0.0)
                    && a.right() <= px(w)
                    && a.bottom() <= px(h),
                "{a:?}"
            );
        }
    }

    #[test]
    fn the_scrim_leaves_the_target_free() {
        let target = at(100.0, 100.0, 50.0, 50.0);
        let parts = around(target, size(px(400.0), px(300.0)));
        assert!(parts.iter().all(|p| !p.intersects(&target)));
        let area = |b: &Bounds<Pixels>| f32::from(b.size.width) * f32::from(b.size.height);
        assert_eq!(
            parts.iter().map(area).sum::<f32>() + area(&target),
            400.0 * 300.0
        );
    }
}
