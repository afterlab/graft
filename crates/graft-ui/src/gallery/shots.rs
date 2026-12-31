//! One to three pictures at the top of a page. Nothing is drawn for none.

use gpui_kit::*;
use graft_tokens as tk;
use std::path::PathBuf;

use super::pictures;
use crate::theme;

/// Where each of `count` pictures goes in `width`: x, y, width and height. One takes the width in the shape of a cover;
/// two and three stand beside a large one.
pub fn places(count: usize, width: f32, gap: f32) -> Vec<[f32; 4]> {
    let large = (width - gap) * 2.0 / 3.0;
    let small = width - gap - large;
    // Pictures of pages are 1280 wide and about 700 high.
    let height = large * tk::library::PAGE_RATIO;
    match count {
        0 => Vec::new(),
        1 => vec![[0.0, 0.0, width, width * tk::library::COVER_RATIO]],
        2 => {
            let half = (width - gap) / 2.0;
            let height = half * tk::library::PAGE_RATIO;
            vec![[0.0, 0.0, half, height], [half + gap, 0.0, half, height]]
        }
        _ => {
            let part = (height - gap) / 2.0;
            vec![
                [0.0, 0.0, large, height],
                [large + gap, 0.0, small, part],
                [large + gap, part + gap, small, part],
            ]
        }
    }
}

/// The pictures in `width`, the first one the largest. `over` adds to each what lies on it.
pub fn shots(
    files: &[(PathBuf, SharedString)],
    width: Pixels,
    window: &Window,
    cx: &mut App,
    mut over: impl FnMut(usize, Stateful<Div>, Size<Pixels>, &mut App) -> Stateful<Div>,
) -> Option<Div> {
    let gap = f32::from(theme::px_space(tk::Space::M));
    let places = places(files.len(), f32::from(width), gap);
    let height = (places.iter()).fold(0.0f32, |h, p| h.max(p[1] + p[3]));
    if places.is_empty() {
        return None;
    }
    let radius = theme::px_radius(tk::Radius::Large);
    let all = files.iter().zip(places).enumerate();
    let all = all.map(|(ix, ((path, alt), [x, y, w, h]))| {
        let place = size(px(w), px(h));
        let picture = pictures::picture(path, place, window, cx);
        let shot = div()
            .id(("shot", ix))
            .role(Role::Image)
            .aria_label(alt.clone())
            .absolute()
            .left(px(x))
            .top(px(y))
            .w(px(w))
            .h(px(h))
            .rounded(radius)
            .bg(theme::color(tk::ColorRole::Surface))
            .children(picture.map(|image| {
                img(image)
                    .size_full()
                    .object_fit(ObjectFit::Cover)
                    .rounded(radius)
            }));
        over(ix, shot, place, cx)
    });
    let all: Vec<Stateful<Div>> = all.collect();
    Some(div().relative().w(width).h(px(height)).children(all))
}

#[cfg(test)]
mod tests {
    use super::places;

    #[test]
    fn no_picture_leaves_no_frame_and_the_others_fill_the_width() {
        assert!(places(0, 900.0, 12.0).is_empty());
        for count in 1..=3 {
            let all = places(count, 900.0, 12.0);
            assert_eq!(all.len(), count);
            let right = all.iter().fold(0.0f32, |r, p| r.max(p[0] + p[2]));
            assert!((right - 900.0).abs() < 0.01, "{count}: {right}");
        }
        let three = places(3, 900.0, 12.0);
        let bottom = |p: &[f32; 4]| p[1] + p[3];
        assert!((bottom(&three[0]) - bottom(&three[2])).abs() < 0.01);
        assert!(three[0][2] > three[1][2] * 1.9);
    }
}
