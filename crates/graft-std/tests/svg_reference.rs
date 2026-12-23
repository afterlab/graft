//! A drawing comes out as another renderer (librsvg) draws it: `fixtures/svg/shapes.png` was made with
//! `rsvg-convert -w 320 shapes.svg`. Edges are anti-aliased differently, so a small difference is allowed.

use graft_std::svg::Svg;
use resvg::tiny_skia::Pixmap;
use std::path::Path;

#[test]
fn a_drawing_renders_like_the_reference() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/svg");
    let svg = Svg::load(&dir.join("shapes.svg")).unwrap();
    let (png, w, h) = svg.to_png(320, 0, None).unwrap();
    let ours = Pixmap::decode_png(&png).unwrap();
    let theirs = Pixmap::load_png(dir.join("shapes.png")).unwrap();
    assert_eq!((w, h), (theirs.width(), theirs.height()));
    let differences: Vec<u32> = ours
        .data()
        .iter()
        .zip(theirs.data())
        .map(|(a, b)| u32::from(a.abs_diff(*b)))
        .collect();
    let mean = f64::from(differences.iter().sum::<u32>()) / differences.len() as f64;
    let far = differences.iter().filter(|d| **d > 40).count();
    assert!(mean < 1.0, "mean difference {mean}");
    assert!(far < differences.len() / 200, "{far} values differ a lot");
}
