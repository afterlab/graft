//! The SVG to PNG node draws a file into a PNG in the session folder.

use graft_std::{BankSource, RValue, RustCtx, node};
use graft_types::*;
use std::collections::BTreeMap;

fn run(
    dir: &std::path::Path,
    svg: &str,
    width: i64,
    background: &str,
) -> Result<std::path::PathBuf, String> {
    let file = dir.join("mark.svg");
    std::fs::write(&file, svg).unwrap();
    let inputs = BTreeMap::from([
        (
            PortName::new("file"),
            RValue::Const(ConstValue::File(FileRef {
                path: file.to_string_lossy().into_owned(),
                sha256: None,
            })),
        ),
        (
            PortName::new("width"),
            RValue::Const(ConstValue::Int(width)),
        ),
        (PortName::new("height"), RValue::Const(ConstValue::Int(0))),
        (PortName::new("background"), RValue::string(background)),
    ]);
    let banks = BankSource::empty();
    let never = || false;
    let mut ctx = RustCtx::new("n_draw", &banks, &never);
    let temp = dir.join("temp");
    ctx.temp_dir = Some(&temp);
    let out = node("std.svg_to_png")
        .unwrap()
        .run(&ctx, inputs)
        .map_err(|e| e.to_string())?;
    match &out[&PortName::new("image")] {
        RValue::Const(ConstValue::File(f)) => Ok(f.path.clone().into()),
        other => panic!("{other:?}"),
    }
}

#[test]
fn it_draws_a_png_and_refuses_what_is_not_an_svg() {
    let dir = std::env::temp_dir().join(format!("graft-svg-node-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="5"><rect width="5" height="5" fill="#00f"/></svg>"##;
    let png = run(&dir, svg, 100, "#ffffff").unwrap();
    let picture = resvg::tiny_skia::Pixmap::load_png(&png).unwrap();
    assert_eq!((picture.width(), picture.height()), (100, 50));
    let pixel = |x| picture.pixel(x, 25).unwrap();
    assert_eq!((pixel(10).blue(), pixel(10).red()), (255, 0));
    assert_eq!(
        (pixel(90).red(), pixel(90).green(), pixel(90).blue()),
        (255, 255, 255)
    );
    assert!(
        run(&dir, "<p>no</p>", 0, "")
            .unwrap_err()
            .contains("not an SVG")
    );
    // A file made to overflow the stack or to draw for hours ends in an error that names it.
    let blurs = r#"<feGaussianBlur stdDeviation="9"/>"#.repeat(900);
    let shapes = r##"<rect width="10" height="5" filter="url(#f)"/>"##.repeat(900);
    let heavy = format!(r#"<filter id="f">{blurs}</filter>{shapes}"#);
    let masks: String = (0..20_000)
        .map(|i| {
            let next = i + 1;
            format!(r##"<mask id="m{i}"><rect width="9" height="9" mask="url(#m{next})"/></mask>"##)
        })
        .collect();
    let deep = masks + r##"<rect width="9" height="9" mask="url(#m0)"/>"##;
    for (body, says) in [(heavy, "too much work"), (deep, "deep")] {
        let svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="5">{body}</svg>"#
        );
        let why = run(&dir, &svg, 4000, "").unwrap_err();
        assert!(why.contains("mark.svg: ") && why.contains(says), "{why}");
    }
    assert!(
        run(&dir, svg, 0, "purple")
            .unwrap_err()
            .contains("not a colour")
    );
    std::fs::remove_dir_all(dir).unwrap();
}
