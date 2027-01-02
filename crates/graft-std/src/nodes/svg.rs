//! SVG to PNG (`docs/contracts/std-nodes.md`): draws an SVG file with resvg into a PNG in the session
//! folder, which the picture nodes take.

use super::*;
use crate::args::out;
use crate::svg::{Svg, parse_color};
use sha2::{Digest, Sha256};
use std::path::Path;

pub(super) fn svg_to_png(ctx: &RustCtx<'_>, a: &Args<'_>) -> Result<Outputs, NodeError> {
    let invalid = |m: String| NodeError::Invalid(m);
    let file = a
        .opt_file("file")?
        .ok_or_else(|| invalid("file has no value".into()))?;
    let side = |name: &str| -> Result<u32, NodeError> {
        let v = a.int(name)?;
        u32::try_from(v).map_err(|_| invalid(format!("{name} must be 0 or more")))
    };
    let (width, height) = (side("width")?, side("height")?);
    let background = parse_color(a.opt_string("background")?.unwrap_or("")).map_err(invalid)?;
    let path = Path::new(&file.path);
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let svg = Svg::load(path).map_err(|e| invalid(format!("{name}: {e}")))?;
    let (png, _, _) = svg
        .to_png(width, height, background)
        .map_err(|e| invalid(format!("{name}: {e}")))?;
    let dir = ctx
        .temp_dir
        .ok_or_else(|| invalid("drawing an SVG needs a session folder".into()))?;
    std::fs::create_dir_all(dir)?;
    let sha = format!("{:x}", Sha256::digest(&png));
    // Not by the name of the file: it can be a file of an asset, whose name no program is told, and a picture is known to
    // the tools by its path.
    let target = dir.join(format!("drawing-{}.png", &sha[..16]));
    if !target.is_file() {
        graft_types::fs_util::write_atomic(&target, &png)?;
    }
    Ok(out(
        "image",
        RValue::Const(ConstValue::File(FileRef {
            path: target.to_string_lossy().into_owned(),
            sha256: Some(graft_types::Sha256::new(sha)),
        })),
    ))
}
