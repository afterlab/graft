//! The material viewer (a `material.json` and its maps): a sphere, a plane or a cube wearing the
//! material, drawn by the mesh viewer's CPU rasteriser with a GGX shader, or one map alone. In the
//! Outputs dock the shape and the light turn; a node body shows a still.

pub(crate) mod load;
mod shade;
mod view;

pub use view::{MaterialLayout, MaterialViewer};

/// The mime of a saved material: its `material.json`.
pub const MIME: &str = "application/vnd.graft.material+json";

/// A still of the material on the sphere, `side` pixels square, for thumbnails.
pub fn still(material: &load::Material, side: u32) -> image::RgbaImage {
    let kind = shade::ShapeKind::Sphere;
    let look = shade::Look {
        shape: kind,
        tiling: material.tiling.min(3),
        show: shade::Show::Lit,
        light: [0.0; 2],
    };
    let shape = shade::Shape::new(kind);
    let c = graft_tokens::color(graft_tokens::ColorRole::SurfaceSunken);
    let frame = shade::render(&shape, material, look, &kind.camera(), side, side, [c.r, c.g, c.b]);
    let mut pixels = frame.bgra;
    for p in pixels.as_chunks_mut::<4>().0 {
        p.swap(0, 2);
    }
    image::RgbaImage::from_raw(frame.width, frame.height, pixels).unwrap_or_default()
}
