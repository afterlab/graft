//! The 3-D mesh viewer (GLB, glTF and OBJ outputs, routed by mime): the file is read into one
//! triangle list on a media worker and drawn by a CPU rasteriser (gpui has no 3-D pipeline) to a
//! picture per camera move, with base colour (material factor, texture, vertex colours) and simple
//! two-light shading. In the Outputs dock it orbits, pans and zooms and draws in the display mode and
//! with the toggles chosen from its toolbar or by keys (`look`); in a node body it shows a still
//! textured poster from the default three-quarter view.

pub(crate) use graft_mesh::load;
pub(crate) mod look;
pub(crate) mod raster;
mod shade;
mod view;

pub use view::{MeshLayout, MeshViewer, install_keys};

/// The mimes the mesh viewer takes.
pub const MIMES: [&str; 3] = ["model/gltf-binary", "model/gltf+json", "model/obj"];
