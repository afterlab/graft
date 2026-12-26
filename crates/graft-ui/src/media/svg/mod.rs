//! The SVG viewer (`image/svg+xml` outputs and `.svg` files): the drawing is rendered with resvg at
//! the screen's resolution for every zoom, on a media worker, over a checkerboard or a colour, with a
//! view of its source, and saved as SVG or PNG. Parsing and safety limits: `graft_std::svg`. In a node
//! body it shows the whole drawing as a still.

mod view;

pub use view::{SvgLayout, SvgViewer};

/// The mime the SVG viewer takes.
pub const MIME: &str = "image/svg+xml";
