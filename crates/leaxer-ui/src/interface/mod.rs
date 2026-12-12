//! The interface and recipe dialog (Graph > Interface and recipe): which inputs and outputs of the
//! open graph are exposed to `leaxer run --input`, recipes and the MCP recipe tools, and whether the
//! graph is published as a recipe. It edits the document's `interface` section and `meta.recipe`
//! through the canvas, as undoable edits; it never runs anything and has no mode of its own.

mod dialog;

pub use dialog::{InterfaceDialog, InterfaceEvent};
