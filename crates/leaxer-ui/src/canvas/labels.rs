//! History labels: what an edit did, in node titles and port names (never internal ids), so the
//! history list reads like the canvas ("Edit Negative · text", "Connect Second VAE vae → VAE decode
//! vae", "Resize frame \"Frame\"").

use leaxer_types::{InPortRef, NodeId, OutPortRef};

use super::model::CanvasGraph;

/// "1 node", "3 nodes".
pub fn plural(n: usize, one: &str) -> String {
    if n == 1 { format!("1 {one}") } else { format!("{n} {one}s") }
}

/// A node's title by id; the id itself when the node is not in the current view-model.
pub fn node(graph: &CanvasGraph, id: &str) -> String {
    graph.find(id).map_or_else(|| id.to_owned(), |ix| graph.nodes[ix as usize].title.to_string())
}

/// One node by its title, several by count ("Second VAE", "3 nodes").
pub fn nodes(graph: &CanvasGraph, ids: &[NodeId]) -> String {
    match ids {
        [id] => node(graph, id.as_str()),
        _ => plural(ids.len(), "node"),
    }
}

/// "Title port" for a port of the node with `id`.
pub fn port(graph: &CanvasGraph, id: &str, port: &str) -> String {
    format!("{} {port}", node(graph, id))
}

pub fn input(graph: &CanvasGraph, to: &InPortRef) -> String {
    port(graph, to.node.as_str(), to.port.as_str())
}

pub fn output(graph: &CanvasGraph, from: &OutPortRef) -> String {
    port(graph, from.node.as_str(), from.port.as_str())
}

/// A widget value edit: "Edit Title · port".
pub fn edit(graph: &CanvasGraph, to: &InPortRef) -> String {
    format!("Edit {} · {}", node(graph, to.node.as_str()), to.port)
}

/// A frame by its title: `frame "Title"`.
pub fn frame(title: &str) -> String {
    format!("frame \"{title}\"")
}
