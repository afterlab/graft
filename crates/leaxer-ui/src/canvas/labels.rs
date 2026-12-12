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
    format!("{} {}", node(graph, id), port_label(graph, id, port))
}

/// The label a port shows on its node (the id as words when the node is not in the view-model).
fn port_label(graph: &CanvasGraph, id: &str, port: &str) -> String {
    let found = graph.find(id).and_then(|ix| {
        let n = &graph.nodes[ix as usize];
        n.inputs.iter().map(|r| &r.port).chain(n.outputs.iter()).find(|p| p.name.as_ref() == port).map(|p| p.label.to_string())
    });
    found.unwrap_or_else(|| crate::display::port(port, None))
}

pub fn input(graph: &CanvasGraph, to: &InPortRef) -> String {
    port(graph, to.node.as_str(), to.port.as_str())
}

pub fn output(graph: &CanvasGraph, from: &OutPortRef) -> String {
    port(graph, from.node.as_str(), from.port.as_str())
}

/// A widget value edit: "Edit Title · port".
pub fn edit(graph: &CanvasGraph, to: &InPortRef) -> String {
    format!("Edit {} · {}", node(graph, to.node.as_str()), port_label(graph, to.node.as_str(), to.port.as_str()))
}

/// A frame by its title: `frame "Title"`.
pub fn frame(title: &str) -> String {
    format!("frame \"{title}\"")
}
