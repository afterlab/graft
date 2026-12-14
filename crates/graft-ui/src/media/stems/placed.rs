//! The clips a `PlaceAt` node puts on a stem: read from the document, shown as the view's read-only lane.

use graft_graph::{GraphDoc, Input, Scope};
use graft_types::{NodeId, NodeTypeRef};

use super::PlacedClip;

/// The `PlaceAt` nodes whose `audio` input is wired straight from one of `ports` of `node`: each with
/// its offset and length when those are constants (a wired offset is unknown, so that clip is left out).
pub fn placed_clips(
    doc: &GraphDoc,
    scope: &Scope,
    node: &NodeId,
    ports: &[String],
) -> Vec<PlacedClip> {
    let number = |n: &graft_graph::Node, name: &str, default: f64| -> Option<f64> {
        match n.inputs.get(&graft_types::PortName::new(name)) {
            Some(Input::Const { value }) => value.as_f64().or(Some(default)),
            Some(Input::Link { .. }) => None,
            None => Some(default),
        }
    };
    let mut clips: Vec<PlacedClip> = doc
        .consumers(scope, node)
        .into_iter()
        .filter(|(to, from)| {
            to.port.as_str() == "audio" && ports.iter().any(|p| p == from.as_str())
        })
        .filter_map(|(to, from)| {
            let n = doc.node(scope, &to.node)?;
            matches!(&n.ty, NodeTypeRef::Plugin { name, .. } if name == "PlaceAt").then_some(())?;
            Some(PlacedClip {
                port: from.to_string(),
                offset: number(n, "offset", 0.0)?,
                length: number(n, "length", 0.0)?,
            })
        })
        .collect();
    clips.sort_by(|a, b| a.port.cmp(&b.port).then(a.offset.total_cmp(&b.offset)));
    clips
}
