//! `targets: interface` runs (recipe tools, `graft run --targets interface`): each interface output is
//! written by a node added to a copy of the graph, and the run targets those nodes. Images and audio
//! go through Save Image / Save Audio into the outputs folder; text through Preview Text (its record
//! carries the text); masks and latents through their previews; a file an output node made is that
//! node's own record; anything else through Preview Any (a JSON summary).

use graft_compile::Plan;
use graft_graph::{GraphDoc, Input, Node, NodeMode};
use graft_registry::NodeRegistry;
use graft_types::{NodeId, NodeTypeRef, PortName, Type};
use std::collections::BTreeMap;

/// The node that writes a value of type `ty`: (node id, its input, a filename prefix input). With `hold` (the run saves
/// no files) only previews.
pub(super) fn sink_for(
    ty: Option<&Type>,
    hold: bool,
) -> (&'static str, &'static str, Option<&'static str>) {
    match ty {
        Some(Type::Image) if hold => ("PreviewImage", "images", None),
        Some(Type::Audio) if hold => ("PreviewAudioClip", "audio", None),
        Some(Type::Image) => ("SaveImage", "images", Some("filename_prefix")),
        Some(Type::Audio) => ("SaveAudioClip", "audio", Some("filename_prefix")),
        Some(Type::Mask) => ("PreviewMask", "mask", None),
        Some(Type::Latent(_)) => ("PreviewLatent", "latent", None),
        Some(Type::String) => ("PreviewText", "text", None),
        _ => ("PreviewAny", "value", None),
    }
}

/// The newest installed node type with this id (built-in packs come first).
pub(super) fn node_type(reg: &NodeRegistry, id: &str) -> Option<NodeTypeRef> {
    reg.latest_nodes()
        .find(|(_, s)| s.id == id)
        .map(|(p, s)| NodeTypeRef::Plugin {
            plugin: p.clone(),
            version: s.version,
            name: s.id.clone(),
        })
}

/// A free node id for the sink of interface output `name`: the name itself, else `out_<name>`.
fn sink_id(graph: &GraphDoc, name: &str, k: usize) -> NodeId {
    let short: String = format!("out_{name}").chars().take(32).collect();
    [name.to_owned(), short, format!("out_{k}")]
        .into_iter()
        .find(|c| NodeId::is_valid(c) && !graph.nodes.contains_key(&NodeId::new(c)))
        .map_or_else(
            || NodeId::new(format!("out_{k}_{}", graph.nodes.len())),
            NodeId::new,
        )
}

/// The graph with a writing node per interface output, and the node paths the run targets.
pub(super) fn sinks(
    graph: &GraphDoc,
    plan: &Plan,
    reg: &NodeRegistry,
    hold: bool,
) -> Result<(GraphDoc, Vec<graft_compile::NodePath>), String> {
    let types: BTreeMap<&str, &Type> = plan
        .outputs
        .iter()
        .filter_map(|o| {
            Some((
                o.name.as_ref()?.as_str(),
                plan.nodes[o.node].output_types.get(&o.port)?,
            ))
        })
        .collect();
    let prefix_base = graph.meta.recipe.as_ref().map(|r| r.slug.clone());
    let mut out = graph.clone();
    let mut targets = Vec::new();
    for (k, o) in graph.interface.outputs.iter().enumerate() {
        let source = graph.nodes.get(&o.from.node);
        // A constant the compiler folded has no plan output: its source port's declared type.
        let declared = source.and_then(|s| reg.resolve(&s.ty)).and_then(|spec| {
            spec.outputs
                .iter()
                .find(|p| p.name == o.from.port)
                .and_then(|p| p.ty.concrete().cloned())
        });
        let ty = types.get(o.name.as_str()).copied().or(declared.as_ref());
        // A file an output node made (Save Video's file) is recorded by that node.
        if matches!(ty, Some(Type::File(_)) | Some(Type::List(_)))
            && let Some(src) = source
            && reg.resolve(&src.ty).is_some_and(|s| s.output_node)
        {
            targets.push(graft_compile::NodePath(o.from.node.as_str().to_owned()));
            continue;
        }
        let (id, port, prefix) = sink_for(ty, hold);
        let (ty_ref, port, prefix) = match node_type(reg, id) {
            Some(t) => (t, port, prefix),
            None => (
                node_type(reg, "PreviewAny").ok_or("no Preview Any node is installed")?,
                "value",
                None,
            ),
        };
        let mut inputs = BTreeMap::from([(
            PortName::new(port),
            Input::Link {
                from: o.from.clone(),
            },
        )]);
        if let Some(p) = prefix {
            let name = prefix_base
                .as_ref()
                .map_or_else(|| o.name.to_string(), |s| format!("{s}-{}", o.name));
            inputs.insert(
                PortName::new(p),
                Input::Const {
                    value: serde_json::json!(name),
                },
            );
        }
        let node = Node {
            ty: ty_ref,
            inputs,
            title: o.label.clone(),
            mode: NodeMode::Active,
            props: BTreeMap::new(),
            extra: BTreeMap::new(),
        };
        let nid = sink_id(&out, o.name.as_str(), k);
        targets.push(graft_compile::NodePath(nid.as_str().to_owned()));
        out.nodes.insert(nid, node);
    }
    Ok((out, targets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_types::ArchId;

    /// Against the packs in this repository: a node that is renamed, retyped or deprecated shows here, not in
    /// a run that ends in Preview Any.
    #[test]
    fn every_sink_is_a_current_node_that_takes_its_type() {
        let packs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
        let reg = NodeRegistry::load(vec![graft_std::std_manifest()], &[packs]).unwrap();
        let latent = Type::Latent(ArchId::new("sdxl"));
        let types = [
            Type::Image,
            Type::Audio,
            Type::Mask,
            latent,
            Type::String,
            Type::Float,
        ];
        for (ty, hold) in types.iter().flat_map(|ty| [(ty, false), (ty, true)]) {
            let (id, port, prefix) = sink_for(Some(ty), hold);
            let spec = node_type(&reg, id).and_then(|t| reg.resolve(&t)).expect(id);
            assert_eq!(spec.deprecated, None, "{id}");
            assert!(
                !hold || spec.writes == Some(graft_types::Writes::Session),
                "{id}"
            );
            let input = spec.inputs.iter().find(|p| p.name.as_str() == port);
            let takes = input.expect(port).ty.concrete();
            if let Some(takes) = takes {
                assert!(
                    takes == ty || id == "PreviewAny",
                    "{id}:{port} takes {takes}, not {ty}"
                );
            }
            if let Some(prefix) = prefix {
                assert!(
                    spec.inputs.iter().any(|p| p.name.as_str() == prefix),
                    "{id}:{prefix}"
                );
            }
        }
        // What a port as a target is shown with: also a film, and one element of a list after the other.
        let all = types.iter().chain([&Type::Video]);
        for ty in all.flat_map(|ty| [ty.clone(), Type::List(Box::new(ty.clone()))]) {
            let (node, port) = super::super::previews::shows(&reg, Some(&ty)).unwrap();
            let spec = reg.resolve(&node).unwrap();
            assert_eq!(spec.deprecated, None, "{node}");
            assert_eq!(spec.writes, Some(graft_types::Writes::Session), "{node}");
            let input = spec.inputs.iter().find(|p| p.name.as_str() == port);
            let takes = input.expect(port).ty.concrete();
            let one = match &ty {
                Type::List(one) => one,
                ty => ty,
            };
            assert!(
                spec.id == "PreviewAny" || takes.is_none_or(|t| *t == ty || t == one),
                "{node}:{port} takes {takes:?}, not {ty}"
            );
        }
    }
}
