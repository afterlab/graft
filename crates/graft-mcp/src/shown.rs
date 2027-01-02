//! A result that is an asset as it is: an Asset node wired to a preview gives its picture or its text back as a result of
//! the run. A program that is not on this PC gets such a result after the same question as for looking at the asset. What a
//! model made of it is a result like any other.

use crate::{
    assets::{self, Shown},
    call::Call,
};
use graft_core::{
    OutputRecord,
    graph::{
        GraphDoc, Input, Node, NodeMap,
        assets::{NODE_NAME, entry, is_asset_node},
        named,
    },
    types::{BoundFile, NodeId, NodeTypeRef, PortName, asset_names::name_key},
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// For each of these results that the user keeps to themselves, by its place in the list: what is said in its place.
pub async fn withheld(c: &Call<'_>, records: &[OutputRecord]) -> BTreeMap<usize, String> {
    let mut out = BTreeMap::new();
    if !c.assets.leaves() {
        return out;
    }
    let mut graphs: HashMap<&std::path::Path, Option<GraphDoc>> = HashMap::new();
    let mut models: HashMap<String, bool> = HashMap::new();
    for (i, r) in records.iter().enumerate() {
        let graph = graphs
            .entry(&r.manifest)
            .or_insert_with(|| ran(&r.manifest));
        let Some(graph) = graph else {
            // Without its record nobody can tell what is in it.
            if assets::any(c).await {
                out.insert(i, "what is in it is not known".into());
            }
            continue;
        };
        let from = sources(c, graph, &r.node, &mut models).await;
        for file in from {
            if let Err(why) = assets::may_show(c, &file).await {
                out.insert(i, why);
                break;
            }
        }
    }
    out
}

/// The workflow of a run, from the record of its result. A picture can hold its own: then it is named as its record.
pub(crate) fn ran(manifest: &std::path::Path) -> Option<GraphDoc> {
    use graft_core::records::{details, named_by_record};
    let inside = || Some(details(None, manifest).ok()??.text);
    let text = named_by_record(manifest).or_else(inside)?;
    let mut all: Value = serde_json::from_str(&text).ok()?;
    let graph = all.get_mut("graph")?.take();
    GraphDoc::load(&graph.to_string()).ok()
}

/// The asset names and files a result comes from without a model between. A group counts as one node: all that is in it.
async fn sources(
    c: &Call<'_>,
    graph: &GraphDoc,
    node: &str,
    models: &mut HashMap<String, bool>,
) -> BTreeSet<Shown> {
    let mut out = BTreeSet::new();
    let wires = named::ScopeWires::of(&graph.nodes);
    let start = node.split(['/', '[']).next().unwrap_or_default();
    // A node, and the output of it that is taken.
    let mut todo = vec![(NodeId::new(start), None)];
    let mut seen = BTreeSet::new();
    while let Some((id, port)) = todo.pop() {
        let new = seen.insert((id.clone(), port.clone()));
        let Some(node) = graph.nodes.get(&id).filter(|_| new) else {
            continue;
        };
        if let NodeTypeRef::Subgraph(group) = &node.ty {
            inside(graph, group, &mut out, &mut BTreeSet::new());
        } else if made_by_a_model(c, &node.ty, models).await {
            continue;
        }
        held(graph, node, port.as_ref(), &mut out);
        if let Some(name) = wires.gets.get(&id) {
            let sets = wires.sets.get(name).into_iter().flatten();
            todo.extend(sets.map(|id| (id.clone(), None)));
        }
        for input in node.inputs.values() {
            if let Input::Link { from } = input {
                todo.push((from.node.clone(), Some(from.port.clone())));
            }
        }
    }
    out
}

fn inside(
    graph: &GraphDoc,
    group: &graft_core::types::SubgraphId,
    out: &mut BTreeSet<Shown>,
    seen: &mut BTreeSet<String>,
) {
    if !seen.insert(group.to_string()) {
        return;
    }
    let nodes: Option<&NodeMap> = graph.subgraphs.get(group).map(|g| &g.nodes);
    for node in nodes.into_iter().flat_map(|n| n.values()) {
        held(graph, node, None, out);
        if let NodeTypeRef::Subgraph(group) = &node.ty {
            inside(graph, group, out, seen);
        }
    }
}

/// The file an Asset node gives on this output (all of its asset without one), and files its fields name by a path.
fn held(graph: &GraphDoc, node: &Node, port: Option<&PortName>, out: &mut BTreeSet<Shown>) {
    let constant = |name: &str| match node.inputs.get(&PortName::new(name)) {
        Some(Input::Const { value }) => Some(value),
        _ => None,
    };
    if is_asset_node(&node.ty) {
        let name = constant(NODE_NAME).and_then(Value::as_str);
        let Some((name, asset)) = name.and_then(|n| entry(&graph.assets, n)) else {
            return;
        };
        let taken = port.map(PortName::as_str).filter(|p| *p != "asset");
        let label = taken.and_then(constant).and_then(Value::as_str);
        let label = label.map(name_key).filter(|l| !l.is_empty());
        let gives = |f: &&BoundFile| match (taken, &label) {
            (None, _) => true,
            (Some(_), Some(label)) => name_key(&f.label) == *label,
            (Some(kind), None) => kind == "file" || kind == f.kind.as_str(),
        };
        let mut files: Vec<&BoundFile> = asset.files.iter().filter(gives).collect();
        if taken.is_some() {
            files.truncate(1);
        }
        out.extend(files.into_iter().map(|f| Shown::File {
            name: name.clone(),
            id: asset.id.clone(),
            label: f.label.clone(),
            kind: f.kind.as_str(),
            sha256: f.sha256.to_string(),
        }));
        return;
    }
    for input in node.inputs.values() {
        let Input::Const { value } = input else {
            continue;
        };
        let all = match value {
            Value::Array(all) => all.as_slice(),
            one => std::slice::from_ref(one),
        };
        let paths = all.iter().filter_map(|v| v.get("path")?.as_str());
        out.extend(paths.map(|p| Shown::Path(p.to_owned())));
    }
}

async fn made_by_a_model(
    c: &Call<'_>,
    ty: &NodeTypeRef,
    known: &mut HashMap<String, bool>,
) -> bool {
    let key = ty.to_string();
    if let Some(is) = known.get(&key) {
        return *is;
    }
    let spec = c.engine.describe_node(ty.clone()).await;
    let is = spec.is_ok_and(|s| {
        let mut inputs = s.inputs.iter();
        inputs.any(|p| p.ty.to_string().starts_with("Model<"))
    });
    known.insert(key, is);
    is
}

#[cfg(test)]
mod tests {
    use graft_core::records::{Kept, Records};
    use serde_json::json;

    /// An older run's plain manifest made room for newer ones: the answer names a file that is there, and what the run was
    /// made of is still known.
    #[test]
    fn the_manifest_an_answer_names_is_there() {
        let dir = std::env::temp_dir().join(format!("graft-mcp-records-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let film = dir.join("film.mp4");
        std::fs::write(&film, "film").unwrap();
        let graph = json!({"format": "graft.graph", "version": 1, "id": "g", "nodes": {}});
        let text = json!({"format": "graft.manifest", "job": "j1", "graph": graph}).to_string();
        let kept = [Kept {
            path: &film,
            sha256: "00",
        }];
        let records = Records::open(dir.join("records"), false);
        records.keep("j1", &text, &kept).unwrap();
        let plain = dir.join("records/open/j1.json");
        std::fs::remove_file(&plain).unwrap();
        assert!(super::ran(&plain).is_some());
        let record: graft_core::OutputRecord = serde_json::from_value(json!({
            "job": "j1", "node": "n_1", "port": "video", "index": 0, "kind": "saved", "path": film, "mime": "video/mp4",
            "bytes": 4, "width": null, "height": null, "duration_ms": null, "manifest": plain
        }))
        .unwrap();
        let said = crate::results::Output::from(&record);
        assert_eq!(said.manifest, plain);
        assert_eq!(std::fs::read_to_string(said.manifest).unwrap(), text);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
