//! What the record of a run says about one of its results: what was asked for, and what was set. The window and the tools of
//! agents read it here, so that both say the same.

use graft_graph::{GraphDoc, Input, Node, NodeMap, NodeMode, named};
use graft_types::{NodeId, NodeTypeRef, SubgraphId};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Input names that hold what a picture was asked for, the surest first.
const PROMPTS: [&str; 6] = [
    "prompt",
    "positive",
    "positive_prompt",
    "caption",
    "instruction",
    "text",
];
/// Inputs of a node that only holds a text.
const TEXTS: [&str; 3] = ["value", "text", "string"];
/// Subgraphs inside of subgraphs are followed this far.
const DEEP: usize = 16;

/// A text somebody typed, and the input it stands in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Asked {
    /// The path of the node (`sg_1/words`).
    pub node: String,
    pub port: String,
    pub text: String,
}

/// The prompt of a run: see [`asked`].
pub fn prompt(graph: &Value) -> Option<String> {
    asked(graph).map(|a| a.text)
}

/// What a run was asked for: the longest text in an input of its graph that is named like a prompt, typed there or in the
/// text node linked to it. Never a negative one. A prompt inside a subgraph counts when there is none outside.
pub fn asked(graph: &Value) -> Option<Asked> {
    fn inside(graph: &Value, nodes: &Value, path: &str, deep: usize) -> Option<Asked> {
        if let Some(mut found) = asked_in(nodes) {
            found.node.insert_str(0, path);
            return Some(found);
        }
        let calls = nodes.as_object()?.iter().filter(|_| deep < DEEP);
        let found = calls.flat_map(|(id, node)| {
            let call = node.get("type").and_then(Value::as_str);
            let call = call.and_then(|ty| ty.strip_prefix("@sub/"));
            // The body of a loop or a map is a subgraph that its settings name.
            let props = node.get("props").and_then(Value::as_object);
            let bodies = props.into_iter().flat_map(|p| p.values());
            let groups = call.into_iter().chain(bodies.filter_map(Value::as_str));
            groups.filter_map(move |group| {
                let nodes = graph.get("subgraphs")?.get(group)?.get("nodes")?;
                inside(graph, nodes, &format!("{path}{id}/"), deep + 1)
            })
        });
        found.max_by_key(|a| a.text.len())
    }
    inside(graph, graph.get("nodes")?, "", 0)
}

fn asked_in(nodes: &Value) -> Option<Asked> {
    let nodes = nodes.as_object()?;
    let inputs = |node: &Value| {
        let inputs = node.get("inputs").and_then(Value::as_object);
        inputs.cloned().unwrap_or_default()
    };
    let source = |input: &Value| Some(input.get("from")?.as_str()?.split(':').next()?.to_owned());
    // What goes into a negative input, directly or through a text encoder, is no prompt.
    let negative: HashSet<String> = nodes
        .values()
        .flat_map(inputs)
        .filter(|(name, _)| name.contains("negative"))
        .filter_map(|(_, input)| source(&input))
        .collect();
    let typed = |id: &str, port: &str, input: &Value| {
        let text = input.get("value")?.as_str()?;
        (!text.trim().is_empty()).then(|| Asked {
            node: id.to_owned(),
            port: port.to_owned(),
            text: text.to_owned(),
        })
    };
    let text = |id: &str, port: &str, input: &Value| {
        typed(id, port, input).or_else(|| {
            let from = source(input).filter(|id| !negative.contains(id))?;
            inputs(nodes.get(&from)?)
                .into_iter()
                .filter(|(name, _)| TEXTS.contains(&name.as_str()))
                .find_map(|(name, i)| typed(&from, &name, &i))
        })
    };
    PROMPTS.iter().find_map(|wanted| {
        let named = nodes
            .iter()
            .filter(|(id, _)| !negative.contains(*id))
            .filter_map(|(id, node)| text(id, wanted, inputs(node).get(*wanted)?));
        named.max_by_key(|a| a.text.len())
    })
}

/// The part of a workflow that one of its nodes needs, itself with it. The whole when there is no such node.
pub fn behind(graph: &GraphDoc, node: &str) -> GraphDoc {
    let start = NodeId::new(top(node));
    if !graph.nodes.contains_key(&start) {
        return graph.clone();
    }
    let wires = named::ScopeWires::of(&graph.nodes);
    let mut needed = BTreeSet::new();
    let mut todo = vec![start];
    while let Some(id) = todo.pop() {
        let Some(node) = graph.nodes.get(&id) else {
            continue;
        };
        if let Some(name) = wires.gets.get(&id) {
            todo.extend(wires.sets.get(name).into_iter().flatten().cloned());
        }
        for input in node.inputs.values() {
            if let Input::Link { from } = input {
                todo.push(from.node.clone());
            }
        }
        needed.insert(id);
        todo.retain(|id| !needed.contains(id));
    }
    let mut part = graph.clone();
    let nodes = graph.nodes.iter().filter(|(id, _)| needed.contains(*id));
    part.nodes = nodes.map(|(id, n)| (id.clone(), n.clone())).collect();
    part
}

/// The node of the workflow itself that a path of a run begins with (`sg_1` of `sg_1/save[3]`).
pub fn top(path: &str) -> &str {
    path.split(['/', '[']).next().unwrap_or_default()
}

/// Every value typed into a node that runs, by the path of the node and its input; inside a subgraph once for each call.
pub fn typed(graph: &GraphDoc) -> BTreeMap<(String, String), (NodeTypeRef, Value)> {
    fn walk(
        graph: &GraphDoc,
        nodes: &NodeMap,
        path: &str,
        deep: usize,
        out: &mut BTreeMap<(String, String), (NodeTypeRef, Value)>,
    ) {
        let active = |n: &&Node| n.mode == NodeMode::Active;
        for (id, node) in nodes.iter().filter(|(_, n)| active(n)) {
            let at = format!("{path}{id}");
            for (port, input) in &node.inputs {
                if let Input::Const { value } = input {
                    let key = (at.clone(), port.to_string());
                    out.insert(key, (node.ty.clone(), value.clone()));
                }
            }
            let call = match &node.ty {
                NodeTypeRef::Subgraph(group) => Some(group.clone()),
                NodeTypeRef::Plugin { .. } => None,
            };
            let bodies = node.props.values().filter_map(Value::as_str);
            let groups = call.into_iter().chain(bodies.map(SubgraphId::new));
            for group in groups.filter(|_| deep < DEEP) {
                if let Some(group) = graph.subgraphs.get(&group) {
                    walk(graph, &group.nodes, &format!("{at}/"), deep + 1, out);
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(graph, &graph.nodes, "", 0, &mut out);
    out
}

/// The files a value names.
pub fn files(value: &Value) -> Vec<&str> {
    match value {
        Value::Array(all) => all.iter().flat_map(files).collect(),
        one => one
            .get("path")
            .and_then(Value::as_str)
            .into_iter()
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_prompt_is_the_one_asked_for_never_the_negative() {
        let graph = json!({"nodes": {
            "n_1": {"type": "Encode", "inputs": {"text": {"value": "a lighthouse at dusk"}}},
            "n_2": {"type": "Encode", "inputs": {"text": {"value": "blurry, low quality, watermark, extra fingers"}}},
            "n_3": {"type": "Sampler", "inputs": {"positive": {"from": "n_1:out"}, "negative": {"from": "n_2:out"}}}
        }});
        assert_eq!(prompt(&graph).as_deref(), Some("a lighthouse at dusk"));
        let linked = json!({"nodes": {
            "n_1": {"type": "Text", "inputs": {"value": {"value": "two cats"}}},
            "n_2": {"type": "Generate", "inputs": {"prompt": {"from": "n_1:text"}, "steps": {"value": 4}}}
        }});
        let found = asked(&linked).unwrap();
        // Where it was typed, so that it can be changed there.
        assert_eq!(
            (
                found.node.as_str(),
                found.port.as_str(),
                found.text.as_str()
            ),
            ("n_1", "value", "two cats")
        );
        let none =
            json!({"nodes": {"n_1": {"type": "Upscale", "inputs": {"scale": {"value": 2}}}}});
        assert_eq!(prompt(&none), None);
    }

    fn grouped() -> GraphDoc {
        let plain = |name: &str| format!("graft.std@1.0/{name}");
        let graph = json!({"format": "graft.graph", "version": 1, "id": "g", "nodes": {
            "sg_1": {"type": "@sub/make", "inputs": {"size": {"value": 64}}},
            "save": {"type": plain("Save"), "inputs": {"images": {"from": "sg_1:image"}, "name": {"value": "fox"}}},
            "other": {"type": plain("Generate"), "inputs": {"prompt": {"value": "something else that is much longer"}}},
            "show": {"type": plain("Save"), "inputs": {"images": {"from": "other:image"}}},
        }, "subgraphs": {"make": {"title": "Make", "inputs": [], "outputs": [], "nodes": {
            "gen": {"type": plain("Generate"), "inputs": {"prompt": {"value": "a red fox"}, "steps": {"value": 8},
                "image": {"value": [{"path": "/o/a.png"}, {"path": "/o/b.png"}]}}},
            "off": {"type": plain("Generate"), "mode": "muted", "inputs": {"steps": {"value": 9}}},
        }}}});
        GraphDoc::load(&graph.to_string()).unwrap()
    }

    /// A workflow that makes two things: each is told with what made it, and not with what made the other.
    #[test]
    fn a_result_is_told_by_what_is_behind_it() {
        let graph = grouped();
        let part = behind(&graph, "save[2]");
        assert_eq!(part.nodes.len(), 2);
        let found = asked(&serde_json::to_value(&part).unwrap()).unwrap();
        assert_eq!(found.node, "sg_1/gen");
        assert_eq!(found.text, "a red fox");
        let other = behind(&graph, "show");
        let found = asked(&serde_json::to_value(&other).unwrap()).unwrap();
        assert_eq!(found.node, "other");
        assert_eq!(behind(&graph, "nobody").nodes.len(), 4);
    }

    #[test]
    fn the_body_of_a_map_belongs_to_it() {
        let mut graph = serde_json::to_value(grouped()).unwrap();
        graph["nodes"] = json!({"each": {"type": "graft.flow@1.0/Map", "inputs": {}, "props": {"body": "make", "over": ["x"]}}});
        assert_eq!(asked(&graph).unwrap().node, "each/gen");
        let graph = GraphDoc::load(&graph.to_string()).unwrap();
        let steps = ("each/gen".to_owned(), "steps".to_owned());
        assert!(typed(&behind(&graph, "each[3]/gen")).contains_key(&steps));
    }

    #[test]
    fn what_was_typed_is_found_inside_a_subgraph_too() {
        let typed = typed(&behind(&grouped(), "save"));
        let names: Vec<String> = typed.keys().map(|(n, p)| format!("{n}:{p}")).collect();
        let all = [
            "save:name",
            "sg_1:size",
            "sg_1/gen:image",
            "sg_1/gen:prompt",
            "sg_1/gen:steps",
        ];
        assert_eq!(names, all);
        let (_, images) = &typed[&("sg_1/gen".to_owned(), "image".to_owned())];
        assert_eq!(files(images), ["/o/a.png", "/o/b.png"]);
        assert!(files(&json!("/o/a.png")).is_empty());
    }
}
