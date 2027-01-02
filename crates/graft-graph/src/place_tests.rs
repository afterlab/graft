//! Where the seed of a run stands in the workflow.

use super::*;
use graft_types::{ArchId, NodeSpec, PluginName};
use serde_json::{Value, json};

/// `Draw` takes a seed; `Detail` is a workflow itself, whose seed is the one of the `Draw` in it.
struct Specs;

fn doc(mut v: Value) -> GraphDoc {
    v["format"] = json!("graft.graph");
    v["version"] = json!(1);
    v["id"] = json!("d");
    GraphDoc::load(&v.to_string()).expect("a document")
}

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin { name, .. } = ty else {
            return None;
        };
        let inputs = match name.as_str() {
            "Draw" => json!([{"name": "steps", "ty": "Int"}, {"name": "seed", "ty": "Seed"}]),
            "Two" => json!([{"name": "a", "ty": "Seed"}, {"name": "b", "ty": "Seed"}]),
            _ => return None,
        };
        let spec = json!({"id": name, "title": name, "version": "1.0", "category": "t", "inputs": inputs, "implementations": []});
        Some(Arc::new(serde_json::from_value(spec).expect("a spec")))
    }
    fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
        None
    }
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        let ty = format!("{plugin}@1.0/{name}").parse().expect("a type");
        self.spec(&ty).into_iter().collect()
    }
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<GraphDoc>> {
        matches!(ty, NodeTypeRef::Plugin { name, .. } if name == "Detail").then(|| {
            Arc::new(doc(json!({
                "nodes": {"inner": draw(json!({"value": 1})), "own": draw(json!({"value": 2}))},
                "interface": {"inputs": [{"name": "noise", "type": "Seed", "bind": ["inner:seed"]}]},
            })))
        })
    }
}

fn draw(seed: Value) -> Value {
    json!({"type": "a.b@1.0/Draw", "inputs": {"seed": seed}})
}

#[test]
fn a_seed_is_found_where_it_stands() {
    let value = json!({"value": 5});
    let given = json!({"from": "$in:s"});
    let flow = |name: &str, props: Value| json!({"type": format!("graft.flow@1.0/{name}"), "props": props, "inputs": {"s": value}});
    let port = json!([{"name": "s", "type": "Seed"}]);
    let graph = doc(json!({
        "nodes": {
            "plain": draw(value.clone()), "wired": draw(json!({"from": "plain:x"})), "empty": {"type": "a.b@1.0/Draw", "inputs": {}},
            "call": {"type": "@sub/outer", "inputs": {"s": value}}, "detail": {"type": "a.b@1.0/Detail", "inputs": {}},
            "linked": {"type": "@sub/outer", "inputs": {"s": {"from": "plain:x"}}}, "two": {"type": "a.b@1.0/Two", "inputs": {}},
            "map": flow("Map", json!({"body": "outer"})), "if": flow("If", json!({"then": "inner", "else": "outer"})),
        },
        "subgraphs": {
            "outer": {"title": "o", "inputs": port, "outputs": [], "nodes": {
                "own": draw(value.clone()), "deep": {"type": "@sub/inner", "inputs": {"s": given}}}},
            "inner": {"title": "i", "inputs": port, "outputs": [], "nodes": {"draw": draw(given.clone())}},
        },
    }));
    let place = |path: &str| {
        let port = seed_port(&graph, &Specs, path)?;
        let (scope, to) = value_place(&graph, &Specs, path, &port)?;
        Some(format!("{scope} {to}"))
    };
    for (path, at) in [
        ("plain", Some("root plain:seed")),
        ("empty", Some("root empty:seed")),
        ("wired", None),
        ("two", None),
        ("nobody", None),
        ("call/own", Some("outer own:seed")),
        ("call/deep/draw", Some("root call:s")),
        ("linked/deep/draw", None),
        ("detail/inner", Some("root detail:noise")),
        ("detail/own", None),
        ("map/own", Some("outer own:seed")),
        ("map[2]/own", Some("outer own:seed")),
        // What a body is given is another value in each round.
        ("map/deep/draw", None),
        ("if/then/draw", None),
        ("if/else/own", Some("outer own:seed")),
    ] {
        assert_eq!(place(path).as_deref(), at, "{path}");
    }
    let found = node_at(&graph, &Specs, "if/else/deep/draw").map(|(s, n)| format!("{s} {n}"));
    assert_eq!(found.as_deref(), Some("inner draw"));
}
