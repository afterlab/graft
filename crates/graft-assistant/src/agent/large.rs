//! The workflow the sizes are measured with.

use graft_core::graph::GraphDoc;
use serde_json::{Map, Value, json};

fn node(ty: &str, inputs: Value) -> Value {
    json!({"type": ty, "inputs": inputs})
}

fn show(from: &str) -> Value {
    node("graft.std@1.0/PreviewAny", json!({"value": {"from": from}}))
}

/// 450 nodes in 18 subgraphs with 324 problems: 310 missing files, 10 missing models, 3 empty inputs and a switch on nothing.
pub fn large() -> GraphDoc {
    let (mut nodes, mut subgraphs) = (Map::new(), Map::new());
    for s in 0..18 {
        let (mut inner, mut items) = (Map::new(), Map::new());
        let files = if s < 4 { 18 } else { 17 };
        for i in 0..files {
            let file = json!({"file": {"value": {"path": format!("gone/{s}-{i}.png")}}});
            inner.insert(format!("n_pic{i}"), node("graft.core@1.0/LoadImage", file));
            items.insert(
                format!("items.{i}"),
                json!({"from": format!("n_pic{i}:image")}),
            );
        }
        if s < 3 {
            inner.insert(
                "n_scale".into(),
                node("graft.core@1.0/ImageScale", json!({})),
            );
            items.insert("items.90".into(), json!({"from": "n_scale:image"}));
        }
        if s == 3 {
            inner.insert(
                "n_none".into(),
                node("graft.core@1.0/EmptyImage", json!({})),
            );
            let inputs = json!({"index": {"value": 1}, "values.0": {"from": "n_none:image"}, "values.1": {"value": null}});
            inner.insert("n_pick".into(), node("graft.std@1.0/Switch", inputs));
            items.insert("items.90".into(), json!({"from": "n_pick:value"}));
        }
        inner.insert("n_all".into(), node("graft.std@1.0/MakeList", items.into()));
        let outputs = json!([{"name": "out", "type": "List<Image>", "from": "n_all:list"}]);
        let sub =
            json!({"title": format!("Part {s}"), "inputs": [], "nodes": inner, "outputs": outputs});
        subgraphs.insert(format!("sg_{s}"), sub);
        nodes.insert(
            format!("n_call{s}"),
            node(&format!("@sub/sg_{s}"), json!({})),
        );
        nodes.insert(format!("n_show{s}"), show(&format!("n_call{s}:out")));
    }
    for i in 0..10 {
        let vae = json!({"kind": "vae", "name": format!("gone-{i}.safetensors"), "arch": "sdxl"});
        nodes.insert(
            format!("n_vae{i}"),
            node("graft.core@1.0/LoadVAE", json!({"vae": {"value": vae}})),
        );
        nodes.insert(format!("n_see{i}"), show(&format!("n_vae{i}:vae")));
    }
    let inner = |s: &Value| s["nodes"].as_object().unwrap().len();
    let have = nodes.len() + subgraphs.values().map(inner).sum::<usize>();
    for i in have..450 {
        nodes.insert(format!("n_more{i}"), node("graft.std@1.0/Math", json!({})));
    }
    let doc = json!({"format": "graft.graph", "version": 1, "id": "large", "meta": {"title": "Large"}, "nodes": nodes, "subgraphs": subgraphs});
    GraphDoc::load(&doc.to_string()).unwrap()
}
