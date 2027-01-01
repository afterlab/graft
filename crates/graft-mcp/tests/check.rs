//! `validate_graph` as an agent asks it: all of a small workflow, a part of a large one, and how far a run would get.

mod common;

use common::Agent;
use serde_json::{Map, Value, json};

fn picture(i: usize) -> Value {
    json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": format!("gone/{i}.png")}}}})
}

fn show(from: &str) -> Value {
    json!({"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": from}}})
}

fn text(s: &str) -> Value {
    json!({"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"value": s}}})
}

fn graph(nodes: Map<String, Value>) -> Value {
    json!({"format": "graft.graph", "version": 1, "id": "g", "nodes": nodes})
}

fn large() -> Value {
    let mut nodes = Map::new();
    for i in 0..225 {
        nodes.insert(format!("n_pic{i}"), picture(i));
        nodes.insert(format!("n_show{i}"), show(&format!("n_pic{i}:image")));
    }
    graph(nodes)
}

fn listed(answer: &Value) -> &Vec<Value> {
    answer["diagnostics"].as_array().unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_large_workflow_is_told_in_groups_and_by_page() {
    let mut agent = Agent::connect("check-large").await;
    let doc = json!({"graph": large()});
    let ask = |more: Value| {
        let mut args = doc.clone();
        args.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        args
    };
    // Without new arguments every problem is listed, as before, and told in groups after that.
    let plain = agent.ok("validate_graph", ask(json!({}))).await;
    let missing = |d: &&Value| d["code"] == "file.missing";
    assert_eq!(listed(&plain).iter().filter(missing).count(), 225);
    assert_eq!(plain["ok"], false);
    assert!(plain.get("path").is_none());
    let group = &plain["summary"]["groups"][0];
    assert_eq!(
        (&group["code"], &group["count"]),
        (&json!("file.missing"), &json!(225))
    );

    let limited = agent.ok("validate_graph", ask(json!({"limit": 5}))).await;
    assert_eq!(listed(&limited)[..], listed(&plain)[..5]);
    assert_eq!(
        limited["summary"], plain["summary"],
        "the groups tell all of them"
    );
    let size = limited.to_string().len();
    let path = agent
        .ok(
            "validate_graph",
            ask(json!({"limit": 5, "level": "execution"})),
        )
        .await;
    println!(
        "450 nodes: plain {}, limit 5 {size}, execution with limit 5 {} bytes",
        plain.to_string().len(),
        path.to_string().len()
    );
    assert!(size < 5_000 && path.to_string().len() < 5_000, "{size}");
    assert_eq!(path["path"]["runs"].as_array().unwrap().len(), 5);
    assert_eq!(path["path"]["more_runs"], 445);

    let page = agent
        .ok("validate_graph", ask(json!({"limit": 5, "offset": 5})))
        .await;
    assert_eq!(listed(&page)[..], listed(&plain)[5..10]);
    let id = listed(&plain)[7]["id"].clone();
    let one = agent.ok("validate_graph", ask(json!({"ids": [id]}))).await;
    assert_eq!(listed(&one)[..], listed(&plain)[7..8]);
    let node = agent.ok("validate_graph", ask(json!({"node": "n_pic9", "code": "file.missing", "severity": "error", "scope": "root"}))).await;
    assert_eq!(listed(&node).len(), 1);
    assert_eq!(
        node["summary"]["groups"][0]["examples"][0]["node"], "n_pic9",
        "what was asked for comes first"
    );
    let none = agent
        .ok("validate_graph", ask(json!({"level": "structural"})))
        .await;
    assert_eq!((&none["ok"], listed(&none).len()), (&json!(true), 0));
}

/// The branch a switch leaves is a warning and the run is made; its path says which nodes stay out.
#[tokio::test(flavor = "multi_thread")]
async fn the_run_goes_past_a_branch_it_does_not_take() {
    let mut agent = Agent::connect("check-branch").await;
    let mut nodes = Map::new();
    nodes.insert("n_good".into(), text("a fox"));
    nodes.insert(
        "n_bad".into(),
        json!({"type": "graft.std@1.0/StringTemplate", "inputs": {}}),
    );
    let inputs = json!({"index": {"value": 0}, "values.0": {"from": "n_good:text"}, "values.1": {"from": "n_bad:text"}});
    nodes.insert(
        "n_sw".into(),
        json!({"type": "graft.std@1.0/Switch", "inputs": inputs}),
    );
    nodes.insert("n_show".into(), show("n_sw:value"));
    let doc = graph(nodes.clone());
    let found = agent
        .ok(
            "validate_graph",
            json!({"graph": doc, "level": "execution"}),
        )
        .await;
    assert_eq!(found["ok"], true, "{found}");
    assert_eq!(
        found["path"]["not_run"][0],
        json!({"node": "n_bad", "why": "not used now: n_sw takes values.0"})
    );
    assert!(
        listed(&found)[0]["message"]
            .as_str()
            .unwrap()
            .contains("not used now")
    );
    let ran = agent.ok("run", json!({"graph": doc, "wait": true})).await;
    assert_eq!(ran["status"], "succeeded", "{ran}");

    nodes["n_sw"]["inputs"]["index"] = json!({"value": 1});
    let doc = graph(nodes);
    let found = agent
        .ok(
            "validate_graph",
            json!({"graph": doc, "targets": ["n_show"]}),
        )
        .await;
    let stops = found["path"]["missing"].as_array().unwrap();
    assert_eq!((&found["ok"], stops.len()), (&json!(false), 1), "{found}");
}
