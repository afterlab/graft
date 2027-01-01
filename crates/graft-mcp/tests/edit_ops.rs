//! The ops of `edit_graph` as a client meets them: what it takes, what the list says of it, and what a refusal teaches.

mod common;

use common::Agent;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

async fn document(agent: &mut Agent) {
    agent.ok("open_graph", json!({"new_title": "fox"})).await;
    let tools = agent.tools().await;
    let edit = tools.iter().find(|t| t["name"] == "edit_graph").unwrap();
    let lines = edit["description"].as_str().unwrap().lines();
    let mut ops: Vec<Value> = lines
        .filter(|l| l.starts_with('{'))
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    ops.push(json!({"op": "add_node", "id": "join", "type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"value": "a"}}}));
    agent.ok("edit_graph", json!({"ops": ops})).await;
}

/// The ops of the whole schema: name, fields, and which of them must be there.
fn whole() -> Vec<(String, Map<String, Value>, Vec<String>)> {
    let schema = graft_mcp::tools::whole_edit_graph_schema();
    let forms = schema["$defs"]["EditOp"]["oneOf"].as_array().unwrap();
    let one = |f: &Value| {
        let mut fields = f["properties"].as_object().unwrap().clone();
        let name = fields.remove("op").unwrap()["const"]
            .as_str()
            .unwrap()
            .to_owned();
        let needed = f["required"].as_array().unwrap().iter();
        let needed = needed.map(|n| n.as_str().unwrap().to_owned());
        (name, fields, needed.filter(|n| n != "op").collect())
    };
    forms.iter().map(one).collect()
}

fn names(v: &Value) -> Vec<&str> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect()
}

/// What the list says of the ops in short is what the types take: every op, every field, and which may be left out.
#[tokio::test(flavor = "multi_thread")]
async fn the_short_list_of_ops_says_what_is_taken() {
    let mut agent = Agent::connect("ops-list").await;
    let tools = agent.tools().await;
    let edit = tools.iter().find(|t| t["name"] == "edit_graph").unwrap();
    let forms = edit["inputSchema"]["$defs"]["EditOp"]["anyOf"]
        .as_array()
        .unwrap();
    let (common, rare): (Vec<&Value>, Vec<&Value>) = forms
        .iter()
        .partition(|f| f["properties"]["op"]["const"].is_string());
    let [rare] = rare[..] else {
        panic!("one entry for the rare ops")
    };
    let words = rare["description"].as_str().unwrap();
    let all = whole();
    assert_eq!(all.len(), 42);
    for (name, fields, needed) in &all {
        if let Some(f) = common
            .iter()
            .find(|f| f["properties"]["op"]["const"] == **name)
        {
            let has: BTreeSet<&String> = f["properties"]
                .as_object()
                .unwrap()
                .keys()
                .filter(|k| *k != "op")
                .collect();
            assert_eq!(has, fields.keys().collect(), "{name}");
            let must: BTreeSet<&str> = names(&f["required"])
                .into_iter()
                .filter(|n| *n != "op")
                .collect();
            assert_eq!(must, needed.iter().map(String::as_str).collect(), "{name}");
            continue;
        }
        assert!(
            names(&rare["properties"]["op"]["enum"]).contains(&name.as_str()),
            "{name}"
        );
        let at = words
            .find(&format!(" {name}("))
            .unwrap_or_else(|| panic!("{name} has no fields"));
        let said = words[at..]
            .split_once('(')
            .unwrap()
            .1
            .split_once(')')
            .unwrap()
            .0;
        let mut said: Vec<&str> = said.split(", ").collect();
        said.sort_unstable();
        let fields = fields.keys().filter(|k| *k != "scope").map(|k| {
            let may = !needed.contains(k);
            format!("{k}{}", if may { "?" } else { "" })
        });
        let mut fields: Vec<String> = fields.collect();
        fields.sort_unstable();
        assert_eq!(said, fields, "{name}");
    }
    assert_eq!(
        common.len() + names(&rare["properties"]["op"]["enum"]).len(),
        all.len()
    );
}

/// Ops this branch only declares; the list goes when they are built.
const NOT_BUILT: &[&str] = &["change_sockets", "copy_subgraph"];

/// The example a refusal gave.
fn example(said: &str) -> Value {
    let line = said.lines().find_map(|l| l.strip_prefix("Example: "));
    serde_json::from_str(line.unwrap_or_else(|| panic!("no example in {said}"))).unwrap()
}

/// Every op, written wrong: the refusal has its fields and an example, and the example is taken as it stands.
#[tokio::test(flavor = "multi_thread")]
async fn a_refusal_teaches_the_op() {
    let mut agent = Agent::connect("ops-taught").await;
    document(&mut agent).await;
    let mut learnt: Vec<(usize, String, Value)> = Vec::new();
    let before = agent.ok("get_graph", json!({"include_layout": true})).await;
    for (name, fields, needed) in whole() {
        // The field it cannot do without is left out.
        let missing = needed.iter().find(|n| *n != "scope").unwrap();
        let (error, said) = agent
            .call("edit_graph", json!({"ops": [{"op": name}]}))
            .await;
        let said = said[0].as_str().unwrap();
        assert!(
            error && said.contains(&format!("{name} takes ")),
            "{name}: {said}"
        );
        for field in fields.keys() {
            assert!(
                said.contains(&format!("\"{field}\"")),
                "{name} {field}: {said}"
            );
        }
        assert!(said.contains(missing), "{name}: {said}");
        let op = example(said);
        assert_eq!(op["op"], *name);
        // The order in which the examples build on each other is that of the source.
        let order = include_str!("../src/edit_ops.rs").find(&format!("r#\"{{\"op\":\"{name}\""));
        learnt.push((order.unwrap(), name, op));
    }
    assert_eq!(
        before,
        agent.ok("get_graph", json!({"include_layout": true})).await
    );
    learnt.sort_by_key(|l| l.0);
    let skipped = |name: &str| name == "bind_asset" || NOT_BUILT.contains(&name);
    for (_, name, op) in learnt.iter().filter(|l| !skipped(&l.1)) {
        let (error, said) = agent.call("edit_graph", json!({"ops": [op]})).await;
        assert!(!error, "{name}: {said:?}");
    }
}

/// A rare op of the right form that the graph refuses is explained too; a common one and a stale revision are not.
#[tokio::test(flavor = "multi_thread")]
async fn only_what_the_client_cannot_know_is_explained() {
    let mut agent = Agent::connect("ops-refused").await;
    document(&mut agent).await;
    let said = |(error, blocks): (bool, Vec<Value>)| {
        assert!(error, "{blocks:?}");
        // The error itself still is the second block.
        (
            blocks[0].as_str().unwrap().to_owned(),
            blocks[1]["error"].clone(),
        )
    };
    let gone = json!({"ops": [{"op": "move_nodes", "ids": ["nobody"], "delta": [1, 1]}]});
    let (text, kind) = said(agent.call("edit_graph", gone).await);
    assert!(
        text.contains("nobody") && text.contains("move_nodes takes"),
        "{text}"
    );
    assert_eq!(kind, "edit");
    let common = json!({"ops": [{"op": "connect", "from": "nobody:a", "to": "save:images"}]});
    let (text, _) = said(agent.call("edit_graph", common).await);
    assert!(!text.contains("takes {"), "{text}");
    let stale = json!({"base_revision": 0, "ops": [{"op": "remove_notes", "ids": ["a"]}]});
    let (text, _) = said(agent.call("edit_graph", stale).await);
    assert!(
        text.contains("re-read") && !text.contains("takes {"),
        "{text}"
    );
}

/// Each op in the other ways it could be written before: no scope, `ty` for the type, null for what is not given, only what
/// must be there.
#[tokio::test(flavor = "multi_thread")]
async fn every_form_of_an_op_is_still_taken() {
    let mut agent = Agent::connect("ops-forms").await;
    document(&mut agent).await;
    let ops = [
        json!({"op": "add_node", "ty": "graft.std@1.0/String"}),
        json!({"op": "add_node", "id": null, "type": "graft.std@1.0/String", "pos": null, "title": null, "inputs": {}, "props": {}}),
        json!({"op": "add_node", "id": "wd", "type": "graft.std@1.0/String", "inputs": {"value": {"value": "x"}}, "pos": [1, 2.5], "title": "W", "props": {"a": {"b": [1]}}}),
        json!({"op": "add_node", "id": "w2", "type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": "wd:value"}}}),
        json!({"op": "connect", "from": "wd:value", "to": "join:parts.0"}),
        json!({"op": "disconnect", "to": "join:parts.0"}),
        json!({"op": "set_input", "to": "sampler:steps", "value": 12}),
        json!({"op": "reset_input", "to": "sampler:steps"}),
        json!({"op": "replace_node", "id": "wd", "ty": "graft.std@1.0/String"}),
        json!({"op": "set_node_mode", "ids": ["wd"], "mode": "muted"}),
        json!({"op": "set_node_mode", "ids": ["wd"], "mode": "active"}),
        json!({"op": "set_node_title", "id": "wd", "title": null}),
        json!({"op": "set_node_title", "id": "wd"}),
        json!({"op": "set_node_color", "ids": ["wd"], "color": "#AA3300"}),
        json!({"op": "set_node_color", "ids": ["wd"]}),
        json!({"op": "set_node_layout", "id": "wd", "layout": null}),
        json!({"op": "set_node_layout", "id": "wd"}),
        json!({"op": "insert_on_link", "link": "save:images", "ty": "graft.core@1.0/ImageScale", "pos": [0, 0]}),
        json!({"op": "add_variadic_port", "id": "join", "port": "parts.1"}),
        json!({"op": "add_reroute", "pos": [0, 0]}),
        json!({"op": "add_frame", "frame": {"rect": [0, 0, 10, 10], "title": "", "color": "label1"}}),
        json!({"op": "add_note", "note": {"rect": [0, 0, 10, 10], "text": "", "color": "label1"}}),
        json!({"op": "collapse_to_subgraph", "ids": ["wd"], "title": "One"}),
        json!({"op": "collapse_to_subgraph", "ids": ["latent"], "title": "Two", "subgraph": "sg_two", "call": "two"}),
        json!({"op": "expand_subgraph_call", "id": "two"}),
        json!({"op": "set_bank", "name": "a", "bank": {"name": "animals.txt"}}),
        json!({"op": "set_bank", "name": "a"}),
        json!({"op": "set_bank", "name": "a", "bank": null}),
        json!({"op": "set_meta", "meta": {}}),
        json!({"op": "remove_nodes", "ids": ["w2"]}),
    ];
    for op in ops {
        let (error, said) = agent
            .call("edit_graph", json!({"ops": [op], "label": "one"}))
            .await;
        assert!(!error, "{op}: {said:?}");
    }
    // An empty list of ops is an edit that changes nothing, as ever; without ops and undo there is nothing to do.
    agent.ok("edit_graph", json!({"ops": []})).await;
    for args in [json!({}), json!({"ops": [], "undo": "e_1"})] {
        let (error, said) = agent.call("edit_graph", args).await;
        assert!(
            error && said[0].as_str().unwrap().contains("give ops, or undo"),
            "{said:?}"
        );
    }
}
