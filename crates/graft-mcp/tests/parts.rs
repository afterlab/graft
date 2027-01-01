//! Reading a workflow of 450 nodes part by part, and edits that are tried, told and taken back, as an agent asks for them.

mod common;

use common::Agent;
use serde_json::{Map, Value, json};
use std::time::Instant;

/// 28 lanes of 16 nodes that end in a picture each, a shared size, and a subgraph that every lane calls: 450 nodes.
fn large() -> Value {
    let node = |ty: &str, inputs: Value| json!({"type": ty, "inputs": inputs});
    let from = |from: String| json!({"from": from});
    let mut nodes = Map::new();
    nodes.insert(
        "n_size".into(),
        node("graft.std@1.0/Int", json!({"value": {"value": 1024}})),
    );
    for i in 0..28 {
        let mut add = |id: &str, n: Value| drop(nodes.insert(format!("n_{id}{i}"), n));
        add(
            "ckpt",
            node(
                "graft.core@1.0/LoadCheckpoint",
                json!({"ckpt": {"value": {"kind": "checkpoint", "name": format!("painter-{i}.safetensors"), "arch": "sdxl"}}}),
            ),
        );
        add(
            "words",
            node(
                "graft.std@1.0/String",
                json!({"value": {"value": format!("a fox in the snow at dawn, lane {i}, soft light, wide shot")}}),
            ),
        );
        add(
            "more",
            node(
                "graft.std@1.0/String",
                json!({"value": {"value": "film grain"}}),
            ),
        );
        for k in 0..10 {
            let before = match k {
                0 => format!("n_words{i}:value"),
                k => format!("n_join{}_{i}:text", k - 1),
            };
            add(
                &format!("join{k}_"),
                node(
                    "graft.std@1.0/StringConcat",
                    json!({"parts.0": from(before), "parts.1": from(format!("n_more{i}:value")), "separator": {"value": ", "}}),
                ),
            );
        }
        add(
            "call",
            node(
                "@sub/sg_say",
                json!({"text": from(format!("n_join9_{i}:text"))}),
            ),
        );
        add(
            "show",
            node(
                "graft.std@1.0/PreviewAny",
                json!({"value": from(format!("n_call{i}:text"))}),
            ),
        );
        add(
            "model",
            node(
                "graft.std@1.0/PreviewAny",
                json!({"value": from(format!("n_ckpt{i}:model"))}),
            ),
        );
    }
    let sub = json!({"title": "Say", "inputs": [{"name": "text", "type": "String"}, {"name": "end", "type": "String", "default": "."}],
        "nodes": {"n_say": node("graft.std@1.0/StringConcat", json!({"parts.0": from("$in:text".into()), "parts.1": from("$in:end".into())}))},
        "outputs": [{"name": "text", "type": "String", "from": "n_say:text"}]});
    assert_eq!(nodes.len() + 1, 450);
    let places: Map<String, Value> = (nodes.keys().enumerate())
        .map(|(i, id)| {
            (
                id.clone(),
                json!({"pos": [(i % 20) as f32 * 400.0, (i / 20) as f32 * 500.0]}),
            )
        })
        .collect();
    json!({"format": "graft.graph", "version": 1, "id": "large", "meta": {"title": "Large"}, "nodes": nodes, "layout": {"root": {"nodes": places}}, "subgraphs": {"sg_say": sub}})
}

fn ids(part: &Value, scope: &str) -> Vec<String> {
    let nodes = match scope {
        "root" => &part["graph"]["nodes"],
        sub => &part["graph"]["subgraphs"][sub]["nodes"],
    };
    nodes
        .as_object()
        .map(|n| n.keys().cloned().collect())
        .unwrap_or_default()
}

async fn open(agent: &mut Agent) -> Value {
    let file = agent.dir.join("large.graft");
    std::fs::write(&file, large().to_string()).unwrap();
    agent.ok("open_graph", json!({"path": file})).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_large_workflow_is_read_in_small_parts() {
    let mut agent = Agent::connect("parts-large").await;
    open(&mut agent).await;
    let mut sizes = Vec::new();
    let whole = agent.ok("get_graph", json!({})).await.to_string().len();
    // Every part an agent works with is small; only the lines of all nodes are as long as the workflow.
    for (ask, limit) in [
        (json!({"as": "lines"}), whole * 3 / 5),
        (json!({"nodes": ["n_join4_7", "n_call7"]}), 6_000),
        (json!({"nodes": ["n_join4_7"], "values": true}), 6_000),
        (json!({"upstream": "n_show7"}), 6_000),
        (json!({"upstream": "n_show7", "as": "lines"}), 6_000),
        (
            json!({"upstream": "n_show7", "as": "lines", "values": true}),
            6_000,
        ),
        (json!({"downstream": "n_words7"}), 6_000),
        (json!({"scope": "sg_say"}), 6_000),
        (json!({"types": ["LoadCheckpoint"], "as": "lines"}), 6_000),
        (json!({"find": "models", "as": "lines"}), 6_000),
        (json!({"find": "outputs", "as": "lines"}), 6_000),
        (json!({"find": "unconnected", "as": "lines"}), 6_000),
        (json!({"since": 0}), 6_000),
    ] {
        let began = Instant::now();
        let text = agent.ok("get_graph", ask.clone()).await.to_string();
        sizes.push(format!(
            "{} bytes, {} ms: get_graph {ask}",
            text.len(),
            began.elapsed().as_millis()
        ));
        assert!(text.len() <= limit, "{ask}: {} of {limit}", text.len());
    }
    let ask = json!({"upstream": "n_show7", "include_layout": true, "as": "lines"});
    let placed = agent.ok("get_graph", ask).await.to_string().len();
    sizes.push(format!("{placed} bytes: the same lines with their places"));
    assert!(placed < 6_000, "{placed}");
    let about = agent
        .ok("describe_node", json!({"type": "@sub/sg_say"}))
        .await;
    sizes.push(format!(
        "{} bytes: describe_node @sub/sg_say with 28 calls",
        about.to_string().len()
    ));
    println!("450 nodes, all of it {whole} bytes\n{}", sizes.join("\n"));

    let part = agent.ok("get_graph", json!({"upstream": "n_show7"})).await;
    let mut want: Vec<String> = (0..10).map(|k| format!("n_join{k}_7")).collect();
    want.extend(["n_call7", "n_more7", "n_show7", "n_words7"].map(String::from));
    let mut got = ids(&part, "root");
    want.sort();
    got.sort();
    assert_eq!(
        (got, ids(&part, "sg_say")),
        (want, vec!["n_say".to_owned()])
    );
    assert_eq!(agent.structured.take().as_ref(), Some(&part));
}

#[tokio::test(flavor = "multi_thread")]
async fn lines_say_types_links_values_and_calls() {
    let mut agent = Agent::connect("parts-lines").await;
    open(&mut agent).await;
    let lines = |v: Value| v["lines"].as_str().unwrap().to_owned();
    let some = json!({"nodes": ["n_join0_3", "n_call3", "n_say"], "as": "lines"});
    let text = lines(agent.ok("get_graph", some.clone()).await);
    for line in [
        "n_join0_3: StringConcat parts.0=n_words3:value parts.1=n_more3:value separator=\", \"",
        "n_call3: @sub/sg_say text=n_join9_3:text",
        "n_say: StringConcat parts.0=$in:text parts.1=$in:end",
        "links that lead out: ",
    ] {
        assert!(text.contains(line), "{line} in\n{text}");
    }
    assert!(
        text.contains("inside subgraph sg_say \"Say\" (called by n_call0, "),
        "{text}"
    );
    let mut with = some;
    with["values"] = true.into();
    let text = lines(agent.ok("get_graph", with).await);
    assert!(
        text.contains("parts.1=n_more3:value(=\"film grain\")"),
        "{text}"
    );
    assert!(text.contains("end=\".\"(default)"), "{text}");
    // Lines go with places too, and have a shape of their own in the structured part.
    let placed = json!({"nodes": ["n_size"], "as": "lines", "include_layout": true});
    let placed = agent.ok("get_graph", placed).await;
    assert!(
        placed["arrangement"][0]["nodes"]["n_size"].is_array(),
        "{placed}"
    );
    assert_eq!(
        placed["arrangement"][0]["nodes"].as_object().unwrap().len(),
        1
    );
    assert_eq!(agent.structured.take(), Some(placed));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_edit_is_tried_told_and_taken_back() {
    let mut agent = Agent::connect("parts-edit").await;
    open(&mut agent).await;
    let ops = json!([{"op": "set_input", "to": "n_more7:value", "value": "sharp"}, {"op": "remove_nodes", "ids": ["n_show7"]}]);
    let began = Instant::now();
    let tried = agent
        .ok("edit_graph", json!({"ops": ops, "preview": true}))
        .await;
    let took = began.elapsed();
    assert_eq!(
        (&tried["revision"], tried.get("edit")),
        (&json!(0), None),
        "{tried}"
    );
    let done = agent.ok("edit_graph", json!({"ops": ops})).await;
    println!(
        "450 nodes: preview {} bytes in {took:?}, edit {} bytes",
        tried.to_string().len(),
        done.to_string().len()
    );
    assert_eq!(
        (&done["summary"], &done["revision"]),
        (&tried["summary"], &json!(1))
    );
    assert_eq!(done["summary"]["nodes_modified"], 2);
    let edit = done["edit"].as_str().unwrap().to_owned();

    let diff = agent.ok("get_graph", json!({"edit": edit})).await;
    assert_eq!(
        diff["changes"]["nodes_removed"][0]["node"], "n_show7",
        "{diff}"
    );
    assert_eq!(
        diff["changes"]["inputs_changed"][0]["after"],
        json!({"value": "sharp"})
    );
    assert!(diff.to_string().len() < 2_000);
    agent
        .ok(
            "edit_graph",
            json!({"ops": [{"op": "set_input", "to": "n_more7:value", "value": "soft"}]}),
        )
        .await;
    let back = agent
        .ok("edit_graph", json!({"undo": edit, "base_revision": 2}))
        .await;
    println!(
        "450 nodes: diff {} bytes, undo {} bytes",
        diff.to_string().len(),
        back.to_string().len()
    );
    assert_eq!(back["kept"][0]["what"], "n_more7:value", "{back}");
    assert_eq!(back["kept"].as_array().unwrap().len(), 1);
    let now = agent
        .ok("get_graph", json!({"nodes": ["n_show7", "n_more7"]}))
        .await;
    assert_eq!(
        now["graph"]["nodes"]["n_show7"],
        large()["nodes"]["n_show7"]
    );
    assert_eq!(
        now["graph"]["nodes"]["n_more7"]["inputs"]["value"]["value"],
        "soft"
    );
    let since = agent.ok("get_graph", json!({"since": 2})).await;
    assert_eq!(
        since["changes"]["nodes_added"][0]["node"], "n_show7",
        "{since}"
    );
    let old = agent.ok("get_graph", json!({"since": 99})).await;
    assert_eq!(old["too_old"], true);
    let (error, text) = agent.call("edit_graph", json!({"undo": "e_nobody"})).await;
    assert!(
        error && text[0].to_string().contains("no edit e_nobody"),
        "{text:?}"
    );
}
