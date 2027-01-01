//! Long texts in pages, a subgraph's sockets and copies, and workflows beside each other, as an agent asks for them.

mod common;

use common::Agent;
use serde_json::{Value, json};
use std::path::Path;

const LONG: &str = "Füchse 🦊 im Schnee, 雪の中の狐, \"soft\" light\n";

fn words(value: &str) -> Value {
    json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": value}}})
}

/// A workflow with a long text on top, one in a subgraph that is called twice, and one in the properties of a node.
async fn open(agent: &mut Agent, text: &str) -> std::path::PathBuf {
    let call = json!({"type": "@sub/sg_say", "inputs": {}});
    let mut note = words("short");
    note["props"] = json!({"why": text});
    let doc = json!({"format": "graft.graph", "version": 1, "id": "g", "meta": {"title": "Fox"},
        "nodes": {"long": words(text), "kept": note, "one": call, "two": call,
            "join": {"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"from": "long:value"}, "parts.1": {"from": "one:out"}}}},
        "subgraphs": {"sg_say": {"title": "Say", "inputs": [], "nodes": {"deep": words(text)},
            "outputs": [{"name": "out", "type": "String", "from": "deep:value"}]}}});
    let path = agent.dir.join("Fox.graft");
    std::fs::write(&path, doc.to_string()).unwrap();
    agent.ok("open_graph", json!({"path": path})).await;
    path
}

/// Every page of a text, put together, and how many they were.
async fn pages(agent: &mut Agent, mut args: Value) -> (String, usize) {
    let (mut out, mut n) = (String::new(), 0);
    loop {
        let page = agent.ok("get_graph", args.clone()).await;
        out += page["text"].as_str().unwrap();
        n += 1;
        match page.get("next") {
            Some(next) => args["offset"] = next.clone(),
            None => {
                assert_eq!(page["chars"], out.chars().count());
                return (out, n);
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_text_is_read_in_pages() {
    let mut agent = Agent::connect("texts").await;
    let text = LONG.repeat(1_500);
    open(&mut agent, &text).await;
    let want = text.chars().count().div_ceil(20_000);
    assert!(want > 2);
    for args in [
        json!({"text": "long:value"}),
        json!({"text": "deep:value", "scope": "sg_say"}),
        json!({"text": "kept:props.why"}),
        // What a link is known to bring, before any run.
        json!({"text": "join:parts.0"}),
    ] {
        let (read, n) = pages(&mut agent, args.clone()).await;
        assert!(read == text && n == want, "{args}: {n} pages");
    }
    // Where a line is cut it says what to ask for, and that is taken.
    let lines = agent.ok("get_graph", json!({"as": "lines"})).await;
    let lines = lines["lines"].as_str().unwrap();
    let more = text.chars().count() - 1_200;
    for (ask, args) in [
        ("text=long:value", json!({"text": "long:value"})),
        (
            "text=deep:value scope=sg_say",
            json!({"text": "deep:value", "scope": "sg_say"}),
        ),
        ("text=kept:props.why", json!({"text": "kept:props.why"})),
    ] {
        assert!(
            lines.contains(&format!("… ({more} more characters: get_graph {ask})")),
            "{ask}: {lines}"
        );
        agent.ok("get_graph", args).await;
    }

    // Anything that is no text is read as JSON; a value nobody set is the node's own.
    let sep = agent
        .ok("get_graph", json!({"text": "join:separator"}))
        .await;
    assert_eq!(sep["offset"], 0);
    for (args, why) in [
        (
            json!({"text": "deep:value"}),
            "it is in sg_say: say so with scope",
        ),
        (json!({"text": "nobody:value"}), "there is no node nobody"),
        (json!({"text": "long:nothing"}), "it has value"),
        (json!({"text": "long"}), "node:port"),
        (
            json!({"text": "long:value", "offset": 10_000_000}),
            "none begins at offset",
        ),
        (
            json!({"text": "long:value", "scope": "sg_no"}),
            "no scope sg_no",
        ),
    ] {
        let (error, said) = agent.call("get_graph", args.clone()).await;
        assert!(
            error && said[0].as_str().unwrap().contains(why),
            "{args}: {said:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn one_call_gets_a_subgraph_and_sockets_of_its_own() {
    let mut agent = Agent::connect("own-sub").await;
    open(&mut agent, "a fox").await;
    let before = agent.ok("get_graph", json!({})).await["graph"].take();
    let ops = json!([
        {"op": "copy_subgraph", "id": "two", "subgraph": "sg_own"},
        {"op": "change_sockets", "id": "sg_own", "add_inputs": [{"name": "words", "to": "deep:value"}], "rename_outputs": {"out": "said"}},
        {"op": "set_input", "to": "two:words", "value": "a wolf"}
    ]);
    let tried = agent
        .ok("edit_graph", json!({"ops": ops, "preview": true}))
        .await;
    assert!(tried.to_string().contains("sg_own"), "{tried}");
    let done = agent.ok("edit_graph", json!({"ops": ops})).await;
    let after = agent.ok("get_graph", json!({})).await["graph"].take();
    assert_eq!(
        after["subgraphs"]["sg_say"], before["subgraphs"]["sg_say"],
        "the shared one is as it was"
    );
    assert_eq!(after["nodes"]["one"], before["nodes"]["one"]);
    assert_eq!(after["nodes"]["two"]["type"], "@sub/sg_own");
    assert_eq!(
        after["subgraphs"]["sg_own"]["inputs"][0]["default"],
        "a fox"
    );
    // Another edit, and then the older one is taken back.
    agent
        .ok(
            "edit_graph",
            json!({"ops": [{"op": "set_input", "to": "long:value", "value": "later"}]}),
        )
        .await;
    agent.ok("edit_graph", json!({"undo": done["edit"]})).await;
    let mut now = agent.ok("get_graph", json!({})).await["graph"].take();
    assert_eq!(now["nodes"]["long"]["inputs"]["value"]["value"], "later");
    now["nodes"]["long"] = before["nodes"]["long"].clone();
    assert_eq!(now["nodes"], before["nodes"]);
    assert_eq!(now["subgraphs"], before["subgraphs"]);
}

fn ids(list: &Value) -> Vec<&str> {
    list.as_array()
        .into_iter()
        .flatten()
        .filter_map(|n| n["node"].as_str())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn copies_are_compared_closed_and_found_again() {
    let mut agent = Agent::connect_set(
        "beside",
        || {},
        |config| {
            config.workflows_dir = Some(config.data_dir.join("flows"));
        },
    )
    .await;
    let path = open(&mut agent, "a fox").await;
    let docs = agent.ok("list_documents", json!({})).await;
    let one = docs
        .as_array()
        .unwrap()
        .iter()
        .find(|d| !d["path"].is_null())
        .unwrap()["doc"]
        .clone();
    let copy = agent.ok("open_graph", json!({"copy": one})).await["doc"].clone();
    let docs = agent.ok("list_documents", json!({})).await;
    let info = docs
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["doc"] == copy)
        .unwrap();
    assert_eq!(
        (&info["title"], &info["dirty"]),
        (&json!("Fox copy"), &json!(true))
    );
    agent.ok("edit_graph", json!({"doc": copy, "ops": [{"op": "add_node", "id": "new", "type": "graft.std@1.0/String"}]})).await;
    for against in [one.clone(), json!(path)] {
        let found = agent
            .ok("get_graph", json!({"doc": copy, "against": against}))
            .await;
        assert_eq!(
            (ids(&found["changes"]["nodes_added"]), &found["against"]),
            (vec!["new"], &against),
            "{found}"
        );
    }
    let (error, said) = agent
        .call("get_graph", json!({"doc": copy, "against": "saved"}))
        .await;
    assert!(
        error && said[0].as_str().unwrap().contains("has no file yet"),
        "{said:?}"
    );
    let same = agent
        .ok("get_graph", json!({"doc": one, "against": "saved"}))
        .await;
    assert!(ids(&same["changes"]["nodes_added"]).is_empty());

    let saved = json!({"saved": true});
    assert_eq!(agent.ok("list_documents", saved.clone()).await, json!([]));
    let flows = agent.dir.join("data").join("flows");
    std::fs::create_dir_all(flows.join("more")).unwrap();
    std::fs::copy(&path, flows.join("more").join("Fox.graft")).unwrap();
    let found = agent.ok("list_documents", saved).await;
    assert_eq!(found[0]["title"], "Fox");
    assert!(Path::new(found[0]["path"].as_str().unwrap()).ends_with("more/Fox.graft"));

    // Work that was not saved is kept, and the answer says so; a saved one is only closed.
    assert_eq!(
        agent.ok("close_document", json!({"doc": copy})).await,
        json!({"closed": copy, "kept": true})
    );
    assert_eq!(
        agent.ok("close_document", json!({"doc": one})).await,
        json!({"closed": one})
    );
    let kept = std::fs::read_dir(agent.dir.join("data").join("recovery"))
        .unwrap()
        .count();
    assert_eq!(kept, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_of_comfyui_is_refused_in_words_without_the_app() {
    let mut agent = Agent::connect("comfy").await;
    let path = agent.dir.join("theirs.json");
    std::fs::write(&path, r#"{"nodes": [], "links": []}"#).unwrap();
    let (error, said) = agent.call("open_graph", json!({"path": path})).await;
    let said = said[0].as_str().unwrap();
    assert!(
        error && said.contains("ComfyUI") && said.contains("open Graft"),
        "{said}"
    );
}
