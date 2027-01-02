//! The MCP server as an agent meets it: JSON-RPC against an engine with the shipped node catalog, and
//! nothing but the tool list to go by.

mod common;

use common::Agent;
use serde_json::{Map, Value, json};

/// Every path at which an object has the key `ty`.
fn ty_keys(v: &Value, at: &str, out: &mut Vec<String>) {
    match v {
        Value::Object(o) => {
            for (k, v) in o {
                let at = format!("{at}/{k}");
                if k == "ty" {
                    out.push(at.clone());
                }
                ty_keys(v, &at, out);
            }
        }
        Value::Array(a) => a.iter().for_each(|v| ty_keys(v, at, out)),
        _ => {}
    }
}

/// Where `answer` is not what its tool declares: a field without a place in the schema, or a promised one left out. `defs` are
/// the types the schema names.
fn undeclared(answer: &Value, schema: &Value, defs: &Value, at: &str, out: &mut Vec<String>) {
    let schema = match schema["$ref"].as_str() {
        Some(name) => &defs[name.trim_start_matches("#/$defs/")],
        None => schema,
    };
    match answer {
        Value::Array(items) => {
            for item in items {
                undeclared(item, &schema["items"], defs, at, out);
            }
        }
        // A form of several, and a map or a value of any kind, has no list of fields to compare with.
        Value::Object(o) if schema["properties"].is_object() && schema.get("oneOf").is_none() => {
            let open = schema.get("additionalProperties").is_some();
            for (k, v) in o {
                let field = &schema["properties"][k];
                match field {
                    Value::Null if open => {}
                    Value::Null => out.push(format!("{at}/{k} is not declared")),
                    _ => undeclared(v, field, defs, &format!("{at}/{k}"), out),
                }
            }
            for k in schema["required"].as_array().into_iter().flatten() {
                if o.get(k.as_str().unwrap()).is_none() {
                    out.push(format!("{at} has no {k}"));
                }
            }
        }
        _ => {}
    }
}

/// The structured part of an answer is the text, and fits what the list says of it. Words, refusals and answers with
/// pictures have none.
fn the_same_twice(
    tools: &[Value],
    tool: &str,
    error: bool,
    blocks: &[Value],
    structured: Option<Value>,
) {
    let listed = tools.iter().find(|t| t["name"] == *tool).unwrap();
    let schema = &listed["outputSchema"];
    let words = matches!(tool, "list_assets" | "edit_asset" | "view_workflow");
    if error || words {
        assert!(structured.is_none(), "{tool}: {structured:?}");
        assert!(
            error || schema.is_null(),
            "{tool} promises a structured answer"
        );
        return;
    }
    let structured = structured.unwrap_or_else(|| panic!("{tool} has no structured answer"));
    match &blocks[0] {
        list @ Value::Array(_) => {
            let name = if tool == "list_models" {
                "models"
            } else {
                "items"
            };
            assert_eq!(structured, json!({ name: list }), "{tool}");
        }
        one => assert_eq!(structured, *one, "{tool}"),
    }
    if schema.is_null() {
        return;
    }
    for k in schema["required"].as_array().unwrap() {
        assert!(
            structured.get(k.as_str().unwrap()).is_some(),
            "{tool} has no {k}"
        );
    }
    for (k, of) in schema["properties"].as_object().unwrap() {
        let Some(v) = structured.get(k) else { continue };
        let fits = match of["type"].as_str() {
            Some("object") => v.is_object(),
            Some("array") => v.as_array().is_some_and(|a| {
                let item = of["items"]["type"].as_str();
                a.iter().all(|i| {
                    if item == Some("string") {
                        i.is_string()
                    } else {
                        i.is_object()
                    }
                })
            }),
            Some("string") => v.is_string(),
            Some("integer") => v.is_u64(),
            Some("boolean") => v.is_boolean(),
            _ => true,
        };
        assert!(fits, "{tool} {k}: {v} is no {of}");
    }
}

/// A client of an MCP version before structured answers is sent none, and no schema of one; the texts are the same.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_of_before_gets_only_text() {
    let mut old = Agent::connect_as("before", "2025-03-26", || {}, |_| {}).await;
    let mut new = Agent::connect("after").await;
    assert!(
        old.tools()
            .await
            .iter()
            .all(|t| t.get("outputSchema").is_none())
    );
    let listed = new.tools().await;
    let with = listed.iter().filter(|t| t.get("outputSchema").is_some());
    let with: Vec<&str> = with.map(|t| t["name"].as_str().unwrap()).collect();
    let short = [
        "get_graph",
        "edit_graph",
        "validate_graph",
        "run",
        "job_status",
        "list_models",
        "import_model",
    ];
    assert_eq!(with, short);
    for (tool, args) in [
        ("search_nodes", json!({"query": "sampler"})),
        ("list_models", json!({})),
        ("list_plugins", json!({})),
    ] {
        let before = old.ok(tool, args.clone()).await;
        assert!(old.structured.is_none(), "{tool}");
        assert_eq!(before, new.ok(tool, args).await, "{tool}");
        assert!(new.structured.is_some(), "{tool}");
    }
}

/// What a later argument asks for is never left out without a word.
#[tokio::test(flavor = "multi_thread")]
async fn two_questions_at_once_are_refused() {
    let mut agent = Agent::connect("at-once").await;
    agent.ok("open_graph", json!({"new_title": "one"})).await;
    for args in [
        json!({"since": 0, "edit": "e_1"}),
        json!({"since": 0, "nodes": ["a"]}),
        json!({"edit": "e_1", "include_layout": true}),
        json!({"since": 0, "as": "lines"}),
        json!({"against": "saved", "edit": "e_1"}),
        json!({"against": "saved", "nodes": ["a"]}),
    ] {
        let (error, said) = agent.call("get_graph", args).await;
        assert!(
            error && said[0].as_str().unwrap().contains("give one of them"),
            "{said:?}"
        );
    }
    for (tool, args) in [
        ("get_graph", json!({"finds": "models"})),
        ("validate_graph", json!({"levels": "all"})),
        ("run", json!({"hold": ["everything"]})),
        ("job_status", json!({"job_id": "a", "short": true})),
        (
            "job_status",
            json!({"job_id": "a", "log": 20, "brief": true}),
        ),
        ("get_graph", json!({"text": "a:b", "nodes": ["a"]})),
        ("get_graph", json!({"text": "a:b", "since": 0})),
        ("get_graph", json!({"offset": 6000})),
        ("open_graph", json!({"new_title": "a", "copy": "b"})),
        ("run", json!({"seed": "each"})),
        ("run", json!({"sets": [["a:b", 1]]})),
        ("queue", json!({"jobs": ["j1"]})),
        ("queue", json!({"action": "resume", "state": "failed"})),
        ("queue", json!({"action": "cancel", "limit": 3})),
        ("queue", json!({"action": "cancel", "jobs": ["batch:"]})),
        ("view_result", json!({"of": []})),
        ("memory", json!({"free": "all"})),
    ] {
        let (error, said) = agent.call(tool, args).await;
        assert!(
            error && said[0].as_str().unwrap().starts_with("invalid arguments"),
            "{said:?}"
        );
    }
}

/// Several runs of one call have one name.
#[tokio::test(flavor = "multi_thread")]
async fn a_call_that_queues_several_runs_names_them_as_one() {
    let mut agent = Agent::connect("batch-name").await;
    agent.ok("open_graph", json!({"new_title": "words"})).await;
    let ops = json!([
        {"op": "add_node", "id": "words", "type": "graft.std@1.0/String", "inputs": {"value": {"value": "hello"}}},
        {"op": "add_node", "id": "show", "type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "words:value"}}}
    ]);
    agent.ok("edit_graph", json!({"ops": ops})).await;
    let one = agent.ok("run", json!({"wait": true})).await;
    assert!(one.get("batch").is_none(), "{one}");
    for wait in [false, true] {
        let three = agent.ok("run", json!({"count": 3, "wait": wait})).await;
        let first = three["job_ids"][0].as_str().unwrap();
        assert_eq!(three["batch"], format!("batch:{first}"));
    }
}

/// The long lists can be asked for a part.
#[tokio::test(flavor = "multi_thread")]
async fn the_long_lists_take_a_question_and_a_limit() {
    let mut agent = Agent::connect("lists").await;
    let list = async |agent: &mut Agent, tool, args| -> Vec<Value> {
        agent.ok(tool, args).await.as_array().unwrap().clone()
    };
    let all = list(&mut agent, "list_declared_models", json!({})).await;
    assert!(all.len() > 100);
    let kind = all[0]["kind"].clone();
    let some = list(&mut agent, "list_declared_models", json!({"kind": kind})).await;
    let fit = all.iter().filter(|m| m["kind"] == kind).count();
    assert!(some.iter().all(|m| m["kind"] == kind) && some.len() == fit);
    let words = json!({"query": "QWEN image", "missing": true, "limit": 2});
    let some = list(&mut agent, "list_declared_models", words).await;
    assert_eq!(some.len(), 2);
    assert!(
        some.iter()
            .all(|m| m.to_string().to_lowercase().contains("qwen") && m["installed"] == false)
    );
    let none = json!({"arch": "no-such-family"});
    assert!(
        list(&mut agent, "list_declared_models", none)
            .await
            .is_empty()
    );
    let cards = list(&mut agent, "list_model_cards", json!({"limit": 3})).await;
    assert!(cards.len() == 3 && cards.iter().all(|c| c["pick"] == true));
}

fn examples(description: &str) -> Vec<Value> {
    let lines = description.lines().filter(|l| l.starts_with('{'));
    lines.map(|l| serde_json::from_str(l).unwrap()).collect()
}

/// The examples of `edit_graph` are one edit that works on an empty document, as they stand.
#[tokio::test(flavor = "multi_thread")]
async fn the_examples_of_edit_graph_work_on_an_empty_document() {
    let mut agent = Agent::connect("examples").await;
    let tools = agent.tools().await;
    let edit = tools.iter().find(|t| t["name"] == "edit_graph").unwrap();
    let ops = examples(edit["description"].as_str().unwrap());
    assert!(ops.len() >= 6);
    agent.ok("open_graph", json!({"new_title": "fox"})).await;
    let one = agent.ok("edit_graph", json!({"ops": ops})).await;
    assert_eq!(one["revision"], 1);
    // One op a call works too: each builds only on the ones before it.
    agent.ok("open_graph", json!({"new_title": "again"})).await;
    for op in &ops {
        agent.ok("edit_graph", json!({"ops": [op]})).await;
    }
    let graph = agent.ok("get_graph", json!({})).await;
    let nodes = graph["graph"]["nodes"].as_object().unwrap();
    assert_eq!(nodes["sampler"]["inputs"]["steps"], json!({"value": 20}));
    assert_eq!(
        nodes["sampler"]["inputs"]["latent"],
        json!({"from": "latent:latent"})
    );
    assert_eq!(graph["graph"]["interface"]["inputs"][0]["name"], "prompt");
    assert_eq!(
        graph["graph"]["interface"]["outputs"][0]["from"],
        "decode:image"
    );
}

/// A text-to-image graph from what describe_node returns: its op, and what it says is still needed.
#[tokio::test(flavor = "multi_thread")]
async fn describe_node_gives_an_op_that_works() {
    let mut agent = Agent::connect("describe").await;
    agent.ok("open_graph", json!({"new_title": "fox"})).await;
    type Wires<'a> = &'a [(&'a str, &'a str)];
    let wires: &[(&str, &str, Wires)] = &[
        ("ckpt", "LoadCheckpoint", &[]),
        ("pos", "TextEncodeSDXL", &[("clip", "ckpt:clip")]),
        ("neg", "TextEncodeSDXL", &[("clip", "ckpt:clip")]),
        ("latent", "EmptyLatent", &[]),
        (
            "sampler",
            "Sampler",
            &[
                ("model", "ckpt:model"),
                ("positive", "pos:conditioning"),
                ("negative", "neg:conditioning"),
                ("latent", "latent:latent"),
            ],
        ),
        (
            "decode",
            "VAEDecode",
            &[("vae", "ckpt:vae"), ("latent", "sampler:latent")],
        ),
        ("save", "SaveImage", &[("images", "decode:image")]),
    ];
    for (id, ty, links) in wires {
        let spec = agent.ok("describe_node", json!({"type": ty})).await;
        let mut op = spec["add_node"].clone();
        assert_eq!(op["type"], spec["type"]);
        if *ty == "VAEDecode" {
            assert_eq!(op["id"], "vae_decode");
        }
        op["id"] = json!(id);
        for (port, from) in *links {
            op["inputs"][port] = json!({"from": from});
        }
        // Whatever else the node needs, in the form it was given with the blanks filled in.
        for (port, form) in spec["needs"].as_object().unwrap_or(&Map::new()) {
            if op["inputs"].get(port).is_none() {
                let mut form = form.clone();
                let value = form
                    .get_mut("value")
                    .unwrap_or_else(|| panic!("{id}:{port} is not wired"));
                match value {
                    Value::Object(v) => drop(v.insert("name".into(), json!("model.safetensors"))),
                    _ => *value = json!("a red fox"),
                }
                op["inputs"][port] = form;
            }
        }
        agent.ok("edit_graph", json!({"ops": [op]})).await;
    }
    let checked = agent.ok("validate_graph", json!({})).await;
    let codes: Vec<&str> = checked["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|d| d["severity"] == "error")
        .map(|d| d["code"].as_str().unwrap())
        .collect();
    assert_eq!(
        codes,
        ["model.missing"],
        "only the model file is not there: {checked}"
    );
}

/// Every node type the catalog has describes itself with an op the server reads.
#[tokio::test(flavor = "multi_thread")]
async fn every_add_node_op_is_taken() {
    let mut agent = Agent::connect("catalog").await;
    agent.ok("open_graph", json!({"new_title": "all"})).await;
    let all = agent.ok("search_nodes", json!({"query": ""})).await;
    let all = all.as_array().unwrap();
    assert!(all.len() > 300, "{} types", all.len());
    let mut refused = Vec::new();
    for hit in all {
        let spec = agent
            .ok("describe_node", json!({"type": hit["type"]}))
            .await;
        let (error, why) = agent
            .call("edit_graph", json!({"ops": [spec["add_node"]]}))
            .await;
        if error {
            refused.push(format!("{}: {why:?}", hit["type"]));
            continue;
        }
        // Two plugins may have a node of the same name, and so suggest the same id.
        let gone = json!([{"op": "remove_nodes", "ids": [spec["add_node"]["id"]]}]);
        agent.ok("edit_graph", json!({"ops": gone})).await;
    }
    assert!(refused.is_empty(), "{refused:#?}");
}

/// The node type is `type` in what every tool takes and gives; `ty` is still read.
#[tokio::test(flavor = "multi_thread")]
async fn the_node_type_is_called_type_everywhere() {
    let mut agent = Agent::connect("type").await;
    let mut found = Vec::new();
    let tools = agent.tools().await;
    for t in &tools {
        let name = t["name"].as_str().unwrap();
        ty_keys(&t["inputSchema"], name, &mut found);
        let words = t["description"].as_str().unwrap();
        let old = words.split(|c: char| !c.is_alphanumeric() && c != '_');
        assert!(old.into_iter().all(|w| w != "ty"), "{name}: {words}");
    }
    let out = agent.dir.join("bundle.zip");
    let saved = agent.dir.join("text.graft");
    // A graph of Rust nodes runs without a Python environment.
    let ops = json!([
        {"op": "add_node", "scope": "root", "id": "words", "ty": "graft.std@1.0/String", "inputs": {"value": {"value": "hello"}}},
        {"op": "add_node", "id": "show", "type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "words:value"}}},
        {"op": "expose_input", "input": {"name": "text", "type": "String", "bind": ["words:value"]}}
    ]);
    let calls: Vec<(&str, Value)> = vec![
        ("open_graph", json!({"new_title": "words"})),
        ("edit_graph", json!({"ops": ops})),
        (
            "tidy_workflow",
            json!({"layout": {}, "name": "words tidied"}),
        ),
        ("search_nodes", json!({"query": "sampler"})),
        ("search_nodes", json!({"produces": "Image", "limit": 5})),
        ("describe_node", json!({"type": "Sampler"})),
        ("describe_node", json!({"ty": "Sampler"})),
        ("describe_node", json!({"type": "FaceDetailer"})),
        ("describe_node", json!({"type": "NoSuchNode"})),
        (
            "edit_graph",
            json!({"ops": [{"op": "add_node", "type": "graft.core@1.0/NoSuchNode"}]}),
        ),
        (
            "edit_graph",
            json!({"ops": [{"op": "connect", "from": "words:value", "to": "show:nothing"}]}),
        ),
        ("list_templates", json!({})),
        ("list_templates", json!({"query": "upscale", "limit": 3})),
        ("open_template", json!({"name": "NoSuchTemplate"})),
        ("list_documents", json!({})),
        ("get_graph", json!({"include_layout": true})),
        ("set_selection", json!({"op": "all", "items": "root"})),
        ("validate_graph", json!({})),
        ("save_graph", json!({"path": saved})),
        ("validate_graph", json!({"path": saved})),
        (
            "validate_graph",
            json!({"path": agent.dir.join("no/such.graft")}),
        ),
        ("run", json!({"path": saved})),
        ("run", json!({"inputs": {"text": "a fox"}, "wait": true})),
        ("export_workflow", json!({"path": out})),
        ("list_plugins", json!({})),
        ("reload_plugins", json!({"regenerate": false})),
        ("plugin_versions", json!({"source": "file:///no/such/repo"})),
        (
            "plugin_capabilities",
            json!({"source": "file:///no/such/repo"}),
        ),
        ("plugin_gc", json!({})),
        ("check_plugins", json!({})),
        ("install_plugin", json!({"source": "file:///no/such/repo"})),
        ("sync_plugins", json!({})),
        // Nobody is there to say yes; tests/assets.rs has the answers.
        ("list_assets", json!({"query": "nothing"})),
        ("edit_asset", json!({"do": "make", "name": "NoSuch"})),
        ("list_models", json!({})),
        ("list_models", json!({"kind": "lora", "limit": 1})),
        (
            "import_model",
            json!({"path": "/no/such.safetensors", "kind": "lora"}),
        ),
        ("list_variables", json!({})),
        ("list_outputs", json!({"mark": "unmarked", "limit": 5})),
        ("mark_outputs", json!({"paths": [], "mark": "keep"})),
        (
            "mark_outputs",
            json!({"paths": ["/no/such.png"], "mark": "reject"}),
        ),
        ("list_declared_models", json!({})),
        (
            "list_declared_models",
            json!({"kind": "vae", "missing": true, "limit": 2}),
        ),
        ("list_model_cards", json!({"section": "speech"})),
        ("view_workflow", json!({"max_side": 512})),
        ("installed_models", json!({"unused_days": 30})),
        (
            "installed_models",
            json!({"trash": ["nothing.safetensors"]}),
        ),
        ("installed_models", json!({"restore": "nothing"})),
        ("download_models", json!({"plugin": "no.such"})),
        ("prepare_workflow", json!({})),
        ("prepare_workflow", json!({"start": true, "wait": true})),
        ("prepare_workflow", json!({"id": "no.such"})),
        ("list_downloads", json!({})),
        ("view_result", json!({"of": ["/no/such.png"]})),
        ("memory", json!({})),
        ("memory", json!({"free": ["no.such"]})),
        ("prepare_workflow", json!({"skip": ["no.such"]})),
        ("set_active_document", json!({})),
    ];
    let schemas = graft_mcp::results::schemas();
    let mut wrong = Vec::new();
    let mut declared = |tool: &str, error: bool, blocks: &[Value]| {
        // A refusal is a sentence, then the error as JSON.
        let (name, answer) = match (error, blocks) {
            (true, [_, details, ..]) => ("error", details),
            (false, [answer, ..]) => (tool, answer),
            _ => return,
        };
        let schema = &schemas[name];
        assert_eq!(answer.is_array(), schema["type"] == "array", "{tool}");
        undeclared(answer, schema, &schema["$defs"], tool, &mut wrong);
    };
    let mut called: Vec<String> = Vec::new();
    let mut job = None;
    for (tool, args) in calls {
        let (error, blocks) = agent.call(tool, args.clone()).await;
        the_same_twice(&tools, tool, error, &blocks, agent.structured.take());
        let expect_error = args.to_string().contains("o/such")
            || args.to_string().contains("NoSuch")
            || args.to_string().contains("nothing")
            || args.to_string().contains("no.such");
        assert_eq!(error, expect_error, "{tool} {args}: {blocks:?}");
        for b in &blocks {
            ty_keys(b, tool, &mut found);
        }
        declared(tool, error, &blocks);
        match tool {
            "search_nodes" => {
                let hits = blocks[0].as_array().unwrap();
                assert!(hits.iter().all(|h| h["type"].is_string()));
            }
            "describe_node" if !error => {
                assert!(blocks[0]["type"].is_string() && blocks[0]["add_node"]["type"].is_string());
                let ports = blocks[0]["inputs"].as_array().unwrap();
                assert!(ports.iter().all(|p| p["type"].is_string()));
            }
            "run" => job = Some(blocks[0]["job_ids"][0].clone()),
            _ => {}
        }
        called.push(tool.to_owned());
    }
    let job = job.unwrap();
    for tool in ["job_status", "get_outputs", "cancel_job"] {
        let (error, blocks) = agent.call(tool, json!({"job_id": job})).await;
        the_same_twice(&tools, tool, error, &blocks, agent.structured.take());
        declared(tool, error, &blocks);
        for b in &blocks {
            ty_keys(b, tool, &mut found);
        }
        if tool == "get_outputs" {
            assert_eq!(blocks[0]["outputs"][0]["text"], "a fox", "{blocks:?}");
        }
        called.push(tool.to_owned());
    }
    let brief = json!({"job_id": job, "brief": true});
    let brief = agent.ok("job_status", brief).await;
    let twice = agent.structured.take();
    the_same_twice(
        &tools,
        "job_status",
        false,
        std::slice::from_ref(&brief),
        twice,
    );
    declared("job_status brief", false, std::slice::from_ref(&brief));
    assert_eq!(brief["status"], "succeeded");
    assert!(brief.get("nodes").is_none() && brief["outputs"][0]["path"].is_string());
    let (error, blocks) = agent.call("queue", json!({})).await;
    declared("queue", error, &blocks);
    assert_eq!(blocks[0], json!({"running": 0, "waiting": 0}));
    called.push("queue".into());
    agent.ok("close_document", json!({})).await;
    called.push("close_document".into());
    let (error, blocks) = agent
        .call("open_template", json!({"name": "sdxl-basic"}))
        .await;
    declared("open_template", error, &blocks);
    called.push("open_template".into());
    let missed: Vec<&Value> = (tools.iter().map(|t| &t["name"]))
        .filter(|n| !called.iter().any(|c| *n == c))
        .collect();
    assert!(missed.is_empty(), "not called: {missed:?}");
    assert!(found.is_empty(), "{found:#?}");
    assert!(wrong.is_empty(), "{wrong:#?}");
    // A form that an argument asks for has a line of its own.
    let of_tools = (schemas.keys()).filter(|k| **k != "error" && !k.contains(' '));
    assert!(of_tools.clone().all(|k| called.iter().any(|c| c == k)));
    assert_eq!(of_tools.count(), tools.len());
}

/// A size input takes any size the node takes, through `run` and through the recipe's own tool: what is
/// then missing is the model, not the size (`graft-compile/tests/sizes.rs` has what is sampled).
#[tokio::test(flavor = "multi_thread")]
async fn a_size_input_takes_any_size() {
    let mut agent = Agent::connect("size").await;
    let template = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/templates/flux-dev.graft"
    );
    agent.ok("open_graph", json!({"path": template})).await;
    let graph = agent.ok("get_graph", json!({})).await;
    let mut meta = graph["graph"]["meta"].clone();
    meta["recipe"] = json!({"slug": "flux", "description": "A picture", "publish": true});
    agent
        .ok(
            "edit_graph",
            json!({"ops": [{"op": "set_meta", "meta": meta}]}),
        )
        .await;
    let tools = agent.tools().await;
    let recipe = tools.iter().find(|t| t["name"] == "recipe_flux").unwrap();
    let mut found = Vec::new();
    ty_keys(recipe, "recipe_flux", &mut found);
    assert!(found.is_empty(), "{found:?}");
    let size = &recipe["inputSchema"]["properties"]["size"];
    assert!(size["enum"].is_null(), "{size}");
    let shown: Vec<&str> = (size["examples"].as_array().unwrap().iter())
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        shown.contains(&"1920x1080") && shown.contains(&"1080x1920"),
        "{shown:?}"
    );
    for (size, wrong) in [
        ("1920x1080", false),
        ("1000x600", false),
        ("99999x64", true),
        ("big", true),
    ] {
        for (tool, args) in [
            ("run", json!({"inputs": {"size": size}, "wait": true})),
            ("recipe_flux", json!({"size": size})),
        ] {
            let (error, blocks) = agent.call(tool, args).await;
            assert!(error, "there is no model here: {blocks:?}");
            blocks.iter().for_each(|b| ty_keys(b, tool, &mut found));
            let said = json!(blocks).to_string();
            assert_eq!(said.contains("input size"), wrong, "{tool} {size}: {said}");
            assert_eq!(
                said.contains("type.mismatch"),
                wrong,
                "{tool} {size}: {said}"
            );
            assert!(said.contains("model.missing"), "{tool} {size}: {said}");
        }
    }
    assert!(found.is_empty(), "{found:?}");
}

/// The dry answer lists everything once and changes nothing; without the app nobody can say yes to a download.
#[tokio::test(flavor = "multi_thread")]
async fn what_a_workflow_needs_is_said_before_anything_is_downloaded() {
    let mut agent = Agent::connect("prepare").await;
    agent
        .ok("open_template", json!({"name": "h3-text-to-video"}))
        .await;
    let before = agent.ok("get_graph", json!({})).await["revision"].clone();
    let answer = agent.ok("prepare_workflow", json!({})).await;
    assert!(answer["preparation"].is_null(), "{answer}");
    let plan = &answer["plan"];
    let rows = plan["downloads"].as_array().unwrap();
    assert!(rows.len() >= 3 && plan["ready"] == false, "{plan}");
    for row in rows {
        assert!(row["bytes"].as_u64().unwrap() > 0, "{row}");
        let said = |k: &str| row[k].as_str().is_some_and(|s| !s.is_empty());
        assert!(said("source") && said("title"), "{row}");
        assert!(row["license"]["name"].is_string(), "{row}");
    }
    let chosen = |plan: &Value| plan["download_bytes"].as_u64().unwrap();
    let first = json!({"skip": [rows[0]["model"]]});
    let less = agent.ok("prepare_workflow", first).await;
    assert!(chosen(&less["plan"]) < chosen(plan), "{less}");

    let (error, said) = agent.call("prepare_workflow", json!({"start": true})).await;
    let said = json!(said).to_string();
    assert!(error && said.contains("Preferences"), "{said}");
    let after = agent.ok("get_graph", json!({})).await["revision"].clone();
    assert_eq!(before, after);
    for wrong in [
        json!({"action": "pause"}),
        json!({"id": "p_1", "start": true}),
    ] {
        let (error, said) = agent.call("prepare_workflow", wrong).await;
        assert!(error && json!(said).to_string().contains("id"), "{said:?}");
    }
}

/// The library in the few words a choice needs: one section, first choices first, and each can be opened.
#[tokio::test(flavor = "multi_thread")]
async fn the_model_library_can_be_asked_by_section() {
    let mut agent = Agent::connect("cards").await;
    let cards = agent
        .ok("list_model_cards", json!({"section": "pictures"}))
        .await;
    let cards = cards.as_array().expect("a list");
    assert!(cards.len() > 5, "{}", cards.len());
    assert!(
        cards
            .iter()
            .all(|c| c["section"] == "pictures" && c["summary"] != "")
    );
    let picks: Vec<bool> = cards.iter().map(|c| c["pick"] == true).collect();
    assert!(picks[0] && picks.is_sorted_by_key(|p| !p));
    let first = json!({"name": cards[0]["template"]});
    agent.ok("open_template", first).await;
}

/// Every MCP client loads the tool list into its context.
#[tokio::test(flavor = "multi_thread")]
async fn the_tool_list_stays_short() {
    let mut agent = Agent::connect("short").await;
    let tools = agent.tools().await;
    let size = |t: &Value| t.to_string().len();
    let total: usize = tools.iter().map(size).sum();
    let edit = tools.iter().find(|t| t["name"] == "edit_graph").unwrap();
    println!(
        "{} tools, {total} bytes, edit_graph {}",
        tools.len(),
        size(edit)
    );
    assert!(total < 37_500, "{total} bytes");
    // What is left out of the schema is left out whole: every definition it names is there.
    let text = edit["inputSchema"].to_string();
    for name in text
        .split("#/$defs/")
        .skip(1)
        .map(|s| s.split('"').next().unwrap())
    {
        assert!(edit["inputSchema"]["$defs"].get(name).is_some(), "{name}");
    }
}

/// An agent that learnt a node, an input and a choice under their old names still builds with them, and is shown the
/// current ones.
#[tokio::test(flavor = "multi_thread")]
async fn old_names_still_work() {
    let dir = std::env::temp_dir().join(format!("graft-agent-names-{}", std::process::id()));
    let plugin = dir.join("data/plugins/acme-names");
    let manifest = json!({"manifest_version": 1, "name": "acme.names", "version": "0.1.0", "title": "Names", "license": "", "sdk": ">=0.1",
        "manifest_hash": "", "nodes": [{
            "id": "SortClips", "version": "1.1", "title": "Sort clips", "category": "demo", "aliases": ["OrderClips"],
            "inputs": [{"name": "order", "ty": "String", "default": "score", "aliases": ["by"],
                        "constraints": {"choices": ["score", "left_right"], "choice_aliases": {"left_to_right": "left_right"}}}],
            "outputs": [{"name": "text", "ty": "String", "aliases": ["clips"]}],
            "implementations": [{"worker": "python", "entry": "acme.nodes:sort"}]}]});
    let mut agent = Agent::connect_with("names", || {
        std::fs::create_dir_all(&plugin).unwrap();
        std::fs::write(plugin.join("graft-plugin.json"), manifest.to_string()).unwrap();
    })
    .await;
    agent.ok("open_graph", json!({"new_title": "names"})).await;
    for ty in ["OrderClips", "acme.names@1.0/OrderClips"] {
        let spec = agent.ok("describe_node", json!({"type": ty})).await;
        assert_eq!(spec["type"], "acme.names@1.1/SortClips", "{ty}");
        assert_eq!(spec["add_node"]["type"], spec["type"]);
    }
    let found = agent
        .ok("search_nodes", json!({"query": "orderclips"}))
        .await;
    assert_eq!(found[0]["type"], "acme.names@1.1/SortClips");
    let ops = json!([
        {"op": "add_node", "id": "one", "type": "acme.names@1.0/OrderClips", "inputs": {"by": {"value": "left_to_right"}}},
        {"op": "add_node", "id": "two", "type": "acme.names@1.1/SortClips"},
        {"op": "connect", "from": "one:clips", "to": "two:by"}
    ]);
    agent.ok("edit_graph", json!({"ops": ops})).await;
    let graph = agent.ok("get_graph", json!({})).await;
    let text = graph.to_string();
    assert!(
        text.contains("left_right") && text.contains("one:text"),
        "{text}"
    );
    for old in ["OrderClips", "\"by\"", "left_to_right", "one:clips"] {
        assert!(!text.contains(old), "{old} in {text}");
    }
}

/// A template of 23 nodes laid out in three named stages and its tab renamed, by an agent with
/// nothing but the tool list to go by. Only the arrangement changes; a saved workflow's file is renamed only after the
/// user's yes (headless and not allowed: refused, the file stays).
#[tokio::test(flavor = "multi_thread")]
async fn a_client_tidies_a_template_into_three_named_stages() {
    let mut agent = Agent::connect_set(
        "tidy",
        || {},
        |c| {
            c.approvals.agent_actions = graft_core::ApprovalMode::Ask;
        },
    )
    .await;
    agent
        .ok("open_template", json!({"name": "h3-regenerate-2k"}))
        .await;
    let before = agent.ok("get_graph", json!({"include_layout": true})).await;
    let nodes = before["graph"]["nodes"].as_object().unwrap().clone();
    assert_eq!(nodes.len(), 23);
    let stage = |name: &str, ids: &[&str]| json!({"name": name, "nodes": ids});
    let stages = json!([
        stage(
            "First pass",
            &[
                "n_model", "n_te", "n_seed", "n_latent", "n_pos", "n_lora", "n_keep", "n_shift",
                "n_sample"
            ]
        ),
        stage(
            "Upscale",
            &[
                "n_vae", "n_split1", "n_clip1", "n_up", "n_upclip", "n_encode", "n_join"
            ]
        ),
        stage(
            "Refine and save",
            &[
                "n_avae",
                "n_refine",
                "n_split",
                "n_decode",
                "n_adecode",
                "n_clip",
                "n_save"
            ]
        ),
    ]);
    let tidied = agent
        .ok(
            "tidy_workflow",
            json!({"layout": {"stages": stages}, "name": "Regenerate tidied"}),
        )
        .await;
    let laid = tidied["stages"].as_array().unwrap();
    let names: Vec<&str> = laid.iter().map(|s| s["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["First pass", "Upscale", "Refine and save"]);
    assert_eq!(
        laid.iter()
            .map(|s| s["nodes"].as_array().unwrap().len())
            .sum::<usize>(),
        23
    );
    assert_eq!(
        tidied["title"], "Regenerate tidied",
        "no file: the tab's name is the title"
    );
    let after = agent.ok("get_graph", json!({"include_layout": true})).await;
    let graph = &after["graph"];
    assert_eq!(
        graph["nodes"].as_object().unwrap(),
        &nodes,
        "links, inputs, modes and titles stay"
    );
    assert_eq!(graph["interface"], before["graph"]["interface"]);
    let root = &graph["layout"]["root"];
    let frames = root["frames"].as_object().unwrap();
    let titles: Vec<&str> = laid
        .iter()
        .map(|s| {
            frames[s["frame"].as_str().unwrap()]["title"]
                .as_str()
                .unwrap()
        })
        .collect();
    assert_eq!(titles, names);
    // By default the stages stand side by side, left to right; inside each, every link runs left to right.
    let rects = |root: &Value| -> Vec<[f64; 4]> {
        laid.iter()
            .map(|s| {
                let r = &root["frames"][s["frame"].as_str().unwrap()]["rect"];
                [0, 1, 2, 3].map(|k| r[k].as_f64().unwrap())
            })
            .collect()
    };
    for pair in rects(root).windows(2) {
        let (a, b) = (pair[0], pair[1]);
        assert!(
            a[0] + a[2] < b[0],
            "the next stage right of the one before: {a:?} {b:?}"
        );
        assert_eq!(a[1], b[1], "the stages start at one top");
    }
    let pos = |id: &str, k: usize| root["nodes"][id]["pos"][k].as_f64().unwrap();
    let ids = |s: &Value| -> Vec<String> {
        s["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().unwrap().to_owned())
            .collect()
    };
    let mut inside = 0;
    for s in laid {
        let ids = ids(s);
        for to in &ids {
            let inputs = graph["nodes"][to]["inputs"].as_object().unwrap();
            for input in inputs.values() {
                let Some(from) = input["from"].as_str().and_then(|f| f.split(':').next()) else {
                    continue;
                };
                if ids.iter().any(|n| n == from) {
                    inside += 1;
                    assert!(
                        pos(from, 0) < pos(to, 0),
                        "{from} -> {to} runs right to left"
                    );
                }
            }
        }
    }
    assert!(inside > 10, "only {inside} links inside the stages");
    assert_eq!(graph["meta"]["title"], "Regenerate tidied");
    // Asked for rows, the stages stand top to bottom, each frame moved with its stage.
    agent
        .ok(
            "tidy_workflow",
            json!({"layout": {"stages": stages, "stages_as": "rows"}}),
        )
        .await;
    let rows = agent.ok("get_graph", json!({"include_layout": true})).await;
    for pair in rects(&rows["graph"]["layout"]["root"]).windows(2) {
        let (a, b) = (pair[0], pair[1]);
        assert!(
            a[1] + a[3] < b[1],
            "the next stage below the one before: {a:?} {b:?}"
        );
        assert_eq!(a[0], b[0], "the stages start at one edge");
    }

    // A saved workflow: its file is renamed only with the user's yes. Headless, nobody can say it.
    let saved = agent.dir.join("mine.graft");
    agent.ok("save_graph", json!({"path": saved})).await;
    let refused = agent.ok("tidy_workflow", json!({"name": "Yours"})).await;
    assert!(
        refused["not_renamed"]
            .as_str()
            .unwrap()
            .contains("not approved"),
        "{refused}"
    );
    assert!(saved.is_file() && !agent.dir.join("Yours.graft").exists());
    let (error, said) = agent.call("tidy_workflow", json!({"name": "a/b"})).await;
    assert!(
        error && said[0].as_str().unwrap().contains("cannot hold"),
        "{said:?}"
    );
    let (error, said) = agent.call("tidy_workflow", json!({})).await;
    assert!(
        error && said[0].as_str().unwrap().starts_with("nothing to tidy"),
        "{said:?}"
    );
}

/// With agent actions allowed in Preferences, the rename goes through as the tab's does: the file moves in its folder.
#[tokio::test(flavor = "multi_thread")]
async fn an_allowed_rename_moves_the_file_in_its_folder() {
    let mut agent = Agent::connect_set(
        "tidy-allowed",
        || {},
        |c| {
            c.approvals.agent_actions = graft_core::ApprovalMode::Allow;
        },
    )
    .await;
    agent
        .ok("open_template", json!({"name": "h3-regenerate-2k"}))
        .await;
    let saved = agent.dir.join("mine.graft");
    agent.ok("save_graph", json!({"path": saved})).await;
    let done = agent
        .ok("tidy_workflow", json!({"layout": {}, "name": "Yours"}))
        .await;
    let renamed = agent.dir.join("Yours.graft");
    let got = std::path::PathBuf::from(done["renamed"].as_str().unwrap());
    assert_eq!(got.file_name().unwrap(), "Yours.graft");
    assert!(renamed.is_file() && !saved.exists());
    let docs = agent.ok("list_documents", json!({})).await;
    assert!(
        docs[0]["path"].as_str().unwrap().ends_with("Yours.graft"),
        "{docs}"
    );
    assert!(
        done["moved"].as_u64().unwrap() > 0,
        "the layout too, from the links"
    );
}

/// A save or an export of an agent replaces what this workflow wrote and nothing else.
#[tokio::test(flavor = "multi_thread")]
async fn a_save_and_an_export_leave_the_files_of_others_alone() {
    let mut agent = Agent::connect("replace").await;
    let dir = agent.dir.clone();
    let node = json!({"op": "add_node", "id": "show", "type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": "a"}}});
    // Another workflow, saved and exported.
    agent.ok("open_graph", json!({"new_title": "other"})).await;
    agent.ok("edit_graph", json!({"ops": [node]})).await;
    agent
        .ok("save_graph", json!({"path": dir.join("other.graft")}))
        .await;
    agent
        .ok("export_workflow", json!({"path": dir.join("other.zip")}))
        .await;
    std::fs::write(dir.join("notes.txt"), "my own notes").unwrap();
    std::fs::write(dir.join("photos.zip"), "no bundle of ours").unwrap();
    std::fs::write(dir.join("broken.graft"), "{").unwrap();

    agent.ok("open_graph", json!({"new_title": "mine"})).await;
    agent.ok("edit_graph", json!({"ops": [node]})).await;
    for (tool, name) in [
        ("save_graph", "notes.txt"),
        ("save_graph", "other.graft"),
        ("save_graph", "other.graft.json"),
        ("save_graph", "broken.graft"),
        ("save_graph", "other.zip"),
        ("export_workflow", "other.zip"),
        ("export_workflow", "photos.zip"),
        ("export_workflow", "notes.txt"),
    ] {
        // The old ending is saved under the new one.
        let there = dir.join(name.trim_end_matches(".json"));
        let before = std::fs::read(&there).unwrap();
        let (error, said) = agent.call(tool, json!({"path": dir.join(name)})).await;
        assert!(error, "{tool} {name}: {said:?}");
        assert!(
            json!(said).to_string().contains("take another name"),
            "{tool} {name}: {said:?}"
        );
        assert_eq!(std::fs::read(&there).unwrap(), before, "{tool} {name}");
    }

    // Its own, again and again, also by another name of its own and after it was opened anew.
    let (file, copy, zip) = (
        dir.join("mine.graft"),
        dir.join("copy.graft"),
        dir.join("mine.zip"),
    );
    for n in 0..2 {
        for path in [&file, &copy] {
            agent.ok("save_graph", json!({"path": path})).await;
        }
        let op = json!({"op": "set_input", "to": "show:text", "value": format!("text {n}")});
        agent.ok("edit_graph", json!({"ops": [op]})).await;
        agent.ok("save_graph", json!({})).await;
        agent.ok("export_workflow", json!({"path": zip})).await;
    }
    agent.ok("close_document", json!({})).await;
    agent.ok("open_graph", json!({"path": file})).await;
    agent.ok("save_graph", json!({"path": copy})).await;
    agent.ok("export_workflow", json!({"path": zip})).await;
    let partial = |e: std::io::Result<std::fs::DirEntry>| {
        e.unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with("partial")
    };
    assert!(!std::fs::read_dir(&dir).unwrap().any(partial));
}
