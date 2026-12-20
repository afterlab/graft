//! What a sample plugin's settings do to a plan. Outputs that follow a setting: the plan asks the worker for those the node
//! gives, and a link from another one is an error that names the setting. A sampler that a plugin adds to the Sampler's list.

#[allow(dead_code)]
#[path = "../examples/support/mod.rs"]
mod support;

use graft_compile::*;
use graft_graph::GraphDoc;
use graft_registry::NodeRegistry;
use graft_std::{BankSource, StdFolder};
use serde_json::{Value, json};
use std::path::PathBuf;
use support::{Models, Specs};

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn specs() -> Specs {
    let builtin = vec![graft_std::std_manifest(), graft_std::flow_manifest()];
    let roots = [repo("python/plugins"), repo("examples/plugins")];
    Specs {
        registry: NodeRegistry::load(builtin, &roots).expect("plugin roots are readable"),
    }
}

/// The codes and messages of the errors, or the outputs the plan asks of `path`.
fn asked(nodes: Value, subgraphs: Value, path: &str) -> Result<Vec<String>, String> {
    let specs = specs();
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes, "subgraphs": subgraphs});
    let doc = GraphDoc::load(&doc.to_string()).expect("a document");
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: Default::default(),
        set: Default::default(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &Models,
        files: &InputDir::new(repo("examples")),
        folder: &StdFolder::new(BankSource::new(vec![]).with_document(&doc.banks)),
        impl_hashes: &specs.impl_hashes(),
        environments: &specs.environments(),
    };
    let plan = compile(&doc, &specs, &opts).map_err(|d| {
        let errors =
            d.0.iter()
                .filter(|d| d.severity == graft_graph::Severity::Error);
        let lines: Vec<String> = errors
            .map(|d| format!("{}: {}", d.code, d.message))
            .collect();
        lines.join("; ")
    })?;
    let node = plan
        .nodes
        .iter()
        .find(|n| n.path.0 == path)
        .expect("the node is in the plan");
    Ok(node.output_types.keys().map(ToString::to_string).collect())
}

fn graph(keep: Value, reads: &str) -> Value {
    json!({
        "n_load": {"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": "input/fox.jpg"}}}},
        "n_split": {"type": "example.image@1.0/SplitTones", "inputs": {"image": {"from": "n_load:image"}, "keep": keep}},
        "n_save": {"type": "graft.core@1.0/SaveImage", "inputs": {"images": {"from": format!("n_split:{reads}")}}}
    })
}

#[test]
fn the_plan_asks_for_the_outputs_of_the_setting() {
    let of = |keep: Value, reads: &str| asked(graph(keep, reads), json!({}), "n_split");
    assert_eq!(
        of(json!({"value": "both"}), "shadows").unwrap(),
        ["highlights", "shadows"]
    );
    assert_eq!(
        of(json!({"value": "shadows"}), "shadows").unwrap(),
        ["shadows"]
    );
    let mut default = graph(json!({"value": "both"}), "highlights");
    default["n_split"]["inputs"]
        .as_object_mut()
        .unwrap()
        .remove("keep");
    assert_eq!(
        asked(default, json!({}), "n_split").unwrap(),
        ["highlights", "shadows"]
    );
    assert_eq!(
        of(json!({"value": "highlights"}), "shadows").unwrap_err(),
        "output.hidden: images is linked from shadows of n_split, which is there only when keep is both or shadows"
    );
}

/// The setting over a link: every output stands, and the worker finds out. Over a subgraph's socket the compiler knows it.
#[test]
fn a_linked_setting_keeps_every_output_unless_its_value_is_known() {
    let mut linked = graph(json!({"from": "n_text:timecode"}), "shadows");
    linked["n_text"] = json!({"type": "graft.media@1.0/Timecode", "inputs": {}});
    assert_eq!(
        asked(linked, json!({}), "n_split").unwrap(),
        ["highlights", "shadows"]
    );

    let call = |keep: &str| {
        json!({
            "n_load": {"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": "input/fox.jpg"}}}},
            "n_call": {"type": "@sub/sg_tones", "inputs": {"image": {"from": "n_load:image"}, "keep": {"value": keep}}},
            "n_save": {"type": "graft.core@1.0/SaveImage", "inputs": {"images": {"from": "n_call:dark"}}}
        })
    };
    let tones = json!({"sg_tones": {
        "title": "Tones",
        "inputs": [{"name": "image", "type": "Image"}, {"name": "keep", "type": "String"}],
        "outputs": [{"name": "dark", "type": "Image", "from": "n_split:shadows"}],
        "nodes": {"n_split": {"type": "example.image@1.0/SplitTones",
                              "inputs": {"image": {"from": "$in:image"}, "keep": {"from": "$in:keep"}}}}
    }});
    assert_eq!(
        asked(call("shadows"), tones.clone(), "n_call/n_split").unwrap(),
        ["shadows"]
    );
    let why = asked(call("highlights"), tones, "n_call/n_split").unwrap_err();
    assert!(
        why.contains("shadows of n_call/n_split, which is there only when keep is both or shadows"),
        "{why}"
    );
}

/// A text to image graph whose Sampler has this sampler: its cache key with these hashes of the plugins.
fn sampler_key(sampler: Value, change: &str) -> Result<String, String> {
    let specs = specs();
    let text = std::fs::read_to_string(repo("assets/templates/sdxl-text-to-image.graft"))
        .expect("a template");
    let mut doc: Value = serde_json::from_str(&text).expect("JSON");
    let nodes = doc["nodes"].as_object_mut().expect("nodes");
    nodes.insert(
        "n_text".into(),
        json!({"type": "graft.media@1.0/Timecode", "inputs": {}}),
    );
    let is_sampler = |n: &Value| n["type"].as_str().is_some_and(|t| t.ends_with("/Sampler"));
    let (id, node) = nodes
        .iter_mut()
        .find(|(_, n)| is_sampler(n))
        .expect("a Sampler");
    let id = id.clone();
    node["inputs"]["sampler"] = sampler;
    node["inputs"]["seed"] = json!({"value": {"mode": "fixed", "value": 1}});
    let doc = GraphDoc::load(&doc.to_string()).expect("a document");
    let mut hashes = specs.impl_hashes();
    for (plugin, hash) in &mut hashes {
        if plugin.as_str() == change {
            hash.push('x');
        }
    }
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: Default::default(),
        set: Default::default(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &Models,
        files: &InputDir::new(repo("examples")),
        folder: &StdFolder::new(BankSource::new(vec![]).with_document(&doc.banks)),
        impl_hashes: &hashes,
        environments: &specs.environments(),
    };
    let plan = compile(&doc, &specs, &opts).map_err(|d| {
        let errors =
            d.0.iter()
                .filter(|d| d.severity == graft_graph::Severity::Error);
        errors
            .map(|d| format!("{}: {}", d.code, d.message))
            .collect::<Vec<_>>()
            .join("; ")
    })?;
    let node = plan
        .nodes
        .iter()
        .find(|n| n.path.0 == id)
        .expect("the Sampler is in the plan");
    Ok(format!("{:?}", node.key.expect("a Sampler is cached")))
}

#[test]
fn a_sampler_of_a_plugin_is_part_of_the_cache_key() {
    let value = |s: &str| json!({"value": s});
    let toy = value("example.toy/midpoint");
    let key = |sampler: &Value, change: &str| sampler_key(sampler.clone(), change).unwrap();
    assert_ne!(key(&toy, ""), key(&toy, "example.toy"), "its code changed");
    assert_eq!(
        key(&toy, ""),
        key(&toy, "example.image"),
        "another plugin's did"
    );
    assert_eq!(
        key(&value("euler"), ""),
        key(&value("euler"), "example.toy"),
        "Graft's own sampler"
    );
    let linked = json!({"from": "n_text:timecode"});
    assert_ne!(
        key(&linked, ""),
        key(&linked, "example.toy"),
        "a link may bring it"
    );
    assert_eq!(
        sampler_key(value("gone.plugin/fast"), "").unwrap_err(),
        "input.choice: sampler: gone.plugin/fast comes from the plugin gone.plugin, which is not installed or is turned off"
    );
}
