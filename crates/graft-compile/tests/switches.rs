//! A switch and the branches it does not take: each fault is told at the node that has it, whatever else is wrong, and a
//! fault in a branch nothing takes stops no run. Every case stands at the root and inside a subgraph that is called twice.

#[allow(dead_code)]
#[path = "../examples/support/mod.rs"]
mod support;

use graft_compile::*;
use graft_graph::{Diagnostic, GraphDoc, Severity};
use graft_registry::NodeRegistry;
use graft_std::{BankSource, StdFolder};
use serde_json::{Map, Value, json};
use std::path::PathBuf;
use support::{Models, Specs};

fn repo(path: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    root.join(path)
}

fn specs() -> Specs {
    let builtin = vec![graft_std::std_manifest(), graft_std::flow_manifest()];
    Specs {
        registry: NodeRegistry::load(builtin, &[repo("python/plugins")]).unwrap(),
    }
}

/// Whether it runs, and every error and warning as "code node:port message".
fn compiled(specs: &Specs, nodes: Value, subgraphs: Value) -> (bool, Vec<String>) {
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes, "subgraphs": subgraphs});
    let doc = GraphDoc::load(&doc.to_string()).unwrap();
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: Default::default(),
        set: Default::default(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &Models,
        files: &InputDir::new(repo("examples")),
        folder: &StdFolder::new(BankSource::new(vec![])),
        impl_hashes: &specs.impl_hashes(),
        environments: &specs.environments(),
    };
    let (runs, found) = match compile(&doc, specs, &opts) {
        Ok(plan) => (true, plan.diagnostics),
        Err(found) => (false, found),
    };
    let line = |d: &Diagnostic| {
        let node = d.node.as_ref().map(ToString::to_string).unwrap_or_default();
        let port = d.port.as_ref().map(|p| format!(":{p}")).unwrap_or_default();
        let sign = if d.severity == Severity::Error {
            "error"
        } else {
            "warning"
        };
        format!("{sign} {} {node}{port} {}", d.code, d.message)
    };
    let told = found.0.iter().filter(|d| d.severity > Severity::Info);
    (runs, told.map(line).collect())
}

fn picture(file: &str) -> Value {
    json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": file}}}})
}

fn switch(index: Value, one: Value) -> Value {
    json!({"type": "graft.std@1.0/Switch", "inputs": {"index": index, "values.0": {"from": "n_zero:image"}, "values.1": one}})
}

fn show(from: &str) -> Value {
    json!({"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": from}}})
}

/// The same nodes at the root, and in a subgraph that is called twice.
fn both(nodes: Value, out: &str) -> [(&'static str, Value, Value); 2] {
    let mut root: Map<String, Value> = nodes.as_object().unwrap().clone();
    root.insert("n_show".into(), show(out));
    let call = json!({"type": "@sub/sg_part", "inputs": {}});
    let part = json!({"sg_part": {"title": "Part", "inputs": [], "nodes": nodes,
        "outputs": [{"name": "out", "type": "Image", "from": out}]}});
    let calls =
        json!({"n_a": call, "n_b": call, "n_show_a": show("n_a:out"), "n_show_b": show("n_b:out")});
    [("root", root.into(), json!({})), ("subgraph", calls, part)]
}

const FOX: &str = "input/fox.jpg";

#[test]
fn a_fault_is_told_where_it_is() {
    let specs = specs();
    let const_ = |v: i64| json!({"value": v});
    let from_one = json!({"from": "n_one:image"});
    let with_mode = |mode: &str| {
        let mut n = picture(FOX);
        n["mode"] = mode.into();
        n
    };
    let run_time = json!({"from": "n_info:batch"});
    let info =
        json!({"type": "graft.core@1.0/ImageInfo", "inputs": {"image": {"from": "n_zero:image"}}});
    let math =
        json!({"type": "graft.std@1.0/Math", "inputs": {"a": {"value": 0.5}, "b": {"value": 0.5}}});
    let empty = json!({"value": null});
    let gone = "input/not-there.png";

    // The nodes, whether it runs, and what each line that is told starts with and holds.
    type Case = (&'static str, Value, bool, Vec<(&'static str, &'static str)>);
    let cases: Vec<Case> = vec![
        (
            "index 1 is empty",
            json!({"n_zero": picture(FOX), "n_sw": switch(const_(1), empty.clone())}),
            false,
            vec![("error fold.failed n_sw", "but Index 1 is empty")],
        ),
        (
            "its source is muted",
            json!({"n_zero": picture(FOX), "n_one": with_mode("muted"), "n_sw": switch(const_(1), from_one.clone())}),
            false,
            vec![("error fold.failed n_sw", "Index 1 is empty (")],
        ),
        (
            "its source is bypassed and hands on nothing",
            json!({"n_zero": picture(FOX), "n_one": with_mode("bypass"), "n_sw": switch(const_(1), from_one.clone())}),
            false,
            vec![
                ("error type.mismatch n_one", "is bypassed but has no input"),
                (
                    "error fold.failed n_sw",
                    "n_one is bypassed and has no input that fits)",
                ),
            ],
        ),
        (
            "the index is worked out from constants",
            json!({"n_zero": picture(FOX), "n_math": math, "n_sw": switch(json!({"from": "n_math:int"}), empty.clone())}),
            false,
            vec![("error fold.failed n_sw", "but Index 1 is empty")],
        ),
        (
            "the broken branch is not taken",
            json!({"n_zero": picture(FOX), "n_one": picture(gone), "n_sw": switch(const_(0), from_one.clone())}),
            true,
            vec![("warning file.missing n_one:file", "n_sw takes values.0)")],
        ),
        (
            "nor one of a node that is not installed",
            json!({"n_zero": picture(FOX), "n_one": {"type": "graft.nobody@1.0/Nothing", "inputs": {}}, "n_sw": switch(const_(0), from_one.clone())}),
            true,
            vec![("warning node.unknown n_one", "n_sw takes values.0)")],
        ),
        (
            "nor one that is bypassed and hands on nothing",
            json!({"n_zero": picture(FOX), "n_one": with_mode("bypass"), "n_sw": switch(const_(0), from_one.clone())}),
            true,
            vec![("warning type.mismatch n_one", "n_sw takes values.0)")],
        ),
        (
            "the broken branch is taken",
            json!({"n_zero": picture(FOX), "n_one": picture(gone), "n_sw": switch(const_(1), from_one.clone())}),
            false,
            vec![("error file.missing n_one:file", "cannot be read")],
        ),
        (
            "something else is wrong too",
            json!({"n_zero": picture(gone), "n_sw": switch(const_(1), empty.clone()),
                "n_both": {"type": "graft.std@1.0/Switch", "inputs": {"index": {"value": 0}, "values.0": {"from": "n_zero:image"}, "values.1": {"from": "n_sw:value"}}}}),
            false,
            // What fails where nothing reads it needs no line.
            vec![("error file.missing n_zero:file", "cannot be read")],
        ),
        (
            "the run picks",
            json!({"n_zero": picture(FOX), "n_info": info, "n_sw": switch(run_time.clone(), empty.clone())}),
            true,
            vec![(
                "warning input.empty n_sw:values.1",
                "the run fails if index, which comes from",
            )],
        ),
        (
            "the run picks, and a branch is broken",
            json!({"n_zero": picture(FOX), "n_one": picture(gone), "n_info": info, "n_sw": switch(run_time, from_one)}),
            false,
            vec![("error file.missing n_one:file", "cannot be read")],
        ),
    ];
    for (name, nodes, runs, want) in cases {
        let out = if nodes.get("n_both").is_some() {
            "n_both:value"
        } else {
            "n_sw:value"
        };
        for (place, nodes, subgraphs) in both(nodes, out) {
            let (ran, told) = compiled(&specs, nodes, subgraphs);
            println!("{name} | {place} | runs: {ran} | {}", told.join(" ; "));
            assert_eq!(
                (ran, told.len()),
                (runs, want.len()),
                "{name}, {place}: {told:?}"
            );
            for (starts, holds) in &want {
                let found = told
                    .iter()
                    .any(|t| t.starts_with(*starts) && t.contains(*holds));
                assert!(found, "{name}, {place}: {starts} {holds} in {told:?}");
            }
        }
    }
}

/// Two faults that have nothing to do with each other are both told.
#[test]
fn a_switch_is_not_hidden_by_another_fault() {
    let specs = specs();
    let nodes = json!({"n_zero": picture(FOX), "n_sw": switch(json!({"value": 1}), json!({"value": null}))});
    for (place, mut nodes, subgraphs) in both(nodes, "n_sw:value") {
        nodes["n_other"] = picture("input/not-there.png");
        nodes["n_show_other"] = show("n_other:image");
        let (ran, told) = compiled(&specs, nodes, subgraphs);
        let codes: Vec<&str> = told.iter().map(|t| t.split(' ').nth(1).unwrap()).collect();
        assert_eq!(
            (ran, codes),
            (false, vec!["file.missing", "fold.failed"]),
            "{place}: {told:?}"
        );
    }
}

/// What fails only because of a fault that was told is not told as another one.
#[test]
fn one_fault_is_one_line() {
    let specs = specs();
    let nodes = json!({
        "n_math": {"type": "graft.std@1.0/Math", "inputs": {"op": {"value": "no such op"}, "a": {"value": 1}}},
        "n_zero": picture(FOX),
        "n_sw": switch(json!({"from": "n_math:int"}), json!({"value": null})),
        "n_show": show("n_sw:value")
    });
    let (ran, told) = compiled(&specs, nodes, json!({}));
    assert!(
        !ran && told.len() == 1 && told[0].starts_with("error input.choice n_math:op"),
        "{told:?}"
    );
}

#[test]
fn a_list_without_items_has_no_first_one() {
    let specs = specs();
    let nodes = json!({
        "n_item": {"type": "graft.std@1.0/ListIndex", "inputs": {"list": {"value": []}, "index": {"value": 0}}},
        "n_show": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "n_item:item"}}},
        "n_other": picture("input/not-there.png"), "n_show_other": show("n_other:image")
    });
    let (ran, told) = compiled(&specs, nodes, json!({}));
    println!("an empty list | runs: {ran} | {}", told.join(" ; "));
    assert!(
        !ran && told
            .iter()
            .any(|t| t.starts_with("error") && t.contains("n_item")),
        "{told:?}"
    );
}
