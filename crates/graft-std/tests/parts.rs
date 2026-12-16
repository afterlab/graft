//! Nodes that take a list of parts, compiled and folded: empty parts are ignored or named in plain words,
//! numbering is from 0, and graphs whose parts start at 1 give what they gave before.

use graft_compile::*;
use graft_graph::{Diagnostics, GraphDoc};
use graft_registry::NodeRegistry;
use graft_std::*;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

struct NoModels;
impl ModelResolver for NoModels {
    fn resolve(&self, _: &ModelRef) -> Option<ResolvedModel> {
        None
    }
}

fn compile_doc(doc: Value) -> Result<Plan, Diagnostics> {
    let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let demo = std::fs::read_to_string(here.join("demo_manifest.json")).unwrap();
    let demo: PluginManifest = serde_json::from_str(&demo).unwrap();
    let registry = NodeRegistry::load(vec![std_manifest(), flow_manifest(), demo], &[]).unwrap();
    let hashes = registry
        .plugins()
        .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
        .collect();
    let doc: GraphDoc = serde_json::from_value(doc).unwrap();
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: BTreeMap::new(),
        set: Vec::new(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &NoModels,
        files: &InputDir::new(here),
        folder: &StdFolder::new(BankSource::new(Vec::new())),
        impl_hashes: &hashes,
        environments: &BTreeMap::new(),
    };
    compile(&doc, &registry, &opts)
}

/// What `out` of one std node with these inputs holds, or the first error.
fn run(ty: &str, out: &str, inputs: Value) -> Result<Value, String> {
    let doc = json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": {
        "n_node": {"type": format!("graft.std@1.0/{ty}"), "inputs": inputs},
        "n_show": {"type": "graft.demo@1.0/Show", "inputs": {"value": {"from": format!("n_node:{out}")}}},
    }});
    value_of(compile_doc(doc))
}

fn value_of(plan: Result<Plan, Diagnostics>) -> Result<Value, String> {
    let plan = plan.map_err(|d| {
        let worst = d.0.iter().max_by_key(|d| d.severity).unwrap();
        worst.message.clone()
    })?;
    let show = plan.nodes.iter().find(|n| n.path.0 == "n_show").unwrap();
    match &show.inputs[&PortName::new("value")] {
        PlanInput::Const(c) => Ok(serde_json::to_value(c).unwrap()),
        other => panic!("not folded: {other:?}"),
    }
}

fn v(x: impl Into<Value>) -> Value {
    json!({"value": x.into()})
}

#[test]
fn empty_parts_are_left_out() {
    let parts = json!({"parts.0": v("a"), "parts.1": v(Value::Null), "parts.2": v("c"), "parts.3": v(Value::Null), "separator": v("-")});
    assert_eq!(run("StringConcat", "text", parts).unwrap(), json!("a-c"));
    let parts = json!({"parts.0": v("a"), "parts.1": v(Value::Null), "parts.2": v("c")});
    assert_eq!(run("PathJoin", "path", parts).unwrap(), json!("a/c"));
    let values = json!({"values.0": v(true), "values.1": v(Value::Null), "values.2": v(false)});
    assert_eq!(run("And", "result", values.clone()).unwrap(), json!(false));
    assert_eq!(run("Or", "result", values).unwrap(), json!(true));
    // A value the template does not use may stay empty, one it uses may not.
    let values = json!({"template": v("{0}!"), "values.0": v("hi"), "values.1": v(Value::Null)});
    assert_eq!(run("StringTemplate", "text", values).unwrap(), json!("hi!"));
    let values = json!({"index": v(1), "values.0": v(Value::Null), "values.1": v("b")});
    assert_eq!(run("Switch", "value", values).unwrap(), json!("b"));
}

#[test]
fn a_part_that_is_needed_is_named() {
    let err = |ty, out, inputs| run(ty, out, inputs).unwrap_err();
    assert_eq!(
        err("StringConcat", "text", json!({"parts.0": v(Value::Null)})),
        "Part 0 is empty: String concat needs at least 1 part"
    );
    assert_eq!(
        err(
            "And",
            "result",
            json!({"values.0": v(true), "values.1": v(Value::Null)})
        ),
        "Value 1 is empty: And needs at least 2 values"
    );
    assert_eq!(
        err(
            "Switch",
            "value",
            json!({"index": v(2), "values.0": v("a"), "values.2": v(Value::Null)})
        ),
        "Switch: set to index 2, but Index 2 is empty"
    );
    assert_eq!(
        err(
            "StringTemplate",
            "text",
            json!({"template": v("{0} {1}"), "values.0": v("a"), "values.1": v(Value::Null)})
        ),
        "String template: the template uses {1}, but that value is empty"
    );
    let named = json!({"template": v("{subject}"), "names": v("style,subject"), "values.1": v(Value::Null)});
    assert_eq!(
        err("StringTemplate", "text", named),
        "String template: the template uses {subject}, but that value (number 1) is empty"
    );
}

#[test]
fn parts_saved_from_one_give_the_same_result() {
    let parts = json!({"parts.1": v("a"), "parts.2": v("b")});
    assert_eq!(run("StringConcat", "text", parts).unwrap(), json!("ab"));
    let values = json!({"template": v("{1} {2}"), "values.1": v("a"), "values.2": v("b")});
    assert_eq!(run("StringTemplate", "text", values).unwrap(), json!("a b"));
    let values = json!({"index": v(1), "values.1": v("a")});
    assert_eq!(run("Switch", "value", values).unwrap(), json!("a"));
    let values = json!({"values.1": v(true), "values.2": v(true)});
    assert_eq!(run("And", "result", values).unwrap(), json!(true));
}

/// A subgraph output nothing is wired to: no problem while nobody reads it, named when somebody does.
#[test]
fn an_unconnected_subgraph_output_is_named_when_it_is_read() {
    let doc = |port: &str| {
        json!({"format": "graft.graph", "version": 1, "id": "t",
            "nodes": {
                "n_call": {"type": "@sub/sg_one", "inputs": {}},
                "n_show": {"type": "graft.demo@1.0/Show", "inputs": {"value": {"from": format!("n_call:{port}")}}},
            },
            "subgraphs": {"sg_one": {"title": "One", "inputs": [], "outputs": [
                {"name": "full", "type": "String", "from": "n_in:text"},
                {"name": "hollow", "type": "String"},
            ], "nodes": {"n_in": {"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"value": "x"}}}}}},
        })
    };
    assert_eq!(value_of(compile_doc(doc("full"))).unwrap(), json!("x"));
    let d = compile_doc(doc("hollow")).unwrap_err();
    assert!(
        d.0.iter()
            .any(|d| d.message == "nothing is connected to the output hollow inside One"),
        "{d:?}"
    );
}

/// A number between the steps of a slider reaches the node as it was typed, here through a subgraph's input.
#[test]
fn a_number_between_steps_reaches_the_run() {
    let doc = json!({"format": "graft.graph", "version": 1, "id": "t",
        "nodes": {
            "n_mix": {"type": "@sub/sg_mix", "inputs": {"amount": {"value": 0.537}}},
            "n_show": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "n_mix:out"}}},
        },
        "subgraphs": {"sg_mix": {"title": "Mix",
            "inputs": [{"name": "amount", "type": "Float", "constraints": {"min": 0.0, "max": 1.0, "step": 0.01}}],
            "outputs": [{"name": "out", "type": "Float", "from": "n_add:float"}],
            "nodes": {"n_add": {"type": "graft.std@1.0/Math", "inputs": {"a": {"from": "$in:amount"}}}}}},
    });
    assert_eq!(value_of(compile_doc(doc)), Ok(json!(0.537)));
}
