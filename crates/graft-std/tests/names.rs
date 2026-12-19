//! Old names reach a run from outside the document's nodes: `--set`, a recipe field, a subgraph's socket.

use graft_compile::*;
use graft_graph::GraphDoc;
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

/// `Order` was `Sort`, `order` was `by`, its choice `left_right` was `left_to_right` and its seed an `Int`.
fn compiled(doc: Value, inputs: &[(&str, Value)], set: &[(&str, Value)]) -> Plan {
    let manifest = json!({"manifest_version": 1, "name": "acme.demo", "version": "0.1.0", "title": "", "license": "",
        "sdk": "*", "manifest_hash": "", "nodes": [{
            "id": "Order", "version": "1.1", "title": "Order", "category": "demo", "aliases": ["Sort"], "output_node": true,
            "inputs": [{"name": "order", "ty": "String", "default": "score", "aliases": ["by"],
                        "constraints": {"choices": ["score", "left_right"], "choice_aliases": {"left_to_right": "left_right"}}},
                       {"name": "seed", "ty": "Seed", "default": 0}],
            "implementations": [{"worker": "rust", "entry": "order"}]}]});
    let manifest: PluginManifest = serde_json::from_value(manifest).unwrap();
    let registry = NodeRegistry::load(vec![std_manifest(), manifest], &[]).unwrap();
    let hashes = registry
        .plugins()
        .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
        .collect();
    let mut doc = doc;
    doc["format"] = json!("graft.graph");
    doc["version"] = json!(1);
    doc["id"] = json!("t");
    let doc: GraphDoc = serde_json::from_value(doc).unwrap();
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: inputs
            .iter()
            .map(|(n, v)| (PortName::new(*n), v.clone()))
            .collect(),
        set: set
            .iter()
            .map(|(to, v)| (to.parse().unwrap(), v.clone()))
            .collect(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &NoModels,
        files: &InputDir::new(std::env::temp_dir()),
        folder: &StdFolder::new(BankSource::new(Vec::new())),
        impl_hashes: &hashes,
        environments: &BTreeMap::new(),
    };
    let plan = compile(&doc, &registry, &opts).unwrap_or_else(|d| panic!("{:?}", d.0));
    let names = plan.diagnostics.0.iter().find(|d| d.code == "port.unknown");
    assert!(names.is_none(), "{names:?}");
    plan
}

fn constant(plan: &Plan, port: &str) -> Value {
    match &plan.nodes[0].inputs[&PortName::new(port)] {
        PlanInput::Const(c) => serde_json::to_value(c).unwrap(),
        other => panic!("not a constant: {other:?}"),
    }
}

fn order() -> Value {
    json!({"nodes": {"n_o": {"type": "acme.demo@1.0/Sort", "inputs": {}}},
           "interface": {"inputs": [{"name": "mode", "type": "String", "bind": ["n_o:by"],
                                     "constraints": {"choices": ["confidence", "left_to_right"]}},
                                    {"name": "seed", "type": "Seed", "bind": ["n_o:seed"]}]}})
}

#[test]
fn set_takes_old_names() {
    let plan = compiled(order(), &[], &[("n_o:by", json!("left_to_right"))]);
    assert_eq!(constant(&plan, "order"), "left_right");
    let plan = compiled(order(), &[], &[("n_o:order", json!("left_right"))]);
    assert_eq!(constant(&plan, "order"), "left_right");
}

/// The recipe's own list of choices is what its users know; the node gets the choice as it is called now.
#[test]
fn a_recipe_field_takes_the_choices_it_was_saved_with() {
    let plan = compiled(order(), &[("mode", json!("left_to_right"))], &[]);
    assert_eq!(constant(&plan, "order"), "left_right");
}

#[test]
fn a_choice_saved_on_a_subgraph_call_reaches_the_node_under_its_new_name() {
    let doc = json!({
        "nodes": {"n_call": {"type": "@sub/sg_one", "inputs": {"by": {"value": "left_to_right"}}}},
        "subgraphs": {"sg_one": {"title": "One", "outputs": [],
            "inputs": [{"name": "by", "type": "String", "constraints": {"choices": ["confidence", "left_to_right"]}}],
            "nodes": {"n_o": {"type": "acme.demo@1.0/Sort", "inputs": {"by": {"from": "$in:by"}}}}}}
    });
    assert_eq!(constant(&compiled(doc, &[], &[]), "order"), "left_right");
}

#[test]
fn a_bare_number_is_a_seed_to_the_last_digit() {
    let max = i64::MAX as u64;
    let seed = json!({"mode": "fixed", "value": max});
    let mut doc = order();
    doc["nodes"]["n_o"]["inputs"]["seed"] = json!({"value": max});
    assert_eq!(constant(&compiled(doc, &[], &[]), "seed"), seed);
    let plan = compiled(order(), &[("seed", json!(max))], &[]);
    assert_eq!(constant(&plan, "seed"), seed);
    let plan = compiled(order(), &[], &[("n_o:seed", json!(max))]);
    assert_eq!(constant(&plan, "seed"), seed);
}
