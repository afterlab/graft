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

/// Every node, input, output and choice that has another name since the alphas, as a workflow of an alpha holds
/// it: at the root and in a subgraph, with recipe fields, interface outputs, reroutes and row heights.
/// `new-names.graft` is the same workflow written with the names of now. A name that changes later comes into both.
#[test]
fn a_workflow_with_every_old_name_opens_as_the_same_workflow() {
    let packs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    let builtin = vec![std_manifest(), flow_manifest()];
    let registry = std::sync::Arc::new(NodeRegistry::load(builtin, &[packs]).unwrap());
    let old = include_str!("fixtures/old-names.graft");
    let text: Value = serde_json::from_str(old).unwrap();
    let nodes = text["nodes"].as_object().unwrap();

    // The fixture is complete: it holds each alias the shipped packs declare.
    let mut absent = Vec::new();
    for plugin in registry.plugins() {
        for node in &plugin.manifest.nodes {
            let uses = |id: &str| {
                let id = format!("/{id}");
                let of = format!("{}@", plugin.manifest.name);
                nodes.iter().filter(move |(_, n)| {
                    let ty = n["type"].as_str().unwrap();
                    ty.starts_with(&of) && ty.ends_with(&id)
                })
            };
            let mut need = |what: String, there: bool| {
                if !there {
                    absent.push(format!("{}: {what}", node.id));
                }
            };
            for id in &node.aliases {
                need(id.clone(), uses(id).next().is_some());
            }
            let ids: Vec<&str> = node
                .aliases
                .iter()
                .chain([&node.id])
                .map(String::as_str)
                .collect();
            let used = |test: &dyn Fn(&String, &Value) -> bool| {
                ids.iter().any(|id| uses(id).any(|(at, n)| test(at, n)))
            };
            for port in &node.inputs {
                for name in &port.aliases {
                    need(
                        format!("input {name}"),
                        used(&|_, n| !n["inputs"][name.as_str()].is_null()),
                    );
                }
                for choice in port.constraints.choice_aliases.keys() {
                    need(
                        format!("choice {choice}"),
                        used(&|_, n| n["inputs"][port.name.as_str()]["value"] == choice.as_str()),
                    );
                }
            }
            for name in node.outputs.iter().flat_map(|o| &o.aliases) {
                need(
                    format!("output {name}"),
                    used(&|at, _| old.contains(&format!("\"{at}:{name}\""))),
                );
            }
        }
    }
    assert_eq!(absent, Vec::<String>::new());

    struct Any;
    impl graft_graph::ModelTypes for Any {
        fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
            None
        }
    }
    let doc = GraphDoc::load(old).unwrap();
    let (session, _) = graft_graph::Session::new(doc, registry, std::sync::Arc::new(Any));
    let now = GraphDoc::load(include_str!("fixtures/new-names.graft")).unwrap();
    let opened = serde_json::to_value(session.snapshot().as_ref()).unwrap();
    assert_eq!(opened, serde_json::to_value(&now).unwrap());
    let unknown: Vec<String> = session
        .validate()
        .0
        .into_iter()
        .filter(|d| d.code.ends_with(".unknown"))
        .map(|d| d.message)
        .collect();
    assert_eq!(unknown, Vec::<String>::new());
}
