//! Z-Image and Krea 2 counted CFG from 0 in the alphas. A workflow of then is moved to the loaders of now with every CFG
//! one higher, wherever the number is; where one of them cannot be raised, all of it stays as it was.

use graft_graph::{GraphDoc, ModelTypes, migrate_document, raise_given};
use graft_registry::{NodeQuery, NodeRegistry};
use graft_std::*;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::LazyLock;

static REGISTRY: LazyLock<NodeRegistry> = LazyLock::new(|| {
    let packs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    NodeRegistry::load(vec![std_manifest(), flow_manifest()], &[packs]).unwrap()
});

struct NoModels;
impl ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

const OLD: &str = "graft.core@1.0/LoadZImageModel";
const NEW: &str = "graft.core@2.0/LoadZImageModel";

fn doc(v: Value) -> GraphDoc {
    let mut doc = json!({"format": "graft.graph", "version": 1, "id": "d"});
    for (key, value) in v.as_object().unwrap() {
        doc[key] = value.clone();
    }
    GraphDoc::load(&doc.to_string()).unwrap()
}

fn node(ty: &str, inputs: Value) -> Value {
    let ty = match ty.contains('@') {
        true => ty.to_owned(),
        false => format!("graft.core@1.0/{ty}"),
    };
    let ports = inputs.as_object().unwrap().iter().map(|(port, v)| {
        let link = v.as_str().filter(|s| s.contains(':'));
        (
            port.clone(),
            link.map_or_else(|| json!({"value": v}), |from| json!({"from": from})),
        )
    });
    json!({"type": ty, "inputs": ports.collect::<serde_json::Map<_, _>>()})
}

/// The document after the migration; a second one changes nothing.
fn now(v: Value) -> GraphDoc {
    let mut doc = doc(v);
    migrate_document(&mut doc, &*REGISTRY);
    let once = doc.clone();
    assert_eq!(migrate_document(&mut doc, &*REGISTRY), Vec::new());
    assert_eq!(doc, once);
    doc
}

fn at(doc: &GraphDoc, path: &str) -> Value {
    serde_json::to_value(doc)
        .unwrap()
        .pointer(path)
        .cloned()
        .unwrap_or(Value::Null)
}

/// A root graph: what it is with the new loader, or that it stays as it was.
#[track_caller]
fn becomes(nodes: Value, raised: &[(&str, Value)]) {
    let saved = json!({"nodes": nodes});
    let doc = now(saved.clone());
    let mut want = saved;
    if !raised.is_empty() {
        want["nodes"]["load"]["type"] = json!(NEW);
    }
    for (port, value) in raised {
        let (node, port) = port.split_once(':').unwrap();
        want["nodes"][node]["inputs"][port] = json!({"value": value});
    }
    assert_eq!(at(&doc, "/nodes"), want["nodes"]);
}

fn sampler(cfg: Value) -> Value {
    node(
        "graft.core@1.1/Sampler",
        json!({"model": "load:model", "cfg": cfg}),
    )
}

#[test]
fn a_number_gets_one_more_and_one_that_is_not_set_its_old_meaning() {
    let load = node(OLD, json!({}));
    for (old, new) in [
        (json!(0), json!(1)),
        (json!(0.0), json!(1.0)),
        (json!(3.3), json!(4.3)),
        (json!(29), json!(30)),
    ] {
        becomes(json!({"load": load, "s": sampler(old)}), &[("s:cfg", new)]);
    }
    let unset = node("graft.core@1.1/Sampler", json!({"model": "load:model"}));
    becomes(json!({"load": load, "s": unset}), &[("s:cfg", json!(7.0))]);
    let experts = |second: Value| {
        let inputs =
            json!({"model": "load:model", "model_2": "load:model", "cfg": 2, "cfg_2": second});
        json!({"load": load, "s": node("graft.core@1.1/SamplerAdvanced", inputs)})
    };
    becomes(
        experts(json!(4.5)),
        &[("s:cfg", json!(3)), ("s:cfg_2", json!(5.5))],
    );
    becomes(experts(json!(-1)), &[("s:cfg", json!(3))]);
    // More than the input takes.
    becomes(json!({"load": load, "s": sampler(json!(29.5))}), &[]);
}

#[test]
fn every_node_that_samples_the_model_is_found() {
    let load = node("graft.core@1.0/LoadKrea2", json!({}));
    let doc = now(json!({"nodes": {
        "load": load,
        "lora": node("LoadLoRA", json!({"model": "load:model"})),
        "attn": node("ModelAttention", json!({"model": "lora:model"})),
        "apg": node("AdaptiveProjectedGuidance", json!({"model": "attn:model"})),
        "set": node("graft.std@1.0/Set", json!({"name": "krea", "value": "apg:model"})),
        "get": node("graft.std@1.0/Get", json!({"name": "krea"})),
        "s": node("graft.core@1.1/Sampler", json!({"model": "get:value", "cfg": 3.5})),
        "adv": node("graft.core@1.1/SamplerAdvanced", json!({"model": "lora:model", "cfg": 4})),
        "tiled": node("TiledUpscale", json!({"model": "attn:model", "cfg": 0})),
        "detail": node("DetailPass", json!({"model": "attn:model"})),
        "face": node("graft.detect@1.0/FaceDetailer", json!({"model": "attn:model", "cfg": 1.5})),
        "grid": node("graft.utils@1.0/XYCfg", json!({"model": "attn:model", "x_values": "0, 2.5,4"})),
        "steps": node("graft.utils@1.0/XYSteps", json!({"model": "attn:model"})),
        "other": node("LoadCheckpoint", json!({})),
        "sdxl": node("graft.core@1.1/Sampler", json!({"model": "other:model", "cfg": 6})),
    }}));
    assert_eq!(
        at(&doc, "/nodes/load/type"),
        "graft.core@2.0/LoadKrea2Model"
    );
    for (input, want) in [
        ("s/inputs/cfg", json!(4.5)),
        ("adv/inputs/cfg", json!(5)),
        ("tiled/inputs/cfg", json!(1)),
        ("detail/inputs/cfg", json!(7)),
        ("face/inputs/cfg", json!(2.5)),
        ("grid/inputs/x_values", json!("1, 3.5, 5")),
        ("grid/inputs/y_values", Value::Null),
        ("steps/inputs/y_values", json!("5, 7, 9")),
        ("steps/inputs/x_values", Value::Null),
        ("sdxl/inputs/cfg", json!(6)),
    ] {
        assert_eq!(at(&doc, &format!("/nodes/{input}/value")), want, "{input}");
    }
}

/// `cfg` of `s` in the subgraph `sg` comes from its input.
fn subgraph(default: Value) -> Value {
    let port = |name: &str, ty: &str, default: Value| match default.is_null() {
        true => json!({"name": name, "type": ty}),
        false => json!({"name": name, "type": ty, "default": default}),
    };
    let inner = node(
        "graft.core@1.1/Sampler",
        json!({"model": "$in:model", "cfg": "$in:scale"}),
    );
    json!({"title": "One", "inputs": [port("model", "Model<zimage>", Value::Null), port("scale", "Float", default)],
           "outputs": [{"name": "latent", "type": "Latent<zimage>", "from": "s:latent"}], "nodes": {"s": inner}})
}

#[test]
fn a_subgraph_is_raised_where_it_is_called() {
    let call = |inputs: Value| node("@sub/sg", inputs);
    let doc = now(json!({
        "nodes": {"load": node(OLD, json!({})), "a": call(json!({"model": "load:model", "scale": 2})), "b": call(json!({"model": "load:model"})),
                  "map": {"type": "graft.flow@1.0/Map", "props": {"body": "sg", "over": ["scale"]},
                          "inputs": {"model": {"from": "load:model"}, "scale": {"value": [0, 1.5]}}}},
        "subgraphs": {"sg": subgraph(json!(4.0))}
    }));
    assert_eq!(at(&doc, "/nodes/load/type"), NEW);
    assert_eq!(at(&doc, "/nodes/a/inputs/scale/value"), 3);
    assert_eq!(at(&doc, "/nodes/b/inputs/scale"), Value::Null);
    assert_eq!(at(&doc, "/nodes/map/inputs/scale/value"), json!([1, 2.5]));
    assert_eq!(at(&doc, "/subgraphs/sg/inputs/1/default"), 5.0);
    // The same subgraph with another model: neither can move.
    let saved = json!({
        "nodes": {"load": node(OLD, json!({})), "other": node("LoadCheckpoint", json!({})),
                  "a": call(json!({"model": "load:model", "scale": 2})), "b": call(json!({"model": "other:model", "scale": 2}))},
        "subgraphs": {"sg": subgraph(Value::Null)}
    });
    assert_eq!(at(&now(saved.clone()), "/nodes"), saved["nodes"]);
}

#[test]
fn a_loader_inside_a_subgraph_moves_too() {
    let sg = json!({"title": "Load", "inputs": [], "outputs": [{"name": "model", "type": "Model<zimage>", "from": "load:model"}],
                    "nodes": {"load": node(OLD, json!({}))}});
    let doc = now(json!({
        "nodes": {"call": {"type": "@sub/sg", "inputs": {}}, "s": node("graft.core@1.1/Sampler", json!({"model": "call:model", "cfg": 4}))},
        "subgraphs": {"sg": sg}
    }));
    assert_eq!(at(&doc, "/subgraphs/sg/nodes/load/type"), NEW);
    assert_eq!(at(&doc, "/nodes/s/inputs/cfg/value"), 5);
}

#[test]
fn what_cannot_be_raised_keeps_the_loader_it_was_saved_with() {
    let load = node(OLD, json!({}));
    // Over a wire, also when only one of two samplers has it.
    becomes(
        json!({"load": load, "n": node("graft.std@1.0/Float", json!({"value": 3.0})), "s": sampler(json!("n:value")), "t": sampler(json!(4))}),
        &[],
    );
    // Mahiro reads the number itself; Perp-Neg always had the common scale.
    let mahiro = node("MahiroGuidance", json!({"model": "load:model"}));
    let behind = node(
        "graft.core@1.1/Sampler",
        json!({"model": "m:model", "cfg": 4}),
    );
    becomes(json!({"load": load, "m": mahiro, "s": behind}), &[]);
    let perp = node("PerpNegGuidance", json!({"positive": "text:conditioning"}));
    let area = node(
        "ConditioningSetAreaPercent",
        json!({"conditioning": "p:positive"}),
    );
    let after = node(
        "graft.core@1.1/Sampler",
        json!({"model": "load:model", "positive": "area:conditioning", "cfg": 4}),
    );
    let text = node("TextEncodeZImage", json!({}));
    becomes(
        json!({"load": load, "text": text, "p": perp, "area": area, "s": after}),
        &[],
    );
    // A node that is not installed may sample it.
    becomes(
        json!({"load": load, "x": node("acme.demo@1.0/Own", json!({"model": "load:model"})), "s": sampler(json!(4))}),
        &[],
    );
    // One list of numbers for the scale and something else.
    let values = node("graft.utils@1.0/SweepValues", json!({"x_values": "1, 2"}));
    let sweep = |steps: bool| {
        let mut body = subgraph(Value::Null);
        body["inputs"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name": "steps", "type": "Int"}));
        body["nodes"]["s"]["inputs"]["steps"] = json!({"from": "$in:steps"});
        let steps = if steps {
            json!({"from": "v:x_int"})
        } else {
            json!({"value": [4, 8]})
        };
        let inputs =
            json!({"model": {"from": "load:model"}, "scale": {"from": "v:x"}, "steps": steps});
        json!({"nodes": {"load": load, "v": values,
                         "map": {"type": "graft.flow@1.0/Map", "props": {"body": "sg", "over": ["scale", "steps"]}, "inputs": inputs}},
               "subgraphs": {"sg": body}})
    };
    assert_eq!(at(&now(sweep(true)), "/nodes"), sweep(true)["nodes"]);
    let doc = now(sweep(false));
    assert_eq!(at(&doc, "/nodes/v/inputs/x_values/value"), "2, 3");
    assert_eq!(at(&doc, "/nodes/load/type"), NEW);
}

#[test]
fn one_loader_that_stays_does_not_hold_another() {
    let doc = now(json!({"nodes": {
        "load": node(OLD, json!({})), "n": node("graft.std@1.0/Float", json!({"value": 3.0})), "s": sampler(json!("n:value")),
        "free": node(OLD, json!({})), "t": node("graft.core@1.1/Sampler", json!({"model": "free:model", "cfg": 4}))
    }}));
    assert_eq!(at(&doc, "/nodes/load/type"), OLD);
    assert_eq!(at(&doc, "/nodes/free/type"), NEW);
    assert_eq!(at(&doc, "/nodes/t/inputs/cfg/value"), 5);
}

#[test]
fn a_recipe_field_and_what_a_run_gives_it_move_with_the_number() {
    let recipe = |bind: Value| {
        json!({
            "nodes": {"load": node(OLD, json!({})), "s": sampler(json!(3.5)), "u": node("ImageScale", json!({}))},
            "interface": {"inputs": [{"name": "guidance", "type": "Float", "default": 3.5, "constraints": {"min": 0, "max": 10}, "bind": bind}]}
        })
    };
    let mut doc = doc(recipe(json!(["s:cfg"])));
    let migrated = migrate_document(&mut doc, &*REGISTRY);
    assert_eq!(at(&doc, "/nodes/s/inputs/cfg/value"), 4.5);
    assert_eq!(at(&doc, "/interface/inputs/0/default"), 4.5);
    assert_eq!(
        at(&doc, "/interface/inputs/0/constraints"),
        json!({"min": 1.0, "max": 11.0})
    );
    // The run says it in the numbers of the file.
    let mut inputs = BTreeMap::from([(PortName::new("guidance"), json!(2.0))]);
    let mut set = [
        ("s:cfg".parse().unwrap(), json!(0)),
        ("s:steps".parse().unwrap(), json!(8)),
    ];
    raise_given(&doc, &migrated, &mut inputs, &mut set);
    assert_eq!(inputs[&PortName::new("guidance")], 3.0);
    assert_eq!(set.map(|(_, v)| v), [json!(1), json!(8)]);
    // In a workflow that is up to date they are as given.
    let migrated = migrate_document(&mut doc, &*REGISTRY);
    raise_given(&doc, &migrated, &mut inputs, &mut []);
    assert_eq!(inputs[&PortName::new("guidance")], 3.0);
    // One field for the scale and another number.
    let shared = recipe(json!(["s:cfg", "u:factor"]));
    assert_eq!(at(&now(shared.clone()), "/nodes"), shared["nodes"]);
}

/// Nobody picks the old loaders any more: search and the lists of Add Node leave a deprecated node out.
#[test]
fn the_first_major_is_there_for_old_workflows_only() {
    for id in ["LoadZImageModel", "LoadKrea2Model"] {
        let all = REGISTRY.versions(&PluginName::new("graft.core"), id);
        let all: Vec<_> = all
            .iter()
            .map(|s| (s.version.major, s.deprecated.is_some()))
            .collect();
        assert_eq!(all, [(1, true), (2, false)], "{id}");
    }
    for query in ["load z-image model", "load krea 2 model", "older cfg scale"] {
        let found = REGISTRY
            .try_search(
                &NodeQuery {
                    query: query.into(),
                    ..Default::default()
                },
                &NoModels,
            )
            .unwrap();
        let old: Vec<_> = found.iter().filter(|n| n.title.contains("older")).collect();
        assert!(old.is_empty(), "{query}: {old:?}");
    }
}
