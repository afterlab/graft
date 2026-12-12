//! The compiled-in manifests of `leaxer.std` and `leaxer.flow`. They are the final word on defaults
//! and constraints; `docs/contracts/std-nodes.md` fixes the node set, port names and types.

mod flow;
mod std_nodes;

use leaxer_types::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

static STD: LazyLock<PluginManifest> = LazyLock::new(|| manifest("leaxer.std", "Primitives, text, wildcards, math and lists", std_nodes::nodes()));
static FLOW: LazyLock<PluginManifest> = LazyLock::new(|| manifest("leaxer.flow", "Control flow: Map, Loop, If, Retry", flow::nodes()));

/// The `leaxer.std` manifest: Int, Float, String, Bool, Seed, StringTemplate, StringConcat, Wildcard,
/// RandomChoice, Switch, Math, Compare, MakeList, ListIndex, ListLength. (BatchToList and ListToBatch
/// routing helpers are Python nodes.)
pub fn std_manifest() -> PluginManifest {
    STD.clone()
}

/// The `leaxer.flow` manifest (Map, Loop, If, Retry) with `ports_from` bodies.
pub fn flow_manifest() -> PluginManifest {
    FLOW.clone()
}

fn manifest(name: &str, title: &str, nodes: Vec<Value>) -> PluginManifest {
    let nodes: Vec<NodeSpec> = nodes.into_iter().map(|n| serde_json::from_value(n).unwrap_or_else(|e| panic!("{name}: invalid built-in node spec: {e}"))).collect();
    let manifest_hash = nodes_hash(&nodes);
    PluginManifest {
        manifest_version: MANIFEST_VERSION,
        name: PluginName::new(name),
        version: semver::Version::new(0, 1, 0),
        title: title.to_owned(),
        license: "Apache-2.0".to_owned(),
        sdk: semver::VersionReq::parse(">=0.1, <0.2").expect("valid requirement"),
        requires: Default::default(),
        environment: None,
        archs: Vec::new(),
        opaque_types: Vec::new(),
        nodes,
        subgraph_nodes: Vec::new(),
        manifest_hash,
        code_hash: String::new(),
    }
}

/// sha256 of the canonical JSON of `nodes` (sorted keys, no whitespace), as the SDK computes it.
fn nodes_hash(nodes: &[NodeSpec]) -> String {
    fn canonical(v: &Value) -> String {
        match v {
            Value::Object(m) => {
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort();
                let items: Vec<String> = keys.into_iter().map(|k| format!("{}:{}", json!(k), canonical(&m[k]))).collect();
                format!("{{{}}}", items.join(","))
            }
            Value::Array(a) => format!("[{}]", a.iter().map(canonical).collect::<Vec<_>>().join(",")),
            v => v.to_string(),
        }
    }
    let value = serde_json::to_value(nodes).expect("specs serialise");
    format!("{:x}", Sha256::digest(canonical(&value).as_bytes()))
}

/// A Rust node spec: pure, CPU, one Rust implementation.
pub(super) fn node(id: &str, title: &str, category: &str, description: &str, entry: &str, inputs: Vec<Value>, outputs: Vec<Value>) -> Value {
    json!({
        "id": id, "version": "1.0", "title": title, "category": category, "description": description,
        "inputs": inputs, "outputs": outputs,
        "implementations": [{"worker": "rust", "entry": entry}],
        "pure": true,
        "resources": {"device": "cpu"},
    })
}

pub(super) fn input(name: &str, ty: &str) -> Value {
    json!({"name": name, "ty": ty})
}

pub(super) fn output(name: &str, ty: &str) -> Value {
    json!({"name": name, "ty": ty})
}

/// `port` with extra keys merged in (`default`, `widget`, `constraints`, …).
pub(super) fn with(mut port: Value, extra: Value) -> Value {
    let (Some(p), Some(e)) = (port.as_object_mut(), extra.as_object()) else { panic!("ports are objects") };
    p.extend(e.clone());
    port
}
