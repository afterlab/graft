//! The compiled-in manifests of `graft.std` and `graft.flow`. They are the final word on defaults
//! and constraints; `docs/contracts/std-nodes.md` fixes the node set, port names and types.

mod flow;
pub(crate) mod memory;
pub(crate) mod pick;
pub(crate) mod publish;
pub(crate) mod remesh;
mod std_nodes;
mod taxonomy;

use graft_types::*;
use serde_json::{Value, json};
use std::sync::LazyLock;

static STD: LazyLock<PluginManifest> = LazyLock::new(|| {
    let nodes = std_nodes::nodes()
        .into_iter()
        .chain(memory::nodes())
        .chain(pick::nodes())
        .chain(publish::nodes())
        .chain(remesh::nodes())
        .collect();
    let mut m = manifest(
        "graft.std",
        "Primitives, text, wildcards, math, lists, memory control and publishing",
        nodes,
    );
    m.opaque_types = vec![
        OpaqueTypeSpec {
            kind: OpaqueKind::new(WHOLE_ASSET_KIND),
            title: "Asset".to_owned(),
            description: "A whole asset with all its files, for a node that takes them together.".to_owned(),
            handle: false,
        },
        OpaqueTypeSpec {
        kind: OpaqueKind::new(SECRET_KIND),
        title: "Secret".to_owned(),
        description: "A variable's secret, carried by name: its value is read from the system keychain only when a request is sent.".to_owned(),
        handle: false,
    },
    ];
    m
});
static FLOW: LazyLock<PluginManifest> = LazyLock::new(|| {
    manifest(
        "graft.flow",
        "Control flow: Map, Loop, If, Retry",
        flow::nodes(),
    )
});

/// The `graft.std` manifest: Int, Float, String, Bool, Seed, StringTemplate, StringConcat, Wildcard,
/// RandomChoice, Switch, Math, Compare, MakeList, ListIndex, ListLength, PreviewText, PreviewAny and the
/// memory nodes FreeVRAM and UnloadModel and the Pick node (run by the engine). (BatchToList and ListToBatch routing helpers
/// are Python nodes.)
pub fn std_manifest() -> PluginManifest {
    STD.clone()
}

/// The `graft.flow` manifest (Map, Loop, If, Retry) with `ports_from` bodies.
pub fn flow_manifest() -> PluginManifest {
    FLOW.clone()
}

fn manifest(name: &str, title: &str, mut nodes: Vec<Value>) -> PluginManifest {
    let category_labels = taxonomy::apply(&mut nodes);
    let nodes: Vec<NodeSpec> = nodes
        .into_iter()
        .map(|n| {
            serde_json::from_value(n)
                .unwrap_or_else(|e| panic!("{name}: invalid built-in node spec: {e}"))
        })
        .collect();
    let manifest_hash = nodes_hash(&serde_json::to_value(&nodes).expect("specs serialise"));
    PluginManifest {
        samplers: Vec::new(),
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
        models: Vec::new(),
        cards: Vec::new(),
        nodes,
        subgraph_nodes: Vec::new(),
        category_labels,
        model_rules: Vec::new(),
        manifest_hash,
        code_hash: String::new(),
        interface_hash: String::new(),
    }
}

/// A Rust node spec: pure, CPU, one Rust implementation.
pub(super) fn node(
    id: &str,
    title: &str,
    category: &str,
    description: &str,
    entry: &str,
    inputs: Vec<Value>,
    outputs: Vec<Value>,
) -> Value {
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
    let (Some(p), Some(e)) = (port.as_object_mut(), extra.as_object()) else {
        panic!("ports are objects")
    };
    p.extend(e.clone());
    port
}
