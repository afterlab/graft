//! A folder a node reads (a `folder` widget on a node that is not an output node) is relative to the
//! document's input folder, like its input files, never the worker's current directory; an output node's
//! folder stays as written (the engine puts a relative one inside the outputs folder).

use graft_compile::*;
use graft_graph::GraphDoc;
use graft_registry::NodeRegistry;
use graft_std::{BankSource, StdFolder};
use graft_types::*;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

struct NoModels;
impl ModelResolver for NoModels {
    fn resolve(&self, _: &ModelRef) -> Option<ResolvedModel> {
        None
    }
}

fn manifest() -> PluginManifest {
    let folder = json!({"name": "folder", "ty": "String", "default": "", "widget": {"folder": {}}});
    serde_json::from_value(json!({
        "manifest_version": 1, "name": "graft.fold", "version": "0.1.0", "title": "Folder test nodes",
        "license": "Apache-2.0", "sdk": ">=0.1, <0.2", "environment": null, "manifest_hash": "fold", "code_hash": "",
        "nodes": [
            {"id": "ReadFolder", "version": "1.0", "title": "Read folder", "category": "test", "inputs": [folder],
             "outputs": [{"name": "count", "ty": "Int"}], "implementations": [{"worker": "rust", "entry": "test.read"}],
             "resources": {"device": "cpu"}},
            {"id": "Save", "version": "1.0", "title": "Save", "category": "test",
             "inputs": [{"name": "value", "ty": "Int"}, folder], "outputs": [],
             "implementations": [{"worker": "rust", "entry": "test.save"}], "output_node": true, "resources": {"device": "cpu"}}
        ]
    }))
    .unwrap()
}

/// The plan's constant for `node:folder` and the node's key, for a document whose input folder is `dir`.
fn compile_in(
    dir: &Path,
    read: &str,
    save: &str,
) -> BTreeMap<&'static str, (Value, Option<CacheKey>)> {
    let registry = NodeRegistry::load(vec![manifest()], &[]).unwrap();
    let hashes = registry
        .plugins()
        .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
        .collect();
    let doc: GraphDoc = serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": {
        "n_read": {"type": "graft.fold@1.0/ReadFolder", "inputs": {"folder": {"value": read}}},
        "n_save": {"type": "graft.fold@1.0/Save", "inputs": {"value": {"from": "n_read:count"}, "folder": {"value": save}}},
    }}))
    .unwrap();
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: BTreeMap::new(),
        set: Vec::new(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &NoModels,
        files: &InputDir::new(dir),
        folder: &StdFolder::new(BankSource::new(Vec::new())),
        impl_hashes: &hashes,
        environments: &BTreeMap::new(),
    };
    let plan = compile(&doc, &registry, &opts).unwrap_or_else(|d| panic!("{d:?}"));
    ["n_read", "n_save"]
        .into_iter()
        .map(|id| {
            let n = plan.nodes.iter().find(|n| n.path.0 == id).unwrap();
            let value = match &n.inputs[&PortName::new("folder")] {
                PlanInput::Const(c) => serde_json::to_value(c).unwrap(),
                other => panic!("not a constant: {other:?}"),
            };
            (id, (value, n.key))
        })
        .collect()
}

fn text(p: &Path) -> Value {
    Value::String(p.to_string_lossy().into_owned())
}

#[test]
fn a_relative_folder_a_node_reads_is_in_the_documents_folder() {
    let (a, b) = (Path::new("/work/a"), Path::new("/work/b"));
    let in_a = compile_in(a, "input", "renders");
    assert_eq!(in_a["n_read"].0, text(&a.join("input")));
    // Where an output node saves is not the document's business: inside the outputs folder, as written.
    assert_eq!(in_a["n_save"].0, json!("renders"));
    // The same workflow in another folder reads another folder: another key, never the other's cache.
    let in_b = compile_in(b, "input", "renders");
    assert_eq!(in_b["n_read"].0, text(&b.join("input")));
    assert_ne!(in_a["n_read"].1, in_b["n_read"].1);
    // Quotes from a pasted path are dropped, sub-folders keep their place.
    assert_eq!(
        compile_in(a, "\"pictures/set 1\"", "")["n_read"].0,
        text(&a.join("pictures").join("set 1"))
    );
}

#[test]
fn a_full_or_empty_folder_stays_as_written() {
    let a = Path::new("/work/a");
    let full = if cfg!(windows) {
        "C:\\pictures"
    } else {
        "/data/pictures"
    };
    assert_eq!(compile_in(a, full, "")["n_read"].0, json!(full));
    assert_eq!(compile_in(a, "", "")["n_read"].0, json!(""));
    assert_eq!(
        compile_in(a, "~/pictures", "")["n_read"].0,
        json!("~/pictures")
    );
}
