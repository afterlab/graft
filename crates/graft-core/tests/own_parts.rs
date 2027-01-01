//! Graft's own Python side goes missing under a Graft that runs: it comes back by itself, and no workflow is the worse for
//! it. One process with one package, as `hold_copy` holds one copy for a program.
#![cfg(target_os = "linux")]

use graft_core::{
    Config, DocSource, EngineApi, GraphSource, LocalEngine, ReloadOptions, graph::GraphDoc,
    program_folder,
};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn put(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

/// A package with one built-in pack, `graft.small`, and its node `Small`.
fn package(dir: &Path) {
    let manifest = json!({
        "manifest_version": 1, "name": "graft.small", "version": "0.1.0", "title": "Small", "license": "",
        "sdk": ">=0.1, <0.2", "requires": {}, "manifest_hash": "", "environment": {"kind": "python", "python": "3.13", "group": "small"},
        "nodes": [{
            "id": "Small", "version": "1.0", "title": "Small", "category": "t",
            "inputs": [{"name": "text", "type": "String", "default": ""}], "outputs": [{"name": "text", "type": "String"}],
            "implementations": [{"worker": "rust", "entry": "t.small"}]
        }]
    });
    put(&dir.join("python/graft-worker/w.py"), "worker");
    put(
        &dir.join("python/plugins/small/graft-plugin.json"),
        &manifest.to_string(),
    );
    put(&dir.join("examples/a.graft"), "{}");
}

fn graph(version: &str, node: &str) -> GraphDoc {
    let ty = format!("graft.small@1.0/{node}");
    let doc = json!({
        "format": "graft.graph", "version": 1, "id": "d", "meta": {"title": "w"},
        "nodes": {
            "n_a": {"type": ty, "pos": [0, 0], "inputs": {"text": {"value": "mine"}}},
            "n_b": {"type": ty, "pos": [9, 0], "inputs": {"text": {"from": "n_a:text"}}}
        },
        "requires": {"plugins": {"graft.small": {"source": "builtin", "version": version}}}
    });
    GraphDoc::from_json(&doc.to_string()).unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn parts_that_go_missing_come_back_and_no_workflow_loses_anything() {
    let root = std::env::temp_dir().join(format!("graft-own-parts-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (bundle, share) = (root.join("package"), root.join("share"));
    package(&bundle);
    let copy: PathBuf = program_folder::hold_copy(&bundle, &share, "0.1.5").unwrap();
    // SAFETY: the only test of this process, before its engine exists.
    unsafe { std::env::set_var("GRAFT_PYTHON_ROOT", copy.join("python")) };
    let config = Config {
        data_dir: root.join("data"),
        outputs_dir: root.join("out"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    let here = || {
        engine
            .registry()
            .plugins()
            .any(|p| p.manifest.name.as_str() == "graft.small")
    };
    assert!(here(), "{:?}", engine.registry().diagnostics());

    // Another Graft removes the copy, and the plugins are read again.
    std::fs::remove_dir_all(&copy).unwrap();
    engine
        .reload_plugins(ReloadOptions::default())
        .await
        .unwrap();
    assert!(here(), "the copy came back");
    // A manifest that broke.
    put(
        &copy.join("python/plugins/small/graft-plugin.json"),
        "{\"name\": ",
    );
    engine
        .reload_plugins(ReloadOptions::default())
        .await
        .unwrap();
    assert!(here(), "the file is as shipped again");

    // The package is gone too: the workflow opens, nobody is asked to install anything, and saving keeps all of it.
    std::fs::rename(&bundle, root.join("away")).unwrap();
    std::fs::remove_dir_all(&copy).unwrap();
    engine
        .reload_plugins(ReloadOptions::default())
        .await
        .unwrap();
    assert!(!here());
    let doc = graph("0.1.4", "Small");
    let check = engine.check_requires(&doc.requires);
    assert!(check.needs.is_empty(), "{check:?}");
    let path = root.join("w.graft");
    std::fs::write(&path, doc.to_json_pretty()).unwrap();
    let source = DocSource::Path { path: path.clone() };
    let id = engine.open_document(source).await.unwrap();
    std::fs::remove_file(&path).unwrap();
    engine.save_document(id, Some(path.clone())).await.unwrap();
    let saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let before: Value = serde_json::from_str(&doc.to_json_pretty()).unwrap();
    assert_eq!(
        (&saved["nodes"], &saved["requires"]),
        (&before["nodes"], &before["requires"])
    );
    assert!(
        engine
            .repair_python(None)
            .await
            .unwrap_err()
            .to_string()
            .contains("Install Graft again")
    );

    // Repair, once it can.
    std::fs::rename(root.join("away"), &bundle).unwrap();
    engine.repair_python(None).await.unwrap();
    assert!(here());

    // A node only a newer Graft has: it says which, and the entry that knows it stays when saved here.
    let newer = graph("9.9.9", "Later");
    assert!(engine.check_requires(&newer.requires).needs.is_empty());
    let source = GraphSource::Graph {
        graph: newer.clone(),
    };
    let found = engine.validate(source).await.unwrap();
    let unknown = found.0.iter().find(|d| d.code == "node.unknown").unwrap();
    assert!(
        unknown.message.contains("Graft 9.9.9"),
        "{}",
        unknown.message
    );
    assert!(!unknown.hint.as_deref().unwrap().contains("install"));
    let mut stamped = newer.clone();
    engine.stamp_requires(&mut stamped);
    assert_eq!(stamped.requires, newer.requires);
    engine.shutdown().await;
    let _ = std::fs::remove_dir_all(&root);
}
