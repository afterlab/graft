//! Merge Checkpoints through a real run: the merged file is in the model registry when the run is seen to end,
//! with the outputs folder of Preferences and with a project's own, and no model folder was added by hand.
//! `MERGE_MODEL` is a name pattern of one checkpoint in the model folders; the merge is of the file with itself.

use crate::support::*;
use graft_core::*;
use graft_graph::Origin;
use serde_json::json;
use std::path::Path;

fn nodes(model: &str, prefix: &str) -> serde_json::Value {
    let pick = json!({"name": model, "kind": "checkpoint"});
    json!({"n_merge": {"type": "graft.utils@1.0/MergeCheckpoints", "inputs": {
        "model_a": {"value": pick}, "model_b": {"value": pick}, "mode": {"value": "weighted"}, "ratio": {"value": 0.5},
        "filename_prefix": {"value": prefix}, "store": {"value": "keep"}}}})
}

async fn merge_and_list(engine: &LocalEngine, source: DocSource, what: &str, outputs: &Path) {
    let doc = engine.open_document(source).await.expect("open");
    let mut req = run_request(GraphSource::Doc { doc }, Origin::Cli);
    req.approvals = cli_grants();
    let jobs = engine.run(req).await.expect("run");
    let snap = engine.wait_job(&jobs[0]).await.expect("wait");
    summary(&snap);
    let file = snap
        .outputs
        .iter()
        .find(|o| o.port == "file")
        .unwrap_or_else(|| panic!("{what}: no merged file: {:?}", snap.error));
    say(format!("{what}: merged file {}", file.path.display()));
    assert!(
        file.path.starts_with(outputs),
        "{what}: saved outside {}",
        outputs.display()
    );
    // The scan finished before the run was announced as finished, so no waiting here.
    let listed: Vec<_> = engine
        .models()
        .list(&Default::default())
        .into_iter()
        .filter(|m| m.path == file.path)
        .collect();
    say(format!(
        "{what}: in the registry now: {} entry (kind {:?})",
        listed.len(),
        listed.first().map(|m| &m.detected)
    ));
    assert_eq!(
        listed.len(),
        1,
        "{what}: the merged file is not in the registry right after the run"
    );
    say(format!(
        "{what}: model folders the user listed: {}",
        engine.model_folders().len()
    ));
}

pub async fn mergepick() {
    let model = std::env::var("MERGE_MODEL").expect("MERGE_MODEL");
    let mut cfg = config(true);
    cfg.plugin_dirs = std::fs::read_dir(repo_root().join("python/plugins"))
        .expect("plugins")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    let listed_before = cfg.models.roots.len();
    let data = cfg.data_dir.clone();
    let engine = start(cfg, true);
    let printer = print_events(&engine);
    assert!(engine.model_folders().len() == listed_before);

    let outputs = engine.outputs_folder();
    let doc = graph(
        6,
        "merge pick, preferences outputs",
        nodes(&model, "pick-prefs"),
    );
    merge_and_list(
        &engine,
        DocSource::Json { graph: doc },
        "outputs folder of Preferences",
        &outputs,
    )
    .await;

    let project = data.join("drive-project");
    let _ = std::fs::remove_dir_all(&project);
    graft_core::project::create(&project, "merge pick").expect("project");
    let path = project.join("merge.graft");
    let doc = graph(
        7,
        "merge pick, project outputs",
        nodes(&model, "pick-project"),
    );
    std::fs::write(&path, doc.to_json_pretty()).expect("write graph");
    merge_and_list(
        &engine,
        DocSource::Path { path },
        "outputs folder of a project",
        &project.join("outputs"),
    )
    .await;
    printer.abort();
    engine.shutdown().await;
}
