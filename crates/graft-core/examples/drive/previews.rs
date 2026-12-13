//! PreviewText and PreviewAny (Rust, in-process) and `node_outputs` events, also on cache hits.

use crate::support::*;
use graft_core::*;
use graft_graph::Origin;
use serde_json::json;
use std::time::Duration;

const STD: &str = "graft.std@1.0";
const DIAG: &str = "graft.diag@1.0";

pub async fn previews() {
    let engine = start(worker_config(), true);
    let printer = print_events(&engine);
    let prims = graph(
        3,
        "K8 previews",
        json!({
            "n_tpl": {"type": format!("{STD}/StringTemplate"), "inputs": {"template": {"value": "a {0} lighthouse at {1}"}, "values.0": {"value": "red"}, "values.1": {"value": "dusk"}}},
            "n_text": {"type": format!("{STD}/PreviewText"), "inputs": {"text": {"from": "n_tpl:text"}}},
            "n_list": {"type": format!("{STD}/MakeList"), "inputs": {"items.0": {"value": 1}, "items.1": {"value": 2}, "items.2": {"value": 3}}},
            "n_any": {"type": format!("{STD}/PreviewAny"), "inputs": {"value": {"from": "n_list:list"}}},
            "n_big": {"type": format!("{STD}/PreviewAny"), "inputs": {"value": {"value": "x".repeat(70_000)}}},
        }),
    );
    let doc = engine
        .open_document(DocSource::Json { graph: prims })
        .await
        .expect("open");
    for pass in 1..=2 {
        say(format!(
            "--- primitives graph, run {pass} (no worker starts)"
        ));
        let jobs = engine
            .run(run_request(
                GraphSource::Doc { doc: doc.clone() },
                Origin::Cli,
            ))
            .await
            .expect("run");
        let snap = engine.wait_job(&jobs[0]).await.expect("wait");
        summary(&snap);
        if pass == 1 {
            for o in &snap.outputs {
                let text = std::fs::read_to_string(&o.path).unwrap_or_default();
                let shown: String = text.chars().take(400).collect();
                say(format!(
                    "  {} ({}, {:?}):\n{shown}{}",
                    o.node,
                    o.mime,
                    o.kind,
                    if text.len() > 400 { " …" } else { "" }
                ));
            }
        }
    }
    say("--- a worker value previewed by its metadata (the tensor stays in the worker)");
    let worker = graph(
        4,
        "K8 worker preview",
        json!({
            "n_src": {"type": format!("{DIAG}/TensorSource"), "inputs": {"seed": {"value": 7}, "side": {"value": 64}}},
            "n_any": {"type": format!("{STD}/PreviewAny"), "inputs": {"value": {"from": "n_src:image"}}},
            "n_save": {"type": format!("{DIAG}/SavePng"), "inputs": {"image": {"from": "n_src:image"}}},
        }),
    );
    let wdoc = engine
        .open_document(DocSource::Json { graph: worker })
        .await
        .expect("open");
    let mut req = run_request(GraphSource::Doc { doc: wdoc }, Origin::Cli);
    req.approvals = cli_grants();
    let jobs = engine.run(req).await.expect("run");
    let snap = engine.wait_job(&jobs[0]).await.expect("wait");
    summary(&snap);
    for o in snap.outputs.iter().filter(|o| o.node == "n_any") {
        say(format!(
            "  n_any file:\n{}",
            std::fs::read_to_string(&o.path).unwrap_or_default()
        ));
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    printer.abort();
    engine.shutdown().await;
}
