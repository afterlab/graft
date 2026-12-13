//! Pattern-typed file outputs: core `SaveImage` declares `List<File<image/*>>` and its worker sends no
//! file metadata, so the record's concrete mime comes from the extension; the PNG gets the finished
//! manifest (outputs, total time) embedded when the job ends.

use crate::support::*;
use graft_core::*;
use graft_engine::png_meta;
use graft_graph::Origin;
use serde_json::{Value, json};

const CORE: &str = "graft.core@1.0";
const DIAG: &str = "graft.diag@1.0";

pub async fn saveimage() {
    let engine = start(worker_config(), true);
    let printer = print_events(&engine);
    let doc = graph(
        5,
        "K8 SaveImage mime",
        json!({
            "n_src": {"type": format!("{DIAG}/TensorSource"), "inputs": {"seed": {"value": 11}, "side": {"value": 96}}},
            "n_png": {"type": format!("{CORE}/SaveImage"), "inputs": {"images": {"from": "n_src:image"}, "filename_prefix": {"value": "k8-mime"}, "format": {"value": "png"}}},
            "n_webp": {"type": format!("{CORE}/SaveImage"), "inputs": {"images": {"from": "n_src:image"}, "filename_prefix": {"value": "k8-mime"}, "format": {"value": "webp"}}},
        }),
    );
    let doc = engine
        .open_document(DocSource::Json { graph: doc })
        .await
        .expect("open");
    let mut req = run_request(GraphSource::Doc { doc }, Origin::Cli);
    req.approvals = cli_grants();
    let jobs = engine.run(req).await.expect("run");
    let snap = engine.wait_job(&jobs[0]).await.expect("wait");
    summary(&snap);
    for o in &snap.outputs {
        say(format!(
            "  record {}:{}[{}] mime {} {} bytes size {:?}x{:?} kind {:?}",
            o.node, o.port, o.index, o.mime, o.bytes, o.width, o.height, o.kind
        ));
        say(format!("    file {}", o.path.display()));
        let sidecar: Value = std::fs::read(&o.manifest)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        say(format!(
            "    sidecar total_ms {} outputs {}",
            sidecar["timings"]["total_ms"], sidecar["outputs"]
        ));
        if o.mime == "image/png" {
            let embedded: Value = png_meta::manifest_from_png(&o.path)
                .ok()
                .flatten()
                .and_then(|t| serde_json::from_str(&t).ok())
                .unwrap_or_default();
            let graph = png_meta::graph_from_png(&o.path)
                .ok()
                .flatten()
                .map_or(0, |g| g.len());
            say(format!(
                "    embedded graft.manifest total_ms {} outputs {}",
                embedded["timings"]["total_ms"], embedded["outputs"]
            ));
            say(format!("    embedded graft.graph {graph} chars"));
        }
    }
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    printer.abort();
    engine.shutdown().await;
}
