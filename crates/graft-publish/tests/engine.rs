//! The publishing nodes in a real run of the engine: a workflow with Variable nodes and an HTTP request to a
//! local server. The secret reaches the server and nothing else: not the workflow file, the run's events and
//! logs, its error, its manifest, the job snapshot (what MCP's job_status and outputs answer), the cache, the
//! effects ledger or any file of the data folder. The ledger skips an upload that already succeeded; a Secret
//! output cannot be wired into a text input.

#[path = "support/pictures.rs"]
mod pictures;
mod support;

use graft_compile::{
    CompileOptions, InputDir, JsonSeedState, ModelResolver, ResolvedModel, Targets, compile,
};
use graft_engine::*;
use graft_graph::{GraphDoc, ModelTypes};
use graft_publish::MemoryVariables;
use graft_registry::{ModelRegistry, NodeRegistry};
use graft_std::{BankSource, StdFolder};
use graft_types::*;
use graft_workers::{EnvManager, UvLocator, WorkerPool, WorkersConfig};
use serde_json::json;
use std::{collections::BTreeMap, path::Path, sync::Arc};
use support::{Reply, Server};

const KEY: &str = "isk_live_engine_5b7e01c9d3a24f68";

struct NoModels;

impl ModelResolver for NoModels {
    fn resolve(&self, _: &ModelRef) -> Option<ResolvedModel> {
        None
    }
}

impl ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

fn doc(nodes: serde_json::Value) -> GraphDoc {
    let text = json!({
        "format": "graft.graph", "version": 1,
        "id": "0193c6a8-0000-7000-8000-00000000a157",
        "meta": {"title": "Send a picture"},
        "nodes": nodes, "subgraphs": {},
    });
    GraphDoc::load(&text.to_string()).unwrap()
}

fn upload_graph(path: &str) -> GraphDoc {
    let rows = r#"[{"name": "title", "value": "Lighthouse"}, {"name": "tags", "value": "sea, dusk", "kind": "list"}, {"name": "isAiGenerated", "value": "yes", "kind": "yes-no"}]"#;
    doc(json!({
        "n_url": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "ISEKAI_URL"}}},
        "n_key": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "ISEKAI_KEY"}}},
        "n_send": {"type": "graft.std@1.0/HttpRequest", "inputs": {
            "url": {"from": "n_url:text"},
            "path": {"value": path},
            "auth": {"value": "bearer"},
            "key": {"from": "n_key:secret"},
            "file": {"value": {"path": "pic.png"}},
            "fields": {"value": rows},
        }},
        "n_id": {"type": "graft.std@1.0/JsonValue", "inputs": {"text": {"from": "n_send:text"}, "path": {"value": "deviationId"}}},
        "n_show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "n_id:text"}}},
    }))
}

struct Engine {
    rt: Runtime,
    registry: Arc<NodeRegistry>,
    seeds: Arc<JsonSeedState>,
    dir: std::path::PathBuf,
}

impl Engine {
    fn new(dir: &Path) -> Self {
        let text = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let workers = WorkersConfig::new(graft_protocol::WorkerDirs {
            temp: text("temp"),
            cache: text("worker"),
            outputs: text("outputs"),
        });
        let envs = Arc::new(EnvManager::new(
            UvLocator { explicit: None },
            dir.to_path_buf(),
        ));
        let registry = Arc::new(
            NodeRegistry::load(
                vec![graft_std::std_manifest(), graft_std::flow_manifest()],
                &[],
            )
            .unwrap(),
        );
        let rt = Runtime::new(
            RuntimeConfig::new(dir, dir.join("outputs")),
            registry.clone(),
            Arc::new(ModelRegistry::open(Vec::new(), dir.join("models.json")).unwrap()),
            Arc::new(WorkerPool::new(workers, envs)),
        );
        rt.set_rust_nodes(graft_publish::node);
        let seeds = Arc::new(JsonSeedState::in_memory());
        rt.set_seed_state(seeds.clone());
        Self {
            rt,
            registry,
            seeds,
            dir: dir.to_path_buf(),
        }
    }

    fn plan(&self, doc: &GraphDoc) -> Result<graft_compile::Plan, graft_graph::Diagnostics> {
        let files = InputDir::new(self.dir.join("inputs"));
        let folder = StdFolder::new(BankSource::new(Vec::new()));
        let (hashes, envs) = (self.rt.impl_hashes(), self.rt.environments());
        let opts = CompileOptions {
            targets: Targets::AllOutputs,
            inputs: BTreeMap::new(),
            set: Vec::new(),
            seeds: &self.seeds,
            run_index: 0,
            models: &NoModels,
            files: &files,
            folder: &folder,
            impl_hashes: &hashes,
            environments: &envs,
        };
        compile(doc, &*self.registry, &opts)
    }

    async fn run(&self, doc: &GraphDoc) -> JobSnapshot {
        let plan = self.plan(doc);
        let id = self.rt.enqueue(JobSpec {
            job: JobId::fresh(),
            title: doc.meta.title.clone(),
            compile: Box::new(move || plan),
            priority: 0,
            cache: CacheMode::Use,
            input_dir: Some(self.dir.join("inputs")),
            outputs_dir: None,
            batch: None,
        });
        self.rt.wait(&id).await.unwrap()
    }
}

fn files_holding(dir: &Path, needle: &str, found: &mut Vec<String>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            files_holding(&p, needle, found);
        } else if let Ok(bytes) = std::fs::read(&p)
            && pictures::contains(&bytes, needle)
        {
            found.push(p.display().to_string());
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_secret_reaches_the_server_and_nothing_else() {
    let server = Server::start(|req, _| match req.path.as_str() {
        "/api/comfyui/upload" => Reply::json(
            201,
            r#"{"deviationId": "dv_77", "status": "review", "message": "Uploaded"}"#,
        ),
        // A server that puts the key it was given into its error.
        _ => Reply::json(401, &format!(r#"{{"error": "invalid API key {KEY}"}}"#)),
    });
    let vars = Arc::new(MemoryVariables::default());
    vars.set_plain("ISEKAI_URL", &server.url());
    vars.set_secret("ISEKAI_KEY", KEY, &["127.0.0.1"]);
    graft_publish::install(vars.clone());

    let dir = std::env::temp_dir().join(format!("graft-publish-engine-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("inputs")).unwrap();
    std::fs::write(dir.join("inputs/pic.png"), pictures::png()).unwrap();
    let engine = Engine::new(&dir);
    let mut events = engine.rt.subscribe();

    // Run 1: the upload succeeds; JSON value reads the answer.
    let graph = upload_graph("/api/comfyui/upload");
    let ok = engine.run(&graph).await;
    assert!(ok.error.is_none(), "{:?}", ok.error);
    assert_eq!(server.count(), 1);
    let req = &server.requests()[0];
    assert_eq!(
        req.header("authorization"),
        Some(format!("Bearer {KEY}").as_str())
    );
    assert!(pictures::contains(
        &req.body,
        "name=\"tags\"\r\n\r\n[\"sea\",\"dusk\"]"
    ));
    assert!(
        !pictures::contains(&req.body, "PROMPT-MARK"),
        "the picture went with its metadata"
    );
    let shown = ok
        .outputs
        .iter()
        .find_map(|o| o.text.clone())
        .unwrap_or_default();
    assert_eq!(shown, "dv_77");

    // Run 2: the same upload again is skipped by the effects ledger.
    let again = engine.run(&graph).await;
    assert!(again.error.is_none(), "{:?}", again.error);
    assert_eq!(
        server.count(),
        1,
        "the ledger did not skip an upload that already succeeded"
    );
    assert_eq!(engine.rt.ledger().len(), 1);

    // Run 3: a refused upload stops the run with the server's message, the key replaced by its name.
    let refused = engine.run(&upload_graph("/api/echo")).await;
    let err = refused.error.clone().expect("the run fails");
    assert!(
        err.message.contains("answered 401") && err.message.contains("[ISEKAI_KEY]"),
        "{}",
        err.message
    );
    assert_eq!(server.count(), 2);

    // Nothing but the server saw the key.
    let mut seen = vec![graph.to_json_pretty()];
    for snap in [&ok, &again, &refused] {
        seen.push(serde_json::to_string(snap).unwrap());
        if let Some(m) = engine.rt.manifest(&snap.job) {
            seen.push(serde_json::to_string(&m).unwrap());
        }
    }
    seen.push(
        serde_json::to_string(
            &engine
                .rt
                .ledger()
                .iter()
                .map(|e| (&e.key, &e.outputs))
                .collect::<Vec<_>>(),
        )
        .unwrap(),
    );
    let mut n_events = 0;
    while let Ok(ev) = events.try_recv() {
        seen.push(format!("{ev:?}"));
        n_events += 1;
    }
    assert!(n_events > 10, "the run's events were read");
    for (i, text) in seen.iter().enumerate() {
        assert!(!text.contains(KEY), "the key is in record {i}: {text}");
    }
    let mut files = Vec::new();
    files_holding(&dir, KEY, &mut files);
    assert!(files.is_empty(), "the key is in {files:?}");
    engine.rt.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_secret_output_does_not_fit_a_text_input() {
    let dir = std::env::temp_dir().join(format!("graft-publish-typing-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let _guard = rt.enter();
    let engine = Engine::new(&dir);
    for (dst, port, out) in [
        ("graft.std@1.0/PreviewText", "text", "file"),
        ("graft.std@1.0/PreviewAny", "value", "file"),
        ("graft.std@1.0/StringConcat", "parts.0", "text"),
        ("graft.std@1.0/MakeList", "items.0", "list"),
        ("graft.std@1.0/HttpRequest", "url", "text"),
    ] {
        // Every node feeds a preview, so none is left out of the plan.
        let graph = doc(json!({
            "n_key": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "ISEKAI_KEY"}}},
            "n_dst": {"type": dst, "inputs": {port: {"from": "n_key:secret"}}},
            "n_end": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": format!("n_dst:{out}")}}},
        }));
        let diags = engine
            .plan(&graph)
            .err()
            .unwrap_or_else(|| panic!("{dst}.{port} took a Secret"));
        let text = format!("{diags:?}");
        assert!(text.contains("graft.secret"), "{dst}: {text}");
    }
    // A Secret into a Secret input compiles.
    let graph = doc(json!({
        "n_key": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "ISEKAI_KEY"}}},
        "n_send": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": "https://example.com"}, "auth": {"value": "bearer"}, "key": {"from": "n_key:secret"}}},
    }));
    assert!(engine.plan(&graph).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}
