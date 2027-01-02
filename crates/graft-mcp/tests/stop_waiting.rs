//! Stop on a run that waits for the Python setup question: the run ends at once and the question goes away, whoever
//! stopped it (the app, `graft run` attached to the app, an MCP client).

use graft_core::{
    Config, CoreError, EngineApi, GraphSource, LocalEngine, RunRequest, RunTargets,
    graph::{GraphDoc, Origin},
};
use graft_ipc::{IpcEngine, IpcServer};
use graft_mcp::{
    call::{Call, Caller},
    call_tool,
};
use serde_json::json;
use std::{path::PathBuf, sync::Arc, time::Duration};
use tokio::{sync::Notify, time::timeout};

const SOON: Duration = Duration::from_secs(20);

/// An app engine (it asks its user) with one plugin whose environment is not built.
struct Home {
    dir: PathBuf,
    engine: Arc<LocalEngine>,
}

impl Home {
    fn start(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("gs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let plugin = dir.join("packs/acme.wait");
        std::fs::create_dir_all(&plugin).unwrap();
        let manifest = json!({"manifest_version": 1, "name": "acme.wait", "version": "0.1.0", "title": "Wait",
            "license": "", "sdk": ">=0.1, <0.2", "manifest_hash": "",
            "environment": {"kind": "python", "python": "3.13", "group": "wait"},
            "nodes": [{"id": "Say", "version": "1.0", "title": "Say", "category": "test", "output_node": true,
                "inputs": [{"name": "text", "ty": "String", "default": "hi"}], "outputs": [],
                "implementations": [{"worker": "python", "entry": "acme.nodes:say"}]}]});
        std::fs::write(plugin.join("graft-plugin.json"), manifest.to_string()).unwrap();
        std::fs::write(plugin.join("pyproject.toml"), "[project]\nname = \"x\"\n").unwrap();
        std::fs::write(plugin.join("uv.lock"), "version = 1\n").unwrap();
        let config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("outputs"),
            plugin_dirs: vec![dir.join("packs")],
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, false).unwrap();
        Self { dir, engine }
    }

    async fn questions(&self, count: usize) {
        timeout(SOON, async {
            while self.engine.pending_approvals().len() != count {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{count} questions: {:?}", self.engine.pending_approvals()));
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn graph() -> GraphDoc {
    serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": "w",
        "nodes": {"n": {"type": "acme.wait@1.0/Say", "inputs": {}}}}))
    .unwrap()
}

fn request(origin: Origin) -> RunRequest {
    RunRequest {
        source: GraphSource::graph(graph()),
        inputs: Default::default(),
        set: Vec::new(),
        targets: RunTargets::AllOutputs,
        count: 1,
        priority: 0,
        approvals: Vec::new(),
        cache: Default::default(),
        hold: Default::default(),
        values: Default::default(),
        origin,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_stopped_at_the_setup_question_ends_and_takes_the_question_back() {
    let home = Home::start("app");
    // The app: its Stop drops the call it made.
    let engine = home.engine.clone();
    let run = tokio::spawn(async move { engine.run(request(Origin::Ui)).await });
    home.questions(1).await;
    assert!(home.engine.has_waiting_runs());
    run.abort();
    home.questions(0).await;
    assert!(!home.engine.has_waiting_runs());

    // A run another client asked for, stopped with the app's Stop: it is told so.
    let engine = home.engine.clone();
    let run = tokio::spawn(async move { engine.run(request(Origin::Cli)).await });
    home.questions(1).await;
    home.engine.stop_waiting_runs();
    let refused = timeout(SOON, run).await.unwrap().unwrap().unwrap_err();
    assert!(
        matches!(&refused, CoreError::Denied { reason } if reason.contains("stopped")),
        "{refused:?}"
    );
    home.questions(0).await;
}

/// `graft run` and `graft mcp` attached to the app: the call they drop is dropped in the app too.
#[tokio::test(flavor = "multi_thread")]
async fn an_attached_client_that_gives_up_takes_its_question_back() {
    let home = Home::start("ipc");
    let server = IpcServer::serve(home.engine.clone(), home.dir.join("data"))
        .await
        .unwrap();
    let client = Arc::new(
        IpcEngine::connect(&home.dir.join("data"), "test")
            .await
            .unwrap()
            .expect("the app listens"),
    );
    let caller = client.clone();
    let run = tokio::spawn(async move { caller.run(request(Origin::Cli)).await });
    home.questions(1).await;
    run.abort();
    home.questions(0).await;
    // The connection is as good as before.
    assert!(client.list_documents().await.unwrap().is_empty());
    server.shutdown().await;
}

#[derive(Default)]
struct Client {
    stop: Notify,
}

#[async_trait::async_trait]
impl Caller for Client {
    fn name(&self) -> String {
        "client".into()
    }
    fn wants_progress(&self) -> bool {
        false
    }
    async fn progress(&self, _: f64, _: Option<f64>, _: String) {}
    async fn cancelled(&self) {
        self.stop.notified().await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_mcp_run_ends_at_the_setup_question() {
    let home = Home::start("mcp");
    let engine: Arc<dyn EngineApi> = home.engine.clone();
    let caller = Arc::new(Client::default());
    let call = {
        let caller = caller.clone();
        tokio::spawn(async move {
            let call = Call {
                engine: &engine,
                caller: &*caller,
                attached: true,
                doc: None,
                turn: None,
                assets: &graft_mcp::assets::Access::default(),
            };
            let graph = serde_json::to_value(graph()).unwrap();
            let args = json!({"graph": graph}).as_object().cloned();
            match call_tool(&call, "run", args).await.expect("a tool") {
                Ok(reply) | Err(reply) => (
                    reply.is_error,
                    serde_json::to_value(&reply.content[0]).unwrap(),
                ),
            }
        })
    };
    home.questions(1).await;
    caller.stop.notify_one();
    let (error, said) = timeout(SOON, call).await.unwrap().unwrap();
    assert!(error && said.to_string().contains("cancelled"), "{said}");
    home.questions(0).await;
}
