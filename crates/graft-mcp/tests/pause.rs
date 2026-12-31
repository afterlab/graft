//! The queue as an agent meets it: it can pause and resume, but not end a pause the user made, and a call that waits for
//! a run is answered when that run waits for the user.

use graft_core::{
    Config, EngineApi, JobStatus, LocalEngine, PauseReason, QueueAction, graph::Origin,
};
use graft_mcp::{
    call::{Call, Caller},
    call_tool,
};
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc, time::Duration};

struct Client;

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
        std::future::pending().await
    }
}

struct Home {
    dir: PathBuf,
    engine: Arc<LocalEngine>,
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Home {
    async fn call(&self, tool: &str, args: Value) -> (bool, Value) {
        let engine: Arc<dyn EngineApi> = self.engine.clone();
        let call = Call {
            engine: &engine,
            caller: &Client,
            attached: true,
            doc: None,
            turn: None,
            assets: &graft_mcp::assets::Access::default(),
        };
        let reply = call_tool(&call, tool, args.as_object().cloned());
        let reply = tokio::time::timeout(Duration::from_secs(20), reply);
        let (Ok(reply) | Err(reply)) = reply.await.expect("an answer").expect("a tool");
        let block = serde_json::to_value(&reply.content[0]).unwrap();
        let text = block["text"].as_str().unwrap().to_owned();
        let value = serde_json::from_str(&text).unwrap_or(Value::String(text));
        (reply.is_error, value)
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_is_told_of_a_pause_and_leaves_the_users_alone() {
    let dir = std::env::temp_dir().join(format!("graft-pause-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    let home = Home { dir, engine };
    let ask = |action: QueueAction| home.engine.queue(action, Origin::Ui);

    // Its own pause: on and off.
    let (error, said) = home.call("queue", json!({"action": "pause"})).await;
    assert!(!error && said["paused"]["reason"] == "agent", "{said}");
    let (error, said) = home.call("queue", json!({"action": "resume"})).await;
    assert!(!error && said["paused"].is_null(), "{said}");

    // The user pauses: a run that waits is answered, and stays in the queue.
    ask(QueueAction::Pause).await.unwrap();
    let graph = json!({"format": "graft.graph", "version": 1, "id": "w", "nodes": {
        "n": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": "a"}}}}});
    let (error, said) = home
        .call("run", json!({"graph": graph, "wait": true}))
        .await;
    assert!(!error && said["status"] == "queued", "{said}");
    let why = said["jobs"][0]["paused"].as_str().unwrap();
    assert!(why.starts_with("Paused by the user"), "{why}");
    for action in ["resume", "pause"] {
        let (error, _) = home.call("queue", json!({"action": action})).await;
        assert_eq!(error, action == "resume");
    }
    let state = ask(QueueAction::Status).await.unwrap();
    assert_eq!(state.paused.unwrap().reason, PauseReason::User);
    assert_eq!((state.running, state.waiting), (0, 1));

    // They resume, and it runs.
    assert!(ask(QueueAction::Resume).await.unwrap().paused.is_none());
    let job = graft_core::JobId(said["job_ids"][0].as_str().unwrap().to_owned());
    let (_, end) = home
        .call("job_status", json!({"job_id": job.0, "wait": true}))
        .await;
    assert_eq!(end["status"], "succeeded", "{end}");
    assert_eq!(
        home.engine.job_snapshot(&job).unwrap().status,
        JobStatus::Succeeded
    );
}
