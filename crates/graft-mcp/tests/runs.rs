//! Runs as an agent sees and steers them: lists, other values, logs, and the user's yes before anything of theirs is
//! cancelled or put behind, whichever way the agent goes.

use graft_core::{
    ApprovalDecision, ApprovalKind, Config, CoreError, EngineApi, GraphSource, JobId, JobStatus,
    LocalEngine, QueueAction, RunRequest, RunsQuestion, graph::Origin,
};
use graft_ipc::{AGENT_CLIENT, IpcEngine, IpcServer};
use graft_mcp::{
    assets::Access,
    call::{Call, Caller},
    call_tool,
};
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc, time::Duration};
use tokio::{sync::Notify, time::timeout};

const SOON: Duration = Duration::from_secs(30);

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

struct Home {
    dir: PathBuf,
    engine: Arc<LocalEngine>,
    client: Client,
    seen: Access,
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn graph(text: &str) -> Value {
    json!({"format": "graft.graph", "version": 1, "id": "w", "meta": {"title": text}, "nodes": {
        "join": {"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"value": text}, "parts.1": {"value": "!"}}},
        "n": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "join:text"}}}}})
}

impl Home {
    /// An app, which asks its user. Its queue stands still.
    async fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("gr-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("outputs"),
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, false).unwrap();
        engine.queue(QueueAction::Pause, Origin::Ui).await.unwrap();
        Home {
            dir,
            engine,
            client: Client::default(),
            seen: Access::default(),
        }
    }

    async fn call(&self, tool: &str, args: Value) -> (bool, Value) {
        let engine: Arc<dyn EngineApi> = self.engine.clone();
        let call = Call {
            engine: &engine,
            caller: &self.client,
            attached: true,
            doc: None,
            turn: None,
            assets: &self.seen,
        };
        let reply = timeout(SOON, call_tool(&call, tool, args.as_object().cloned()));
        let (Ok(reply) | Err(reply)) = reply.await.expect("an answer").expect("a tool");
        let block = serde_json::to_value(&reply.content[0]).unwrap();
        let text = block["text"].as_str().unwrap().to_owned();
        let value = serde_json::from_str(&text).unwrap_or(Value::String(text));
        (reply.is_error, value)
    }

    /// Runs of the user.
    async fn theirs(&self, count: u32) -> Vec<JobId> {
        let request = RunRequest {
            source: GraphSource::graph(serde_json::from_value(graph("theirs")).unwrap()),
            inputs: Default::default(),
            set: Vec::new(),
            targets: Default::default(),
            count,
            priority: 0,
            approvals: Vec::new(),
            cache: Default::default(),
            hold: Default::default(),
            values: Default::default(),
            origin: Origin::Ui,
        };
        self.engine.run(request).await.unwrap()
    }

    /// Runs of the agent.
    async fn mine(&self, args: Value) -> Vec<String> {
        let mut all = json!({"graph": graph("mine"), "wait": false});
        all.as_object_mut()
            .unwrap()
            .extend(args.as_object().unwrap().clone());
        let (error, said) = self.call("run", all).await;
        assert!(!error, "{said}");
        serde_json::from_value(said["job_ids"].clone()).unwrap()
    }

    async fn question(&self) -> graft_core::ApprovalRequest {
        timeout(SOON, async {
            loop {
                if let Some(req) = self.engine.pending_approvals().pop() {
                    return req;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("a question")
    }

    /// `what`, and the answer to the question it raises.
    async fn answered<T>(
        &self,
        yes: bool,
        what: impl Future<Output = T>,
    ) -> (T, RunsQuestion, u32) {
        let user = async {
            let req = self.question().await;
            let decision = match yes {
                true => ApprovalDecision::Approved { remember: false },
                false => ApprovalDecision::Denied { reason: None },
            };
            self.engine.resolve_approval(&req.id, decision);
            match req.kind {
                ApprovalKind::Runs { action, count, .. } => (action, count),
                other => panic!("{other:?}"),
            }
        };
        let (done, (action, count)) = tokio::join!(what, user);
        (done, action, count)
    }

    fn status(&self, job: &str) -> JobStatus {
        self.engine.job_snapshot(&JobId(job.into())).unwrap().status
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn each_way_to_cancel_or_overtake_a_run_of_the_user_asks_them() {
    let home = Home::new("ways").await;
    let theirs = home.theirs(3).await;
    let first = theirs[0].0.as_str();
    let mine = home.mine(json!({"count": 2})).await;
    let batch = format!("batch:{first}");

    let ways = [
        (
            "cancel_job",
            json!({"job_id": first}),
            RunsQuestion::Cancel,
            1,
        ),
        (
            "queue",
            json!({"action": "cancel", "jobs": [first]}),
            RunsQuestion::Cancel,
            1,
        ),
        (
            "queue",
            json!({"action": "cancel", "jobs": [batch, mine[0]]}),
            RunsQuestion::Cancel,
            3,
        ),
        (
            "queue",
            json!({"action": "first", "jobs": [mine[1]]}),
            RunsQuestion::First,
            3,
        ),
    ];
    for (tool, args, action, count) in &ways {
        let (said, asked, of) = home.answered(false, home.call(tool, args.clone())).await;
        assert!(said.0, "{args}: {said:?}");
        assert_eq!((asked, of), (*action, *count), "{args}");
    }
    for job in theirs.iter().map(|j| &j.0).chain(&mine) {
        assert_eq!(home.status(job), JobStatus::Queued);
    }
    // Given up while the user is asked: the question goes, and nothing is done.
    let give_up = async {
        home.question().await;
        home.client.stop.notify_one();
    };
    let (said, ()) = tokio::join!(home.call("cancel_job", json!({"job_id": first})), give_up);
    assert!(
        said.0 && home.engine.pending_approvals().is_empty(),
        "{said:?}"
    );
    // To wait for a run of the user and give that up leaves it alone too.
    let wait = home.call("job_status", json!({"job_id": first, "wait": true}));
    let give_up = async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        home.client.stop.notify_one();
    };
    let (said, ()) = tokio::join!(wait, give_up);
    assert!(said.0 && said.1.to_string().contains("go on"), "{said:?}");
    assert_eq!(home.status(first), JobStatus::Queued);

    let (said, ..) = home
        .answered(true, home.call("cancel_job", json!({"job_id": first})))
        .await;
    assert_eq!(said, (false, json!({})));
    assert_eq!(home.status(first), JobStatus::Cancelled);
    // Its own go without a word.
    let (error, said) = home.call("cancel_job", json!({"job_id": mine[0]})).await;
    assert!(!error && said == json!({}), "{said}");
    let (error, said) = home.call("queue", json!({"action": "cancel"})).await;
    assert!(!error && said["jobs"] == json!([mine[1]]), "{said}");
    let (error, _) = home.call("cancel_job", json!({"job_id": "j0"})).await;
    assert!(error);
}

/// A `graft mcp` of a release before knows only the plain call: the app asks for it.
#[tokio::test(flavor = "multi_thread")]
async fn an_attached_agent_cannot_cancel_a_run_of_the_user_by_the_old_call() {
    let home = Home::new("old").await;
    let data = home.dir.join("data");
    let server = IpcServer::serve(home.engine.clone(), data.clone())
        .await
        .unwrap();
    let connect = async |label| {
        IpcEngine::connect(&data, label)
            .await
            .unwrap()
            .expect("the app listens")
    };
    let theirs = home.theirs(2).await;
    let agent = connect(AGENT_CLIENT).await;
    let (said, asked, count) = home.answered(false, agent.cancel(theirs[0].clone())).await;
    assert!(matches!(said, Err(CoreError::Denied { .. })), "{said:?}");
    assert_eq!((asked, count), (RunsQuestion::Cancel, 1));
    assert_eq!(home.status(&theirs[0].0), JobStatus::Queued);
    let (said, ..) = home.answered(true, agent.cancel(theirs[0].clone())).await;
    said.unwrap();
    assert_eq!(home.status(&theirs[0].0), JobStatus::Cancelled);
    // `graft run` is the user.
    let cli = connect("graft run").await;
    cli.cancel(theirs[1].clone()).await.unwrap();
    assert_eq!(home.status(&theirs[1].0), JobStatus::Cancelled);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_sweep_is_listed_read_and_told_apart() {
    let home = Home::new("sweep").await;
    let sets = json!([{"join:parts.1": "a"}, {"join:parts.1": "b"}]);
    let jobs = home
        .mine(json!({"sets": sets, "targets": ["join:text"]}))
        .await;
    let (_, said) = home.call("queue", json!({"action": "list"})).await;
    assert_eq!(said["batches"][0]["total"], 2, "{said}");
    assert_eq!(
        (&said["batches"][0]["waiting"], &said["batches"][0]["by"]),
        (&json!(2), &json!("client"))
    );
    home.engine
        .queue(QueueAction::Resume, Origin::Ui)
        .await
        .unwrap();
    for (job, last) in jobs.iter().zip(["a", "b"]) {
        let (_, end) = home
            .call("job_status", json!({"job_id": job, "wait": true}))
            .await;
        assert_eq!(end["status"], "succeeded", "{end}");
        assert_eq!(end["outputs"][0]["text"], format!("mine{last}"), "{end}");
        assert_eq!(end["outputs"][0]["node"], "join");
    }
    let batch = format!("batch:{}", jobs[0]);
    let (_, said) = home
        .call("queue", json!({"action": "list", "jobs": [batch]}))
        .await;
    assert_eq!(said["runs"][1]["values"]["join:parts.1"], "a", "{said}");
    let (error, log) = home
        .call("job_status", json!({"job_id": jobs[0], "log": 20}))
        .await;
    assert!(!error && log["status"] == "succeeded", "{log}");
    let (error, said) = home
        .call(
            "run",
            json!({"graph": graph("x"), "sets": [{"join:parts.1": "a"}, {"no:text": 1}]}),
        )
        .await;
    assert!(error && said.to_string().contains("set 2"), "{said}");
}
