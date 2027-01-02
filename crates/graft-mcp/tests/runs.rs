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

fn plain(name: &str, inputs: Value) -> Value {
    json!({"type": format!("graft.std@1.0/{name}"), "inputs": inputs})
}

/// Eight drawn digits.
fn draw(seed: Value) -> Value {
    plain(
        "Wildcard",
        json!({"text": {"value": "{0|1|2|3|4|5|6|7|8|9}".repeat(8)}, "seed": seed}),
    )
}

/// A workflow that joins `from` with a word and shows it.
fn drawn(name: &str, from: &str, mut nodes: Value, subgraphs: Value) -> Value {
    nodes["join"] = plain(
        "StringConcat",
        json!({"parts.0": {"from": from}, "parts.1": {"value": "-"}}),
    );
    nodes["show"] = plain("PreviewText", json!({"text": {"from": "join:text"}}));
    json!({"format": "graft.graph", "version": 1, "id": format!("g-{name}"), "meta": {"title": name}, "nodes": nodes, "subgraphs": subgraphs})
}

impl Home {
    async fn open(&self, graph: &Value) -> String {
        let path = self
            .dir
            .join(format!("{}.graft", graph["id"].as_str().unwrap()));
        std::fs::write(&path, graph.to_string()).unwrap();
        let (error, said) = self.call("open_graph", json!({"path": path})).await;
        assert!(!error, "{said}");
        said["doc"].as_str().unwrap().to_owned()
    }

    async fn ran(&self, args: Value) -> Vec<JobId> {
        let (error, said) = self.call("run", args).await;
        assert!(!error, "{said}");
        let jobs: Vec<String> = serde_json::from_value(said["job_ids"].clone()).unwrap();
        let jobs: Vec<JobId> = jobs.into_iter().map(JobId).collect();
        for job in &jobs {
            let end = timeout(SOON, self.engine.wait_job(job)).await.unwrap();
            assert_eq!(end.unwrap().status, JobStatus::Succeeded);
        }
        jobs
    }

    async fn looked(&self, of: &str) -> Value {
        let (error, said) = self.call("view_result", json!({"of": [of]})).await;
        assert!(!error, "{said}");
        said["results"][0].clone()
    }
}

/// A random seed, three sets, one is chosen: its edits give the workflow its values and its seed, and the next run is that
/// result, from the cache. Wherever the seed stands, only that input changes.
#[tokio::test(flavor = "multi_thread")]
async fn the_result_that_is_taken_over_is_the_one_the_next_run_gives() {
    let home = Home::new("chosen").await;
    home.engine
        .queue(QueueAction::Resume, Origin::Ui)
        .await
        .unwrap();
    let random = json!({"value": {"mode": "random", "value": 0}});
    let sub = |seed: Value, inputs: Value| {
        json!({"sg_1": {"title": "s", "inputs": inputs, "nodes": {"pick": draw(seed)},
        "outputs": [{"name": "text", "type": "String", "from": "pick:text"}]}})
    };
    let call = |inputs: Value| json!({"one": {"type": "@sub/sg_1", "inputs": inputs}});
    let given = json!([{"name": "seed", "type": "Seed"}]);
    let by_itself =
        json!([{"name": "seed", "type": "Seed", "default": {"mode": "random", "value": 0}}]);
    let cases = [
        (
            drawn(
                "input",
                "pick:text",
                json!({"pick": draw(random.clone())}),
                json!({}),
            ),
            ("root", "pick:seed"),
        ),
        (
            drawn(
                "default",
                "pick:text",
                json!({"pick": plain("Wildcard", json!({"text": {"value": "{1|2|3|4}".repeat(12)}}))}),
                json!({}),
            ),
            ("root", "pick:seed"),
        ),
        (
            drawn(
                "node",
                "pick:text",
                json!({"seed": plain("Seed", json!({"seed": random})), "pick": draw(json!({"from": "seed:seed"}))}),
                json!({}),
            ),
            ("root", "seed:seed"),
        ),
        (
            drawn(
                "inside",
                "one:text",
                call(json!({})),
                sub(random.clone(), json!([])),
            ),
            ("sg_1", "pick:seed"),
        ),
        (
            drawn(
                "given",
                "one:text",
                call(json!({"seed": random})),
                sub(json!({"from": "$in:seed"}), given),
            ),
            ("root", "one:seed"),
        ),
        (
            drawn(
                "unset",
                "one:text",
                call(json!({})),
                sub(json!({"from": "$in:seed"}), by_itself),
            ),
            ("root", "one:seed"),
        ),
    ];
    for (graph, (scope, to)) in cases {
        let title = graph["meta"]["title"].as_str().unwrap();
        let doc = home.open(&graph).await;
        let sets = json!([{"join:parts.1": "a"}, {"join:parts.1": "b"}, {"join:parts.1": "c"}]);
        let jobs = home.ran(json!({"doc": doc, "sets": sets})).await;
        let chosen = home.looked(&jobs[1].0).await;
        let seed = chosen["seeds"]
            .as_object()
            .unwrap()
            .values()
            .next()
            .unwrap();
        let op = |scope: &str, to: &str, value: Value| json!({"op": "set_input", "scope": scope, "to": to, "value": value});
        let fixed = json!({"mode": "fixed", "value": seed});
        assert_eq!(
            chosen["take_over"],
            json!([
                op("root", "join:parts.1", json!("b")),
                op(scope, to, fixed.clone())
            ]),
            "{title}"
        );
        assert!(chosen.get("not_taken").is_none(), "{title}: {chosen}");
        let before = json!(
            home.engine
                .get_graph(graft_core::DocId(doc.clone()))
                .await
                .unwrap()
                .1
        );
        let take = json!({"doc": doc, "ops": chosen["take_over"]});
        let (error, said) = home.call("edit_graph", take).await;
        assert!(!error, "{title}: {said}");
        let after = json!(
            home.engine
                .get_graph(graft_core::DocId(doc.clone()))
                .await
                .unwrap()
                .1
        );
        let mut wanted = before;
        let (node, port) = to.split_once(':').unwrap();
        let nodes = match scope {
            "root" => &mut wanted["nodes"],
            sub => &mut wanted["subgraphs"][sub]["nodes"],
        };
        nodes[node]["inputs"][port] = json!({"value": fixed});
        wanted["nodes"]["join"]["inputs"]["parts.1"] = json!({"value": "b"});
        assert_eq!(after["nodes"], wanted["nodes"], "{title}");
        assert_eq!(after["subgraphs"], wanted["subgraphs"], "{title}");

        let next = home.ran(json!({"doc": doc})).await.remove(0);
        let again = home.looked(&next.0).await;
        assert_eq!(again["text"]["text"], chosen["text"]["text"], "{title}");
        assert_eq!(again["seeds"], chosen["seeds"], "{title}");
        let end = home.engine.job_snapshot(&next).unwrap();
        // The others are worked out before the run.
        assert_eq!(
            json!(end.nodes["show"])["state"],
            "cached",
            "{title}: {:?}",
            end.nodes
        );
    }
}

/// A run without values has its seed to take over; what no edit can give is said, and nothing is made up.
#[tokio::test(flavor = "multi_thread")]
async fn what_cannot_be_taken_over_is_said() {
    let home = Home::new("not-taken").await;
    home.engine
        .queue(QueueAction::Resume, Origin::Ui)
        .await
        .unwrap();
    let random = json!({"value": {"mode": "random", "value": 0}});
    let graph = drawn(
        "plain",
        "pick:text",
        json!({"pick": draw(random.clone())}),
        json!({}),
    );
    let jobs = home.ran(json!({"graph": graph, "count": 2})).await;
    let one = home.looked(&jobs[0].0).await;
    assert_eq!(one["take_over"][0]["value"]["value"], one["seeds"]["pick"]);

    // No seed: the values alone, and not a word about seeds.
    let graph = drawn(
        "none",
        "word:text",
        json!({"word": plain("StringConcat", json!({"parts.0": {"value": "x"}}))}),
        json!({}),
    );
    let jobs = home
        .ran(json!({"graph": graph, "sets": [{"join:parts.1": "a"}]}))
        .await;
    let one = home.looked(&jobs[0].0).await;
    assert_eq!(one["take_over"].as_array().unwrap().len(), 1);
    assert!(one.get("not_taken").is_none());

    // A subgraph takes it as a number: so does the edit.
    let inside = json!({"sg_1": {"title": "s", "inputs": [{"name": "n", "type": "Int"}], "nodes": {"pick": draw(json!({"from": "$in:n"}))},
        "outputs": [{"name": "text", "type": "String", "from": "pick:text"}]}});
    let nodes = json!({"one": {"type": "@sub/sg_1", "inputs": {"n": {"value": 5}}}});
    let graph = drawn("number", "one:text", nodes, inside);
    let jobs = home.ran(json!({"graph": graph})).await;
    let one = home.looked(&jobs[0].0).await;
    assert_eq!(
        one["take_over"],
        json!([{"op": "set_input", "scope": "root", "to": "one:n", "value": 5}])
    );

    // A number decides it over a wire.
    let nodes = json!({"number": plain("Int", json!({"value": {"value": 4}})), "pick": draw(json!({"from": "number:value"}))});
    let graph = drawn("linked", "pick:text", nodes, json!({}));
    let jobs = home
        .ran(json!({"graph": graph, "sets": [{"join:parts.1": "a"}]}))
        .await;
    let one = home.looked(&jobs[0].0).await;
    assert_eq!(one["take_over"].as_array().unwrap().len(), 1);
    assert_eq!(
        one["not_taken"],
        json!(["the seed of pick: number:value decides it"])
    );

    // Two calls of one subgraph drew one each: its input holds one for both. The value in it is taken over.
    let inside = json!({"sg_1": {"title": "s", "inputs": [], "nodes": {"pick": draw(random), "more": plain("StringConcat", json!({"parts.0": {"from": "pick:text"}, "parts.1": {"value": ""}}))},
        "outputs": [{"name": "text", "type": "String", "from": "more:text"}]}});
    let call = json!({"type": "@sub/sg_1", "inputs": {}});
    let nodes = json!({"one": call, "two": call, "both": plain("StringConcat", json!({"parts.0": {"from": "one:text"}, "parts.1": {"from": "two:text"}}))});
    let graph = drawn("twice", "both:text", nodes, inside);
    let jobs = home
        .ran(json!({"graph": graph, "sets": [{"sg_1/more:parts.1": "!"}]}))
        .await;
    let one = home.looked(&jobs[0].0).await;
    assert_eq!(
        one["take_over"],
        json!([{"op": "set_input", "scope": "sg_1", "to": "more:parts.1", "value": "!"}])
    );
    let not = one["not_taken"][0].as_str().unwrap();
    assert!(
        not.contains("one/pick") && not.contains("two/pick") && not.contains("pick:seed"),
        "{not}"
    );
}

/// A run without a result says how it stands, in words that are true.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_without_a_result_says_why() {
    let home = Home::new("why").await;
    let why = async |of: &str| {
        let (error, said) = home.call("view_result", json!({"of": [of]})).await;
        assert!(error, "{said}");
        said.as_str().unwrap().to_owned()
    };
    let mine = home.mine(json!({"count": 2})).await;
    assert!(
        why(&mine[0])
            .await
            .contains("made nothing yet: it waits in the queue")
    );
    home.call("cancel_job", json!({"job_id": mine[0]})).await;
    assert!(
        why(&mine[0])
            .await
            .contains("made nothing: it was cancelled")
    );
    home.engine
        .queue(QueueAction::Resume, Origin::Ui)
        .await
        .unwrap();

    std::fs::write(
        home.dir.join("tri.obj"),
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    )
    .unwrap();
    let mesh = plain(
        "Remesh",
        json!({"file": {"value": {"path": home.dir.join("tri.obj")}}}),
    );
    let word = plain("StringConcat", json!({"parts.0": {"value": "/x"}}));
    let send = plain(
        "HttpRequest",
        json!({"url": {"value": "http://127.0.0.1:9"}, "path": {"from": "word:text"}, "method": {"value": "GET"}, "body": {"value": "none"}}),
    );
    let graph = |nodes: Value| json!({"format": "graft.graph", "version": 1, "id": "h", "meta": {"title": "h"}, "nodes": nodes});
    let hold = json!(["requests", "files"]);
    let held = home
        .ran(json!({"graph": graph(json!({"mesh": mesh, "word": word, "send": send})), "hold": hold}))
        .await;
    let said = why(&held[0].0).await;
    assert!(
        !said.contains("nothing yet") && !said.contains("succeeded"),
        "{said}"
    );
    assert!(
        said.contains("saving was held, as the run asked (mesh)"),
        "{said}"
    );
    assert!(
        said.contains("sending was held, as the run asked (send)"),
        "{said}"
    );
    assert!(said.contains("target node:port, here word:text"), "{said}");

    // Another node of it has a preview: the held one still says why it has none.
    let show = plain("PreviewText", json!({"text": {"from": "word:text"}}));
    let held = home
        .ran(json!({"graph": graph(json!({"mesh": mesh, "word": word, "show": show})), "hold": hold}))
        .await;
    let said = why(&format!("{}/mesh", held[0].0)).await;
    assert!(
        said.contains("saving was held") && said.contains("show"),
        "{said}"
    );

    let other = home
        .ran(json!({"graph": graph(json!({"word": word, "show": show})), "targets": ["word"]}))
        .await;
    let said = why(&other[0].0).await;
    assert!(said.contains("is done and gave no result"), "{said}");

    let missing = plain("Variable", json!({"name": {"value": "NOT_SET_ANYWHERE"}}));
    let mut send = send.clone();
    send["inputs"]["key"] = json!({"from": "key:secret"});
    let args =
        json!({"graph": graph(json!({"key": missing, "word": word, "send": send})), "hold": hold});
    let (_, said) = home.call("run", args).await;
    let job = said["job_ids"][0].as_str().unwrap().to_owned();
    home.engine.wait_job(&JobId(job.clone())).await.unwrap();
    let said = why(&job).await;
    assert!(
        said.contains("made nothing: it failed") && said.contains("NOT_SET_ANYWHERE"),
        "{said}"
    );
}
