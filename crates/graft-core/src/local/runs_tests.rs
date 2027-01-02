//! What an agent may do with runs, its own and the user's, and with which question. The runs ask a small web server, which
//! can let them wait.

use super::*;
use crate::{
    ApprovalDecision, ApprovalKind, Config, EngineApi as _, GraphSource, RunRequest,
    local::LocalEngine,
};
use graft_graph::GraphDoc;
use serde_json::{Value, json};
use std::{
    io::{Read as _, Write as _},
    net::TcpListener,
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicU16, Ordering},
    },
    time::Duration,
};

/// A folder, an engine in it, and a server that answers with `status` (0: not before it changes).
pub(in crate::local) struct Home {
    dir: PathBuf,
    pub engine: Arc<LocalEngine>,
    pub url: String,
    status: Arc<AtomicU16>,
    asked: Arc<Mutex<Vec<String>>>,
}

impl Home {
    /// `app`: it asks its user; else there is nobody to ask.
    pub fn new(name: &str, app: bool) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-runs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("outputs")).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (status, asked) = (
            Arc::new(AtomicU16::new(200)),
            Arc::<Mutex<Vec<String>>>::default(),
        );
        let (now, paths) = (status.clone(), asked.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let (mut stream, now, paths) = (stream.unwrap(), now.clone(), paths.clone());
                std::thread::spawn(move || {
                    let mut head = [0; 4096];
                    let n = stream.read(&mut head).unwrap_or(0);
                    let head = String::from_utf8_lossy(&head[..n]).into_owned();
                    lock(&paths).push(head.split(' ').nth(1).unwrap_or_default().to_owned());
                    while now.load(Ordering::SeqCst) == 0 {
                        std::thread::sleep(Duration::from_millis(3));
                    }
                    let now = now.load(Ordering::SeqCst);
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {now} X\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                    );
                });
            }
        });
        let config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("outputs"),
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, !app).unwrap();
        Home {
            dir,
            engine,
            url,
            status,
            asked,
        }
    }

    pub fn answer_with(&self, status: u16) {
        self.status.store(status, Ordering::SeqCst);
    }

    /// The paths asked for since the last call.
    pub fn asked(&self) -> Vec<String> {
        std::mem::take(&mut *lock(&self.asked))
    }

    /// A workflow file with this graph.
    pub fn file(&self, request: &RunRequest) -> PathBuf {
        let GraphSource::Graph { graph, .. } = &request.source else {
            panic!("a graph")
        };
        let path = self.dir.join("workflow.graft");
        std::fs::write(&path, serde_json::to_vec(graph).unwrap()).unwrap();
        path
    }

    /// A file with something in it, and its path.
    pub fn some_file(&self, name: &str) -> PathBuf {
        let path = self.dir.join(name);
        std::fs::write(&path, b"something").unwrap();
        path
    }

    pub fn saved(&self) -> usize {
        std::fs::read_dir(self.dir.join("outputs")).unwrap().count()
    }

    /// A node that asks the server for `path`.
    pub fn send(&self, path: Value) -> Value {
        json!({"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": self.url}, "path": path,
            "method": {"value": "GET"}, "body": {"value": "none"}}})
    }

    /// Runs of a workflow that asks for `/<title>`.
    async fn queue(&self, title: &str, count: u32, origin: Origin) -> Vec<JobId> {
        let nodes = json!({"send": self.send(json!({"value": format!("/{title}")}))});
        let request = RunRequest {
            count,
            ..request(title, nodes, json!({}), origin)
        };
        // To queue them is not what these tests ask about.
        use crate::approval_policy::ApprovalMode;
        let set = |mode| std::mem::replace(&mut lock(&self.engine.policy).agent_actions, mode);
        let was = set(ApprovalMode::Allow);
        let jobs = self.engine.run(request).await.unwrap();
        set(was);
        jobs
    }

    async fn until(&self, what: &str, is: impl Fn(&LocalEngine) -> bool) {
        let wait = async {
            while !is(&self.engine) {
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
        };
        let done = tokio::time::timeout(Duration::from_secs(60), wait).await;
        done.unwrap_or_else(|_| panic!("not in time: {what}"));
    }

    /// Does `what` while the user answers the one question it raises. Gives the question too.
    pub async fn answered<T>(&self, yes: bool, what: impl Future<Output = T>) -> (T, ApprovalKind) {
        let user = async {
            self.until("a question", |e| !e.pending_approvals().is_empty())
                .await;
            let req = self.engine.pending_approvals().remove(0);
            self.engine.resolve_approval(
                &req.id,
                match yes {
                    true => ApprovalDecision::Approved { remember: false },
                    false => ApprovalDecision::Denied { reason: None },
                },
            );
            req.kind
        };
        let (done, kind) = tokio::join!(what, user);
        assert!(self.engine.pending_approvals().is_empty(), "one question");
        (done, kind)
    }

    async fn steer(&self, action: RunsAction, jobs: &[RunRef], by: Origin) -> Result<RunsChanged> {
        let control = RunsControl {
            action,
            jobs: jobs.to_vec(),
            state: None,
            origin: by,
        };
        self.engine.control_runs(control).await
    }

    fn status(&self, job: &JobId) -> JobStatus {
        self.engine.runtime.snapshot(job).unwrap().status
    }

    pub async fn end(&self, jobs: &[JobId]) -> Vec<graft_engine::JobSnapshot> {
        let mut all = Vec::new();
        for job in jobs {
            all.push(self.engine.wait_job(job).await.unwrap());
        }
        all
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        // Nobody waits for an answer any more.
        self.answer_with(200);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub(in crate::local) fn request(
    title: &str,
    nodes: Value,
    subgraphs: Value,
    origin: Origin,
) -> RunRequest {
    let graph = json!({"format": "graft.graph", "version": 1, "id": format!("g-{title}"),
        "meta": {"title": title}, "nodes": nodes, "subgraphs": subgraphs});
    RunRequest {
        source: GraphSource::graph(serde_json::from_value(graph).unwrap()),
        inputs: Default::default(),
        set: Vec::new(),
        targets: Default::default(),
        count: 1,
        priority: 0,
        approvals: Vec::new(),
        cache: Default::default(),
        hold: Default::default(),
        values: Default::default(),
        origin,
    }
}

pub(in crate::local) fn codex() -> Origin {
    Origin::Mcp {
        client: "Codex".into(),
    }
}

fn one(job: &JobId) -> RunRef {
    RunRef::Job(job.clone())
}

fn batch(jobs: &[JobId]) -> RunRef {
    RunRef::Batch(jobs[0].clone())
}

fn about(kind: &ApprovalKind) -> (RunsQuestion, u32, &str) {
    match kind {
        ApprovalKind::Runs {
            action,
            count,
            workflow,
        } => (*action, *count, workflow),
        other => panic!("{other:?}"),
    }
}

/// An agent's own runs go without a word, those of the user after their yes only, and not at all without a window.
#[tokio::test(flavor = "multi_thread")]
async fn runs_of_the_user_are_cancelled_only_after_their_yes() {
    let home = Home::new("cancel", true);
    home.engine.pause_queue(false);
    let mine = home.queue("mine", 2, codex()).await;
    let theirs = home.queue("theirs", 3, Origin::Ui).await;
    let cli = home.queue("cli", 1, Origin::Cli).await;

    let done = home
        .steer(RunsAction::Cancel, &[one(&mine[0])], codex())
        .await
        .unwrap();
    assert_eq!(done.jobs, mine[..1]);
    // No: nothing is cancelled, not even the agent's own.
    let all = [batch(&theirs), one(&cli[0]), one(&mine[1])];
    let (said, kind) = home
        .answered(false, home.steer(RunsAction::Cancel, &all, codex()))
        .await;
    assert!(matches!(said, Err(CoreError::Denied { .. })), "{said:?}");
    assert_eq!(about(&kind), (RunsQuestion::Cancel, 4, "theirs"));
    for job in theirs.iter().chain(&cli).chain(&mine[1..]) {
        assert_eq!(home.status(job), JobStatus::Queued);
    }
    // "Agent actions: allow" is no answer to this, and a yes is not kept.
    lock(&home.engine.policy).agent_actions = crate::approval_policy::ApprovalMode::Allow;
    for job in &theirs[..2] {
        let name = [one(job)];
        let (said, _) = home
            .answered(true, home.steer(RunsAction::Cancel, &name, codex()))
            .await;
        assert_eq!(said.unwrap().jobs, [job.clone()]);
        assert_eq!(home.status(job), JobStatus::Cancelled);
    }
    // What is over stays as it was, and is named.
    let done = home
        .steer(RunsAction::Cancel, &[one(&theirs[0])], codex())
        .await
        .unwrap();
    assert!(
        done.jobs.is_empty() && done.left[0].job == theirs[0],
        "{done:?}"
    );
    // Without names an agent means its own, and the user is not asked about theirs.
    let done = home.steer(RunsAction::Cancel, &[], codex()).await.unwrap();
    assert_eq!(done.jobs, mine[1..]);
    let done = home
        .steer(RunsAction::Cancel, &[batch(&theirs)], Origin::Ui)
        .await
        .unwrap();
    assert_eq!(done.jobs, theirs[2..]);
    let gone = home
        .steer(
            RunsAction::Cancel,
            &[RunRef::Batch(JobId("j0".into()))],
            codex(),
        )
        .await;
    assert!(matches!(gone, Err(CoreError::UnknownJob { .. })));
    assert!(home.asked().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_window_runs_of_the_user_stay() {
    let home = Home::new("headless", false);
    home.engine.pause_queue(false);
    let theirs = home.queue("theirs", 1, Origin::Cli).await;
    let mine = home.queue("mine", 1, codex()).await;
    for action in [RunsAction::Cancel, RunsAction::First] {
        let jobs = match action {
            RunsAction::First => &mine,
            _ => &theirs,
        };
        let said = home.steer(action, &[one(&jobs[0])], codex()).await;
        assert!(
            matches!(&said, Err(CoreError::Denied { reason }) if reason.contains("Only the user")),
            "{said:?}"
        );
    }
    assert_eq!(home.engine.runtime.queued(), [theirs, mine].concat());
}

/// The order changes as asked, and the user is asked when one of their runs would wait longer.
#[tokio::test(flavor = "multi_thread")]
async fn runs_go_first_in_the_order_given() {
    let home = Home::new("first", true);
    home.engine.pause_queue(false);
    let early = home.queue("early", 2, codex()).await;
    let theirs = home.queue("theirs", 2, Origin::Ui).await;
    let late = home.queue("late", 3, codex()).await;
    home.until("all wait", |e| e.runtime.queued().len() == 7)
        .await;
    let queued = || home.engine.runtime.queued();

    // Before its own runs only: nobody is asked.
    let done = home
        .steer(RunsAction::First, &[one(&early[1])], codex())
        .await
        .unwrap();
    assert_eq!(done.jobs, early[1..]);
    let order = [early[1].clone(), early[0].clone()];
    assert_eq!(queued()[..2], order);

    let some = [one(&late[2]), one(&late[0])];
    let (said, kind) = home
        .answered(false, home.steer(RunsAction::First, &some, codex()))
        .await;
    assert!(said.is_err());
    assert_eq!(about(&kind), (RunsQuestion::First, 2, "theirs"));
    assert_eq!(queued()[..2], order);
    let (said, _) = home
        .answered(true, home.steer(RunsAction::First, &some, codex()))
        .await;
    assert_eq!(said.unwrap().jobs, [late[2].clone(), late[0].clone()]);
    let now = [
        &late[2], &late[0], &early[1], &early[0], &theirs[0], &theirs[1], &late[1],
    ];
    assert_eq!(queued().iter().collect::<Vec<_>>(), now);
    // A run of the user is theirs to move too.
    let (said, kind) = home
        .answered(
            false,
            home.steer(RunsAction::First, &[one(&theirs[1])], codex()),
        )
        .await;
    assert!(said.is_err() && about(&kind).1 == 2, "{kind:?}");
}

/// Runs made again are runs of who asks: what sends is asked about, and nothing is sent before the answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_retry_sends_nothing_without_its_question() {
    let home = Home::new("retry", true);
    home.answer_with(500);
    let theirs = home.queue("theirs", 2, Origin::Ui).await;
    home.end(&theirs).await;
    assert_eq!(home.asked().len(), 2);
    home.answer_with(200);
    home.engine.resume_queue().await;

    // HttpRequest with GET has an effect that is asked about for agents.
    let all = [batch(&theirs)];
    let (said, kind) = home
        .answered(false, home.steer(RunsAction::Retry, &all, codex()))
        .await;
    assert!(
        said.is_err() && matches!(kind, ApprovalKind::SideEffect { .. }),
        "{said:?} {kind:?}"
    );
    assert!(home.asked().is_empty() && home.engine.runtime.runs().len() == 2);

    let (said, _) = home
        .answered(true, home.steer(RunsAction::Retry, &all, codex()))
        .await;
    let done = said.unwrap();
    assert_eq!((done.jobs.clone(), done.new.len()), (theirs.clone(), 2));
    let ends = home.end(&done.new).await;
    assert!(ends.iter().all(|s| s.status == JobStatus::Succeeded));
    let page = home.engine.list_runs(RunQuery::default()).await.unwrap();
    assert_eq!(page.batches[0].by.as_deref(), Some("Codex"));
    // The batch is made again once; a run that is named, whenever it is named.
    let again = home.steer(RunsAction::Retry, &all, codex()).await.unwrap();
    assert!(again.jobs.is_empty() && again.new.is_empty(), "{again:?}");
    let named = home
        .steer(RunsAction::Retry, &[one(&done.new[0])], codex())
        .await
        .unwrap();
    assert_eq!(named.left[0].why, "it did not fail");
    let (said, _) = home
        .answered(
            true,
            home.steer(RunsAction::Retry, &[one(&theirs[1])], codex()),
        )
        .await;
    assert_eq!(said.unwrap().new.len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_list_has_batches_in_one_line_and_the_runs_that_are_asked_for() {
    let home = Home::new("list", false);
    home.engine.pause_queue(false);
    let long = home.queue("long", 1490, Origin::Ui).await;
    let single = home.queue("single", 1, codex()).await;
    let list = async |jobs: &[RunRef], state, limit| {
        let q = RunQuery {
            jobs: jobs.to_vec(),
            state,
            limit,
        };
        home.engine.list_runs(q).await.unwrap()
    };
    let all = list(&[], None, 20).await;
    assert_eq!((all.runs.len(), all.more), (1, 0));
    assert_eq!(
        (all.runs[0].job.clone(), all.runs[0].by.as_deref()),
        (single[0].clone(), Some("Codex"))
    );
    assert_eq!((all.batches[0].total, all.batches[0].waiting), (1490, 1490));
    assert_eq!(
        (all.queue.waiting, all.queue.paused.is_some()),
        (1491, true)
    );
    assert!(serde_json::to_string(&all).unwrap().len() < 2600);
    let of = list(&[batch(&long)], None, 20).await;
    assert_eq!((of.batches.len(), of.runs.len(), of.more), (1, 20, 1470));
    assert_eq!(of.runs[0].job, long[1489], "the newest first");
    let state = list(&[], Some(JobStatus::Queued), 3).await;
    assert_eq!(
        (state.batches.len(), state.runs.len(), state.more),
        (0, 3, 1488)
    );
    let done = home
        .steer(RunsAction::Cancel, &[batch(&long)], Origin::Cli)
        .await
        .unwrap();
    assert_eq!(done.jobs, long);
    let none = home.engine.list_runs(RunQuery {
        jobs: vec![one(&JobId("j0".into()))],
        ..Default::default()
    });
    assert!(matches!(none.await, Err(CoreError::UnknownJob { .. })));
}

/// The cause, the lines round it, and no home folder and no key.
#[tokio::test(flavor = "multi_thread")]
async fn the_log_of_a_run_is_short_and_clean() {
    let home = Home::new("log", false);
    home.answer_with(500);
    let job = home.queue("x", 1, Origin::Ui).await.remove(0);
    home.end(std::slice::from_ref(&job)).await;
    let log = home.engine.run_log(job.clone(), 50).await.unwrap();
    assert_eq!(log.status, JobStatus::Failed);
    assert_eq!(log.cause.unwrap().node.as_deref(), Some("send"));
    let none = home.engine.run_log(JobId("j0".into()), 50).await;
    assert!(matches!(none, Err(CoreError::UnknownJob { .. })));

    assert_eq!(window(200, None, 50), (150, 200));
    assert_eq!(window(200, Some(100), 60), (60, 120));
    assert_eq!(window(200, Some(5), 60), (0, 60));
    assert_eq!(window(10, Some(10), 60), (0, 10));
    assert_eq!(one_line("\n  \nfirst\nsecond"), "first");
    assert_eq!(one_line(&"ä".repeat(300)).chars().count(), ONE_LINE + 1);
}

/// A yes that is kept is for what it was given to: the sites and the files that go there.
#[tokio::test(flavor = "multi_thread")]
async fn a_remembered_yes_is_for_these_sites_and_files() {
    let home = Home::new("sites", true);
    let port = home.url.rsplit(':').next().unwrap().to_owned();
    let (one, two) = (home.url.clone(), format!("http://localhost:{port}"));
    let files = ["a.txt", "b.txt"].map(|name| {
        let path = home.dir.join(name);
        std::fs::write(&path, name).unwrap();
        path.display().to_string()
    });
    let flow = |url: Value, file: Option<&str>| {
        let mut send = json!({"type": "graft.std@1.0/HttpRequest", "inputs": {"url": url, "method": {"value": "GET"}}});
        if let Some(path) = file {
            send["inputs"]["method"] = json!({"value": "POST"});
            send["inputs"]["file"] = json!({"value": {"path": path}});
        }
        let mut graph = serde_json::to_value(GraphDoc::new("send")).unwrap();
        graph["nodes"] = json!({
            "a": {"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": {"value": &one}, "parts.1": {"value": "/x"}}},
            "send": send,
            "show": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "send:text"}}},
        });
        serde_json::from_value::<GraphDoc>(graph).unwrap()
    };
    // Runs it as an agent; the question if one came up, answered with a yes that is to be kept.
    let run = async |graph: GraphDoc| -> Option<Value> {
        let req = RunRequest {
            source: GraphSource::graph(graph),
            ..request("send", json!({}), json!({}), codex())
        };
        let engine = home.engine.clone();
        let going = tokio::spawn(async move { engine.run_jobs(req).await });
        let mut asked = None;
        while !going.is_finished() {
            for req in home.engine.pending_approvals() {
                let yes = ApprovalDecision::Approved { remember: true };
                home.engine.resolve_approval(&req.id, yes);
                assert!(asked.replace(json!(req.kind)).is_none(), "one question");
            }
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
        let jobs = going.await.unwrap().unwrap();
        home.end(&jobs).await;
        asked
    };
    let plain = |url: &str| flow(json!({"value": url}), None);

    let asked = run(plain(&one)).await.expect("a question");
    assert!(
        asked["sites"][0].as_str().unwrap().contains("127.0.0.1"),
        "{asked}"
    );
    assert!(
        run(plain(&one)).await.is_none(),
        "the same is not asked again"
    );
    assert!(
        run(plain(&format!("{one}/other"))).await.is_none(),
        "nor another page"
    );
    let asked = run(plain(&two)).await.expect("another site");
    assert!(
        asked["sites"][0].as_str().unwrap().contains("localhost"),
        "{asked}"
    );

    // What goes there is part of it.
    let [a, b] = files
        .each_ref()
        .map(|f| flow(json!({"value": &one}), Some(f)));
    let asked = run(a.clone()).await.expect("a file goes along");
    assert_eq!(asked["files"], json!([files[0]]));
    assert!(run(a).await.is_none());
    assert!(run(b).await.is_some(), "another file");

    // Where it goes only the run knows: asked each time.
    for _ in 0..2 {
        let asked = run(flow(json!({"from": "a:text"}), None)).await;
        assert_eq!(asked.expect("each time")["at_run"], true);
    }
    assert_eq!(home.engine.remembered_approvals().len(), 4);
}

/// What an earlier Graft remembered is still read, and a side effect it allowed anywhere is asked once more.
#[tokio::test(flavor = "multi_thread")]
async fn an_older_yes_to_a_side_effect_does_not_cover_a_site() {
    let home = Home::new("older-yes", true);
    let hash = |subject: &str| blake3::hash(subject.as_bytes()).to_hex().to_string();
    let entry = |kind: &str, subject: &str| json!({"kind": kind, "subject_hash": hash(subject), "summary": subject, "decided_at": "2026-12-01T00:00:00Z"});
    let all = json!({"version": 1, "approvals": [
        entry("side_effect", "graft.std@1.0/HttpRequest:network"), entry("install_plugin", "nice")]});
    let file = home.dir.join("data/approvals.json");
    std::fs::write(&file, all.to_string()).unwrap();
    assert_eq!(
        home.engine.remembered_approvals().len(),
        2,
        "both are listed"
    );
    assert!(home.engine.remembers(&ApprovalKind::InstallPlugin {
        name: "nice".into()
    }));
    let kind = json!({"kind": "side_effect", "node": "graft.std@1.0/HttpRequest", "effect": "network", "sites": ["site.example"]});
    let kind: ApprovalKind = serde_json::from_value(kind).unwrap();
    assert!(!home.engine.remembers(&kind));
    // The form of the command line names the node and the effect, as before.
    let grant: crate::ApprovalGrant = "side_effect=graft.std@1.0/HttpRequest:network"
        .parse()
        .unwrap();
    assert!(grant.covers(&kind));
}

/// Failed and cancelled runs leave the list of what can be run again once nothing can name them.
#[tokio::test(flavor = "multi_thread")]
async fn runs_nobody_can_ask_for_are_not_kept() {
    let home = Home::new("forgotten", true);
    home.engine.pause_queue(false);
    let mut jobs = home.queue("one", 600, Origin::Ui).await;
    jobs.extend(home.queue("two", 600, Origin::Ui).await);
    for job in &jobs {
        home.engine.cancel(job.clone()).await.unwrap();
    }
    home.until("the list is short", |e| lock(&e.runs).len() <= 1_064)
        .await;

    // Those the window cancelled can all be brought back.
    let mut jobs = home.queue("three", 600, Origin::Ui).await;
    jobs.extend(home.queue("four", 600, Origin::Ui).await);
    home.engine.cancel_runs(&jobs);
    home.until("the queue is empty", |e| {
        e.runtime
            .snapshot(jobs.last().unwrap())
            .is_none_or(|s| s.status == JobStatus::Cancelled)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(home.engine.bring_back(&jobs).len(), jobs.len());
}
