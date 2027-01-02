//! Steps and runs against workers made here: who has the worker when, what is on the card, and that no word is lost.

use super::*;
use crate::{
    CacheMode, JobId, JobSpec, JobStatus, Runtime, RuntimeConfig,
    exec::JobState,
    queue::{Bits, start_job},
};
use graft_compile::{ExecTarget, NodePath, Plan, PlanNode, ResolvedResources};
use graft_protocol::{
    Execute, HostMsg, MemInfo, ModelState, Progress, TaskId, TextChunk, WorkerMsg,
};
use graft_registry::{ModelRegistry, NodeRegistry};
use graft_types::{Device, NodeSpec, WorkerKind};
use graft_workers::{EnvManager, UvLocator, WorkerPool, WorkersConfig, pool::fake::FakeWorker};
use serde_json::json;
use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicU32, Ordering},
    },
    time::Instant,
};

const MODEL: &str = "assistant-model";

/// What the workers did.
#[derive(Clone, Debug, PartialEq)]
enum Did {
    /// A step began (its task): the words it was given.
    Step(usize),
    StepLeft,
    Loaded,
    LoadGivenUp,
    /// A node ran, and where the assistant's model was.
    Node(String, Option<Tier>),
    Yield(u64),
    Trim(String, u64),
}

#[derive(Default)]
struct World {
    did: Mutex<Vec<(Instant, Did)>>,
    /// Where the assistant's model is (none: in its file or not loaded).
    model: Mutex<Option<Tier>>,
    working: AtomicU32,
}

impl World {
    fn note(&self, did: Did) {
        crate::lock(&self.did).push((Instant::now(), did));
    }

    fn all(&self) -> Vec<Did> {
        let did = crate::lock(&self.did);
        did.iter().map(|(_, d)| d.clone()).collect()
    }

    fn when(&self, what: impl Fn(&Did) -> bool) -> Option<Instant> {
        let did = crate::lock(&self.did);
        did.iter().find(|(_, d)| what(d)).map(|(t, _)| *t)
    }

    fn nodes(&self) -> Vec<(String, Option<Tier>)> {
        let node = |d| match d {
            Did::Node(path, model) => Some((path, model)),
            _ => None,
        };
        self.all().into_iter().filter_map(node).collect()
    }

    fn model(&self) -> Option<Tier> {
        *crate::lock(&self.model)
    }

    fn place(&self, tier: Option<Tier>) {
        *crate::lock(&self.model) = tier;
    }
}

/// One worker: it runs a task at a time, hears a cancel between two words, and keeps other messages for later.
struct Worker {
    world: Arc<World>,
    host: FakeWorker,
    later: VecDeque<HostMsg>,
}

impl Worker {
    fn serve(mut self) {
        while let Some(msg) = self
            .later
            .pop_front()
            .or_else(|| self.host.host.recv().ok())
        {
            match msg {
                HostMsg::Execute(e) => self.node(&e),
                HostMsg::Call(c) => {
                    if self.step(c) {
                        return;
                    }
                    self.state(None);
                }
                HostMsg::ModelCmd { req, cmd } => {
                    match cmd {
                        ModelCmd::YieldCard { keep_ram } => {
                            self.world.note(Did::Yield(keep_ram));
                            let fits = keep_ram < 1 << 40;
                            if self.world.model().is_some() {
                                self.world.place(fits.then_some(Tier::Cpu));
                            }
                        }
                        ModelCmd::TrimVram { target_free } => {
                            let env = self.host.env.0.clone();
                            self.world.note(Did::Trim(env, target_free));
                        }
                        _ => {}
                    }
                    self.state(Some(req));
                }
                HostMsg::Shutdown { .. } => return,
                _ => {}
            }
        }
    }

    fn state(&self, reply_to: Option<u64>) {
        let own = self.host.env.0 != "other";
        let tier = if own {
            self.world.model()
        } else {
            Some(Tier::Gpu)
        };
        let entry = tier.map(|tier| {
            serde_json::from_value(json!({
                "key": MODEL, "label": "", "bytes": 8, "tier": tier, "pinned": false, "last_used_ms": 0, "assistant": own
            }))
            .unwrap()
        });
        self.host.send(WorkerMsg::ModelState(ModelState {
            reply_to,
            entries: entry.into_iter().collect(),
            vram: Some(MemInfo::default()),
            ..Default::default()
        }));
    }

    /// Works for `ms`; true when the task was cancelled meanwhile.
    fn work(&mut self, task: TaskId, ms: u64) -> bool {
        let end = Instant::now() + Duration::from_millis(ms);
        loop {
            let left = end.saturating_duration_since(Instant::now());
            match self.host.host.recv_timeout(left) {
                Ok(HostMsg::Cancel { task: t, .. }) if t == task => return true,
                Ok(HostMsg::Ping { .. }) => {}
                Ok(other) => self.later.push_back(other),
                Err(_) => return false,
            }
        }
    }

    fn node(&mut self, e: &Execute) {
        assert_eq!(self.world.working.fetch_add(1, Ordering::SeqCst), 0);
        self.world
            .note(Did::Node(e.node_path.clone(), self.world.model()));
        self.host.send(WorkerMsg::Started { task: e.task });
        let cancelled = self.work(e.task, 30);
        self.world.working.fetch_sub(1, Ordering::SeqCst);
        self.host.send(match cancelled {
            true => WorkerMsg::Cancelled { task: e.task },
            false => WorkerMsg::Result {
                task: e.task,
                outputs: BTreeMap::new(),
                stats: TaskStats::default(),
            },
        });
        self.state(None);
    }

    /// `words` words, `word_ms` each, after `load_ms` for the model unless it is loaded. `slow_ms`: how long it takes to
    /// hear a cancel. `crash_at`: the word at which the worker dies (true).
    fn step(&mut self, c: Call) -> bool {
        let number = |name: &str| c.params.get(name).and_then(Value::as_u64);
        let had = c.params.get("so_far").and_then(|s| s["answer"].as_str());
        let first = had.unwrap_or_default().split_whitespace().count() as u64;
        assert_eq!(self.world.working.fetch_add(1, Ordering::SeqCst), 0);
        self.world.note(Did::Step(first as usize));
        self.host.send(WorkerMsg::Started { task: c.task });
        let ended = self.write(&c, first, &number);
        self.world.working.fetch_sub(1, Ordering::SeqCst);
        match ended {
            Some(msg) => self.host.send(msg),
            None => {
                self.world.place(None);
                return true;
            }
        }
        false
    }

    fn write(
        &mut self,
        c: &Call,
        first: u64,
        number: &dyn Fn(&str) -> Option<u64>,
    ) -> Option<WorkerMsg> {
        let task = c.task;
        let leave = |me: &Self, what| {
            std::thread::sleep(Duration::from_millis(number("slow_ms").unwrap_or(0)));
            me.world.note(what);
            Some(WorkerMsg::Cancelled { task })
        };
        if self.world.model().is_none() {
            // Half of a load is on the card, and goes when the load is given up.
            let parts = number("load_ms").unwrap_or(0) / 10;
            for step in 0..parts {
                self.world.place(Some(Tier::Gpu));
                self.host.send(WorkerMsg::Progress(Progress {
                    task,
                    step: step as u32,
                    total: parts as u32,
                    activity: "load".into(),
                    message: None,
                }));
                if self.work(task, 10) {
                    self.world.place(None);
                    return leave(self, Did::LoadGivenUp);
                }
            }
            self.world.note(Did::Loaded);
        }
        self.world.place(Some(Tier::Gpu));
        for word in first..number("words").unwrap_or(3) {
            if Some(word) == number("crash_at") {
                return None;
            }
            self.host.send(WorkerMsg::TextChunk(TextChunk {
                task,
                port: "answer".into(),
                text: format!("w{word} "),
            }));
            if self.work(task, number("word_ms").unwrap_or(1)) {
                return leave(self, Did::StepLeft);
            }
        }
        Some(WorkerMsg::Done {
            task,
            result: json!({"stop": "end"}),
            stats: TaskStats::default(),
        })
    }
}

struct Bench {
    rt: Runtime,
    world: Arc<World>,
    dir: PathBuf,
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Bench {
    fn new(name: &str, share_ms: u64) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-step-{name}-{}", std::process::id()));
        let text = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let workers = WorkersConfig::new(graft_protocol::WorkerDirs {
            temp: text("temp"),
            cache: text("worker"),
            outputs: text("outputs"),
        });
        let envs = EnvManager::new(UvLocator { explicit: None }, dir.clone());
        let pool = Arc::new(WorkerPool::new(workers, Arc::new(envs)));
        let world = Arc::new(World::default());
        let shared = world.clone();
        let script = move |host| {
            let worker = Worker {
                world: shared.clone(),
                host,
                later: VecDeque::new(),
            };
            worker.serve();
        };
        assert!(pool.fake.set(Arc::new(script)).is_ok());
        let core =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins/graft-core-nodes");
        let mut config = RuntimeConfig::new(&dir, dir.join("outputs"));
        config.step_share = Duration::from_millis(share_ms);
        let rt = Runtime::new(
            config,
            Arc::new(NodeRegistry::load(Vec::new(), &[core]).unwrap()),
            Arc::new(ModelRegistry::open(Vec::new(), dir.join("models.json")).unwrap()),
            pool,
        );
        Self { rt, world, dir }
    }

    fn core(&self) -> String {
        self.rt.workers.envs.env_of(PLUGIN).unwrap().0
    }

    /// A run of one node in `env`.
    fn run(&self, node: &str, env: &str, model_bytes: u64) -> JobId {
        let plan = plan(node, env, Device::Gpu, model_bytes);
        self.rt.enqueue(JobSpec {
            job: JobId::fresh(),
            title: node.into(),
            compile: Box::new(move || Ok(plan)),
            priority: 0,
            cache: CacheMode::Off,
            input_dir: None,
            outputs_dir: None,
            batch: None,
            doc: None,
            files: Vec::new(),
            holding: Default::default(),
            by: None,
            values: Default::default(),
            shown: Default::default(),
        })
    }

    async fn succeeds(&self, job: &JobId) {
        let end = tokio::time::timeout(Duration::from_secs(20), self.rt.wait(job)).await;
        let end = end.expect("the job ends").unwrap();
        assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
    }

    fn step(&self, params: Value) -> Step {
        self.step_from(params, "", 0)
    }

    fn step_from(&self, params: Value, so_far: &str, vram_bytes: u64) -> Step {
        let so_far = (!so_far.is_empty()).then(|| ("answer".to_owned(), so_far.to_owned()));
        let run = self.rt.run_step(StepRequest {
            entry: "graft_core.assistant.step:step".into(),
            params: serde_json::from_value(params).unwrap(),
            so_far: so_far.into_iter().collect(),
            vram_bytes,
        });
        Step {
            run,
            text: String::new(),
            turns: Vec::new(),
        }
    }

    /// No node met the assistant's model on the card.
    fn card_was_free(&self) {
        for (node, model) in self.world.nodes() {
            assert_ne!(model, Some(Tier::Gpu), "{node}: {:?}", self.world.all());
        }
    }
}

fn plan(node: &str, env: &str, device: Device, model_bytes: u64) -> Plan {
    let spec: NodeSpec = serde_json::from_value(json!({
        "id": "PreviewNothing", "version": "1.0", "title": "", "category": "t", "inputs": [], "outputs": [], "output_node": true,
        "implementations": [{"worker": "python", "entry": "t:run"}]
    }))
    .unwrap();
    let node = PlanNode {
        path: NodePath(node.into()),
        ty: "t@1.0/PreviewNothing".parse().unwrap(),
        spec: Arc::new(spec),
        inputs: BTreeMap::new(),
        coercions: BTreeMap::new(),
        output_types: BTreeMap::new(),
        key: None,
        hash: graft_compile::CacheKey([0; 32]),
        exec: ExecTarget::Worker {
            env: env.into(),
            kind: WorkerKind::Python,
            entry: "t:run".into(),
        },
        resources: ResolvedResources {
            device,
            model_bytes,
            ..Default::default()
        },
        effect: None,
    };
    Plan {
        graph_id: "t".into(),
        nodes: vec![node],
        regions: Vec::new(),
        outputs: Vec::new(),
        resolved: serde_json::from_value(
            json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": {}}),
        )
        .unwrap(),
        seeds: BTreeMap::new(),
        seeds_given: false,
        diagnostics: Default::default(),
        folded: Vec::new(),
        assets: Default::default(),
        reads: None,
    }
}

/// A step as the chat sees it.
struct Step {
    run: StepRun,
    text: String,
    /// `Waiting` and `Working`, in order.
    turns: Vec<&'static str>,
}

impl Step {
    /// The next event, taken in.
    async fn next(&mut self) -> StepEvent {
        let event = tokio::time::timeout(Duration::from_secs(20), self.run.next()).await;
        let event = event.expect("an event").expect("one more event");
        match &event {
            StepEvent::Waiting => self.turns.push("waiting"),
            StepEvent::Working => self.turns.push("working"),
            StepEvent::Text { text, .. } => self.text.push_str(text),
            _ => {}
        }
        event
    }

    async fn words(&mut self, n: usize) {
        while self.text.split_whitespace().count() < n {
            let event = self.next().await;
            assert!(!event.is_last(), "{event:?}");
        }
    }

    async fn until(&mut self, what: impl Fn(&StepEvent) -> bool) {
        while !what(&self.next().await) {}
    }

    /// To the last event; nothing follows it.
    async fn end(&mut self) -> StepEvent {
        loop {
            let event = self.next().await;
            if event.is_last() {
                assert!(self.run.next().await.is_none());
                return event;
            }
        }
    }

    async fn done(&mut self, words: usize) {
        let end = self.end().await;
        assert!(
            matches!(&end, StepEvent::Done { result, .. } if result["stop"] == "end"),
            "{end:?}"
        );
        assert_eq!(self.text, text(words));
    }
}

fn text(words: usize) -> String {
    (0..words).map(|n| format!("w{n} ")).collect()
}

fn is_node(d: &Did) -> bool {
    matches!(d, Did::Node(..))
}

/// For the evidence: `cargo test -- --nocapture`.
fn time_to_slot(what: &str, asked: Instant, got: Option<Instant>) {
    let took = got.expect("it ran").duration_since(asked);
    println!(
        "{what}: {:.0} ms from the request to the first node",
        took.as_secs_f64() * 1e3
    );
    assert!(took < Duration::from_secs(1), "{what}: {took:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_in_mid_text_has_the_card_at_once_and_the_step_goes_on_from_the_same_word() {
    let b = Bench::new("pause", 1000);
    let mut step = b.step(json!({"words": 120, "word_ms": 5}));
    step.words(20).await;
    let asked = Instant::now();
    let job = b.run("one", "other", 0);
    b.succeeds(&job).await;
    step.done(120).await;
    time_to_slot("in mid-text, another worker", asked, b.world.when(is_node));
    assert_eq!(step.turns, ["working", "waiting", "working"]);
    let did = b.world.all();
    let Some(Did::Step(had)) = did.iter().rfind(|d| matches!(d, Did::Step(_))) else {
        panic!("{did:?}");
    };
    assert!(*had >= 20);
    let order: Vec<&Did> = did.iter().filter(|d| !matches!(d, Did::Step(_))).collect();
    assert!(
        matches!(
            order[..],
            [
                Did::Loaded,
                Did::StepLeft,
                Did::Yield(_),
                Did::Node(_, Some(Tier::Cpu))
            ]
        ),
        "{order:?}"
    );

    // The same worker.
    let mut step = b.step(json!({"words": 60, "word_ms": 5}));
    step.words(10).await;
    let asked = Instant::now();
    let job = b.run("two", &b.core(), 0);
    b.succeeds(&job).await;
    step.done(60).await;
    let second = |d: &Did| matches!(d, Did::Node(n, _) if n == "two");
    time_to_slot("in mid-text, the same worker", asked, b.world.when(second));
    b.card_was_free();
}

/// The first run after a start waits for its worker, and the node says so until its task begins.
#[tokio::test(flavor = "multi_thread")]
async fn a_worker_that_has_to_start_is_said_on_its_node_and_only_then() {
    let b = Bench::new("start", 1000);
    let mut events = b.rt.subscribe();
    for node in ["first", "second"] {
        let job = b.run(node, "other", 0);
        b.succeeds(&job).await;
    }
    let mut said: BTreeMap<String, Vec<String>> = BTreeMap::new();
    while let Ok(event) = events.try_recv() {
        if let crate::RunEvent::NodeState {
            node,
            state: crate::NodeRunState::Running { activity, .. },
            ..
        } = event
        {
            said.entry(node).or_default().push(activity);
        }
    }
    assert_eq!(said["first"], ["start", ""]);
    assert_eq!(said["second"], [""]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_is_given_up_for_a_run_and_started_again_after_it() {
    let b = Bench::new("load", 1000);
    let mut step = b.step(json!({"words": 5, "load_ms": 500}));
    step.until(|e| matches!(e, StepEvent::Progress { step: 5, .. }))
        .await;
    let asked = Instant::now();
    let job = b.run("one", "other", 0);
    b.succeeds(&job).await;
    step.done(5).await;
    time_to_slot("while the model loads", asked, b.world.when(is_node));
    let loads = |d: &&Did| matches!(d, Did::Loaded | Did::LoadGivenUp);
    let did = b.world.all();
    let loads: Vec<&Did> = did.iter().filter(loads).collect();
    assert_eq!(loads, [&Did::LoadGivenUp, &Did::Loaded]);
    b.card_was_free();
}

#[tokio::test(flavor = "multi_thread")]
async fn ten_jobs_at_once_go_one_by_one_and_the_step_gets_its_share_between_them() {
    let b = Bench::new("ten", 80);
    let mut step = b.step(json!({"words": 100, "word_ms": 10}));
    step.words(3).await;
    let asked = Instant::now();
    let names: Vec<String> = (0..10).map(|n| format!("n{n}")).collect();
    let envs = [b.core(), "other".to_owned()];
    let jobs: Vec<JobId> = (0..10).map(|n| b.run(&names[n], &envs[n % 2], 0)).collect();
    for job in &jobs {
        b.succeeds(job).await;
    }
    step.done(100).await;
    time_to_slot("ten jobs at once, the first", asked, b.world.when(is_node));
    b.card_was_free();
    // In the queue's order, and after the first job the step worked between every two.
    let did = b.world.all();
    let turns: Vec<String> = did
        .iter()
        .filter_map(|d| match d {
            Did::Node(n, _) => Some(n.clone()),
            Did::Step(_) => Some("step".into()),
            _ => None,
        })
        .collect();
    let mut wanted = vec!["step".to_owned()];
    wanted.extend(names.iter().flat_map(|n| [n.clone(), "step".into()]));
    assert_eq!(turns, wanted);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_job_cancelled_while_the_step_is_being_paused_leaves_the_step_at_work() {
    let b = Bench::new("cancel", 1000);
    let mut step = b.step(json!({"words": 60, "word_ms": 5, "slow_ms": 200}));
    step.words(10).await;
    let job = b.run("never", "other", 0);
    while b.rt.snapshot(&job).unwrap().status != JobStatus::Queued || b.rt.queued().is_empty() {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    b.rt.cancel(&job);
    let end = b.rt.wait(&job).await.unwrap();
    assert_eq!(end.status, JobStatus::Cancelled);
    step.done(60).await;
    assert_eq!(b.world.nodes(), []);
    assert_eq!(step.turns, ["working", "working"]); // it never had to wait
}

#[tokio::test(flavor = "multi_thread")]
async fn a_crash_ends_the_step_and_the_next_one_and_the_next_run_work() {
    let b = Bench::new("crash", 1000);
    let mut step = b.step(json!({"words": 20, "crash_at": 7}));
    let end = step.end().await;
    assert!(
        matches!(&end, StepEvent::Failed { error } if error.kind == ErrorKind::WorkerCrashed),
        "{end:?}"
    );
    assert_eq!(step.text, text(7));
    // Try again, with what was there.
    let mut again = b.step_from(json!({"words": 20}), &step.text, 0);
    let end = again.end().await;
    assert!(matches!(end, StepEvent::Done { .. }), "{end:?}");
    assert_eq!(step.text + &again.text, text(20));
    let job = b.run("after", &b.core(), 0);
    b.succeeds(&job).await;
    b.card_was_free();
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_ends_a_step_in_every_state_within_a_second_and_continue_goes_on() {
    let b = Bench::new("stop", 1000);
    let stopped = async |step: &mut Step, when: &str| {
        let asked = Instant::now();
        step.run.stop();
        let end = step.end().await;
        assert!(matches!(end, StepEvent::Stopped), "{when}: {end:?}");
        println!("Stop {when}: {:.0} ms", asked.elapsed().as_secs_f64() * 1e3);
        assert!(asked.elapsed() < Duration::from_secs(1), "{when}");
    };
    let mut loading = b.step(json!({"load_ms": 3000}));
    loading
        .until(|e| matches!(e, StepEvent::Progress { .. }))
        .await;
    stopped(&mut loading, "while the model loads").await;

    let mut writing = b.step(json!({"words": 1000, "word_ms": 5}));
    writing.words(12).await;
    // One that waits behind another step.
    let mut waiting = b.step(json!({"words": 1}));
    waiting.until(|e| matches!(e, StepEvent::Waiting)).await;
    stopped(&mut waiting, "while it waits").await;
    stopped(&mut writing, "in mid-text").await;

    let had = writing.text.split_whitespace().count();
    let mut on = b.step_from(json!({"words": had + 5}), &writing.text, 0);
    on.end().await;
    assert_eq!(writing.text.clone() + &on.text, text(had + 5));

    // Nobody listens any more: the worker is free again.
    let dropped = b.step(json!({"words": 100_000, "word_ms": 5}));
    tokio::time::sleep(Duration::from_millis(50)).await;
    drop(dropped);
    b.step(json!({"words": 2})).done(2).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_model_goes_to_its_file_when_a_run_elsewhere_needs_the_ram() {
    let b = Bench::new("ram", 1000);
    b.step(json!({})).done(3).await;
    let total = graft_workers::host::ram().unwrap().1;
    let beside = (total / 4).max(8_000_000_000);
    // In its own worker the manager sees to the rest; from another one it counts what the run is about to load.
    let job = b.run("own", &b.core(), 1 << 50);
    b.succeeds(&job).await;
    assert_eq!(b.world.model(), Some(Tier::Cpu));
    let job = b.run("small", "other", 0);
    b.succeeds(&job).await;
    let job = b.run("large", "other", 1 << 50);
    b.succeeds(&job).await;
    assert_eq!(b.world.model(), None);
    let yields = |d| matches!(d, Did::Yield(_)).then_some(d);
    let yields: Vec<Did> = b.world.all().into_iter().filter_map(yields).collect();
    // A busy machine may be short of RAM already for the small run.
    assert_eq!(yields.first(), Some(&Did::Yield(beside)));
    assert_eq!(yields.last(), Some(&Did::Yield(beside + (1 << 50))));
    b.card_was_free();
}

#[tokio::test(flavor = "multi_thread")]
async fn the_first_step_after_a_run_gets_room_from_the_other_workers() {
    let b = Bench::new("room", 1000);
    let trims = || {
        let trim = |d| match d {
            Did::Trim(env, n) => Some((env, n)),
            _ => None,
        };
        b.world
            .all()
            .into_iter()
            .filter_map(trim)
            .collect::<Vec<_>>()
    };
    let job = b.run("one", "other", 0);
    b.succeeds(&job).await;
    b.step_from(json!({}), "", 0).done(3).await;
    assert_eq!(trims(), [], "no need was given");
    let job = b.run("two", "other", 0);
    b.succeeds(&job).await;
    b.step_from(json!({}), "", 9).done(3).await;
    let both = [(b.core(), 9), ("other".to_owned(), 9)];
    assert_eq!(trims(), both);
    b.step_from(json!({}), "", 9).done(3).await;
    assert_eq!(trims(), both, "the model was on the card still");
}

/// Every result it needs was cached when it was queued, so it started without the slot; then one was gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_job_that_started_without_the_slot_takes_it_before_it_uses_a_worker() {
    let b = Bench::new("late", 1000);
    let mut step = b.step(json!({"words": 100, "word_ms": 5}));
    step.words(5).await;
    let state = Arc::new(JobState::new(JobId("late".into()), String::new(), 0));
    let plan = plan("late", "other", Device::Gpu, 0);
    let turn = b.rt.inner.turns.join(crate::turns::Ask {
        job: state.id.clone(),
        priority: 0,
        seq: 0,
        lane: Default::default(),
        worker: false,
        begun: false,
    });
    let job = start_job(
        b.rt.inner.clone(),
        state.clone(),
        plan,
        Bits::default(),
        0,
        turn,
    );
    tokio::time::timeout(Duration::from_secs(20), job)
        .await
        .unwrap();
    assert_eq!(state.snapshot().status, JobStatus::Succeeded);
    step.done(100).await;
    assert_eq!(b.world.nodes().len(), 1);
    b.card_was_free();
}

/// A text that only the run makes is judged when the node gets it, before the node sees it.
#[tokio::test(flavor = "multi_thread")]
async fn a_workflow_from_elsewhere_reads_its_own_folder_only() {
    let bench = Bench::new("reads", 1000);
    let own = bench.dir.join("flows");
    std::fs::create_dir_all(own.join("pictures")).unwrap();
    let own = graft_types::fs_util::canonicalize(&own).unwrap();
    let env = bench.core();
    let give = |name: &str, value: graft_types::ConstValue, reads: bool| {
        let mut plan = plan(name, &env, Device::Cpu, 0);
        let (port, ty) = match &value {
            graft_types::ConstValue::File(_) => ("file", "File<*/*>"),
            _ => ("font", "String"),
        };
        let spec: NodeSpec = serde_json::from_value(json!({
            "id": "Letters", "version": "1.0", "title": "", "category": "t", "outputs": [], "output_node": true,
            "inputs": [{"name": port, "ty": ty}],
            "implementations": [{"worker": "python", "entry": "t:run"}]
        }))
        .unwrap();
        plan.nodes[0].spec = Arc::new(spec);
        let input = graft_compile::PlanInput::Const(value);
        plan.nodes[0].inputs.insert(port.into(), input);
        plan.reads = reads.then(|| Arc::new(graft_types::Reach::new(Some(&own), [])));
        bench.rt.enqueue(JobSpec {
            job: JobId::fresh(),
            title: name.into(),
            compile: Box::new(move || Ok(plan)),
            priority: 0,
            cache: CacheMode::Off,
            input_dir: Some(own.clone()),
            outputs_dir: None,
            batch: None,
            doc: None,
            files: Vec::new(),
            holding: Default::default(),
            by: None,
            values: Default::default(),
            shown: Default::default(),
        })
    };
    let run = |name: &str, text: &str, reads| {
        give(name, graft_types::ConstValue::String(text.into()), reads)
    };
    let outside = bench.dir.join("a.ttf").to_string_lossy().into_owned();
    for text in [
        outside.as_str(),
        "../a.ttf",
        "//server/share/a.ttf",
        "pictures/../../a.ttf",
        "~/a.ttf",
    ] {
        let job = run("outside", text, true);
        let end = tokio::time::timeout(Duration::from_secs(20), bench.rt.wait(&job)).await;
        let end = end.expect("the job ends").unwrap();
        let error = end.error.expect(text);
        assert_eq!(
            (end.status, error.kind.as_str()),
            (JobStatus::Failed, "file.missing"),
            "{text}"
        );
    }
    // A file that the run fetched names files too.
    let fetched = bench.rt.session_dir().join("fetched.gltf");
    let scene = |uri: &str| json!({"asset": {"version": "2.0"}, "images": [{"uri": uri}]});
    std::fs::create_dir_all(bench.rt.session_dir()).unwrap();
    std::fs::write(&fetched, scene(&outside).to_string()).unwrap();
    let file = graft_types::FileRef {
        path: fetched.to_string_lossy().into_owned(),
        sha256: None,
    };
    let file = graft_types::ConstValue::File(file);
    let job = give("fetched", file.clone(), true);
    let end = tokio::time::timeout(Duration::from_secs(20), bench.rt.wait(&job)).await;
    let error = end.expect("the job ends").unwrap().error.expect("an error");
    assert!(error.message.contains("names a file outside"), "{error:?}");
    assert!(!bench.world.all().iter().any(is_node), "no node saw it");
    std::fs::write(&fetched, scene("beside.png").to_string()).unwrap();
    bench.succeeds(&give("fetched well", file, true)).await;
    bench.succeeds(&run("inside", "pictures/a.ttf", true)).await;
    bench.succeeds(&run("own", &outside, false)).await;
    assert_eq!(bench.world.nodes().len(), 3);
}
