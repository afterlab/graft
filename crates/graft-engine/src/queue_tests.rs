//! What waits is compiled late, takes its seeds late, and what a run ends with does not hold up the others.

use super::*;
use crate::{
    JobBatch, JobSpec, Runtime,
    storage::{
        StorageLimits,
        tests::{folder, node, plan, runtime},
    },
};
use graft_compile::{InputDir, JsonSeedState, NodePath};
use graft_types::NodeSpec;
use serde_json::json;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        LazyLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

/// How many nodes of each test may still end, by its session folder.
static MAY: LazyLock<Mutex<HashMap<PathBuf, u32>>> = LazyLock::new(Mutex::default);

static WAIT: LazyLock<graft_std::RustNode> = LazyLock::new(|| graft_std::RustNode {
    spec: spec(),
    run: |ctx, _| {
        let session = ctx.temp_dir.and_then(Path::parent).expect("a session");
        loop {
            if let Some(n @ 1..) = crate::lock(&MAY).get_mut(session) {
                *n -= 1;
                return Ok(Default::default());
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    },
    want: None,
});

fn spec() -> NodeSpec {
    serde_json::from_value(json!({
        "id": "Wait", "version": "1.0", "title": "", "category": "t", "inputs": [], "outputs": [],
        "output_node": true, "implementations": [{"worker": "rust", "entry": "t.wait"}]
    }))
    .unwrap()
}

fn wait_plan() -> Plan {
    plan(vec![node("wait", spec(), "t.wait", None)])
}

type Compile = Box<dyn FnOnce() -> Plan + Send>;

struct Bench {
    rt: Runtime,
    dir: PathBuf,
    compiled: Arc<AtomicUsize>,
}

impl Drop for Bench {
    fn drop(&mut self) {
        self.let_go(10_000);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Bench {
    fn new(name: &str) -> Self {
        let dir = folder(&format!("queue-{name}"));
        let limits = StorageLimits {
            temp: 1 << 40,
            cache: 1 << 40,
            keep_free: 0,
        };
        let rt = runtime(&dir, limits);
        rt.set_rust_nodes(|entry| (entry == "t.wait").then(|| &*WAIT));
        Self {
            rt,
            dir,
            compiled: Arc::default(),
        }
    }

    fn spec(&self, batch: Option<JobBatch>, doc: &str, compile: Compile) -> JobSpec {
        let compiled = self.compiled.clone();
        JobSpec {
            job: JobId::fresh(),
            title: String::new(),
            compile: Box::new(move || {
                compiled.fetch_add(1, Ordering::SeqCst);
                Ok(compile())
            }),
            priority: 0,
            cache: CacheMode::Off,
            input_dir: None,
            outputs_dir: None,
            batch,
            doc: Some(doc.into()),
            files: Vec::new(),
            holding: Default::default(),
            by: None,
            values: Default::default(),
            shown: Default::default(),
        }
    }

    /// A batch of an open workflow.
    fn batch(&self, count: u32, compile: impl Fn(u32) -> Compile) -> Vec<JobId> {
        let mut first = None;
        let mut jobs = Vec::new();
        for index in 1..=count {
            let mut job = self.spec(None, "doc", compile(index));
            job.batch = Some(JobBatch {
                first: first.get_or_insert(job.job.clone()).clone(),
                index,
                total: count,
            });
            jobs.push(self.rt.enqueue(job));
        }
        jobs
    }

    fn let_go(&self, runs: u32) {
        *crate::lock(&MAY)
            .entry(self.rt.config.temp_dir.clone())
            .or_default() += runs;
    }

    fn compiled(&self) -> usize {
        self.compiled.load(Ordering::SeqCst)
    }

    fn status(&self, job: &JobId) -> JobStatus {
        self.rt.snapshot(job).unwrap().status
    }

    async fn until(&self, what: impl Fn(&Self) -> bool) {
        let wait = async {
            while !what(self) {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(20), wait)
            .await
            .expect("it comes to that");
    }

    /// The run goes, and what may be compiled behind it is.
    async fn goes(&self, job: &JobId) {
        self.until(|b| b.status(job) == JobStatus::Running).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    async fn succeeds(&self, jobs: &[JobId]) {
        for job in jobs {
            let end = tokio::time::timeout(Duration::from_secs(20), self.rt.wait(job)).await;
            let end = end.expect("it ends").unwrap();
            assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn two_runs_of_a_long_batch_are_compiled_ahead() {
    let b = Bench::new("ahead");
    let jobs = b.batch(300, |_| Box::new(wait_plan));
    b.goes(&jobs[0]).await;
    assert_eq!(b.compiled(), 3, "the one that goes and two that wait");
    assert_eq!(b.rt.queued(), jobs[1..], "in their order");
    // One that is not compiled yet looks like the others.
    for job in [&jobs[1], &jobs[299]] {
        let snap = b.rt.snapshot(job).unwrap();
        assert_eq!(snap.status, JobStatus::Queued);
        assert_eq!(snap.nodes, [("wait".into(), NodeRunState::Queued)].into());
    }
    b.let_go(1);
    b.goes(&jobs[1]).await;
    assert_eq!(b.compiled(), 4, "a place is free, and the next takes it");
    b.let_go(299);
    b.succeeds(&jobs).await;
    assert_eq!(b.compiled(), 300);
}

/// The batch reads a file that is replaced while its runs wait.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_that_waits_sees_the_input_as_it_is_when_its_turn_comes_near() {
    let b = Bench::new("input");
    let input = b.dir.join("input.txt");
    std::fs::write(&input, "before").unwrap();
    let files = Arc::new(InputDir::new(&b.dir));
    let keys: Arc<Mutex<BTreeMap<u32, String>>> = Arc::default();
    let jobs = b.batch(6, |index| {
        let (files, keys) = (files.clone(), keys.clone());
        Box::new(move || {
            let file = serde_json::from_value(json!({"path": "input.txt"})).unwrap();
            let hash = files.hash_of(&file).unwrap().to_string();
            crate::lock(&keys).insert(index, hash);
            wait_plan()
        })
    });
    b.goes(&jobs[0]).await;
    std::fs::write(&input, "and after").unwrap();
    b.let_go(6);
    b.succeeds(&jobs).await;
    let keys = crate::lock(&keys).clone();
    assert_eq!(keys[&1], keys[&3], "compiled before");
    assert_ne!(keys[&1], keys[&4], "compiled after");
    assert_eq!(keys[&4], keys[&6]);
}

/// Single runs of an open workflow, of which the check before them is known.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_without_worker_nodes_passes_runs_that_are_not_compiled() {
    let b = Bench::new("passes");
    // The test has the worker.
    let mut worker = b.rt.inner.turns.join(crate::turns::Ask {
        job: JobId("worker".into()),
        priority: 1,
        seq: 0,
        lane: Default::default(),
        worker: true,
        begun: false,
    });
    let worker = worker.try_recv().expect("it is free");
    let heavy = || {
        let mut plan = plan(vec![node("sample", spec(), "", None)]);
        plan.nodes[0].exec = ExecTarget::Worker {
            env: "none".into(),
            kind: graft_types::WorkerKind::Python,
            entry: "t:run".into(),
        };
        plan
    };
    let (of_heavy, of_light) = (
        Arc::new(RunOutline::of(&heavy())),
        Arc::new(RunOutline::of(&wait_plan())),
    );
    let queue = |compile: Compile, outline: &Arc<RunOutline>| {
        let job = b.spec(None, "doc", compile);
        b.rt.enqueue_as(job, Some(outline.clone()))
    };
    let waiting: Vec<JobId> = (0..10).map(|_| queue(Box::new(heavy), &of_heavy)).collect();
    b.let_go(1);
    let light = queue(Box::new(wait_plan), &of_light);
    b.succeeds(&[light]).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(b.compiled(), 3, "two that wait, and the one that passed");
    for job in &waiting {
        let nodes = b.rt.snapshot(job).unwrap().nodes;
        assert_eq!(nodes, [("sample".into(), NodeRunState::Queued)].into());
    }
    // The one put first is compiled, although two wait already, and the others keep their order.
    b.rt.run_first(&waiting[9..]);
    b.until(|b| b.compiled() == 4).await;
    assert_eq!(b.rt.queued(), [&waiting[9..], &waiting[..9]].concat());
    b.rt.cancel_all(&waiting);
    drop(worker);
}

/// A batch whose runs count a seed up from 5.
struct Counting {
    b: Bench,
    seeds: Arc<JsonSeedState>,
    drawn: Arc<Mutex<Vec<u64>>>,
}

impl Counting {
    fn new(name: &str) -> Self {
        let b = Bench::new(name);
        let seeds = Arc::new(JsonSeedState::in_memory());
        b.rt.set_seed_state(seeds.clone());
        Self {
            b,
            seeds,
            drawn: Arc::default(),
        }
    }

    fn compile(&self, given: Option<u64>) -> Compile {
        let (seeds, drawn) = (self.seeds.clone(), self.drawn.clone());
        Box::new(move || {
            let path = NodePath("seed".into());
            let seed = given.unwrap_or_else(|| seeds.next("t", &path, 5));
            crate::lock(&drawn).push(seed);
            let mut plan = wait_plan();
            plan.seeds = [(path, seed)].into();
            plan.seeds_given = given.is_some();
            plan
        })
    }

    fn drawn(&self) -> Vec<u64> {
        std::mem::take(&mut *crate::lock(&self.drawn))
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelled_runs_leave_no_hole_in_a_counted_seed() {
    let c = Counting::new("seeds");
    let jobs = c.b.batch(300, |_| c.compile(None));
    c.b.goes(&jobs[0]).await;
    c.b.rt.cancel_all(&jobs[1..]);
    c.b.let_go(300);
    c.b.succeeds(&jobs[..1]).await;
    c.drawn();
    let next = c.b.rt.enqueue(c.b.spec(None, "doc", c.compile(None)));
    c.b.succeeds(&[next]).await;
    assert_eq!(c.drawn(), [6]);
}

/// A run that is stopped while it is compiled counts all the same: it is made again with that seed.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_stopped_while_it_is_compiled_keeps_its_seed() {
    let c = Counting::new("stopped-compiling");
    let (started, starts) = std::sync::mpsc::channel();
    let (go, may) = std::sync::mpsc::channel::<()>();
    let compile = c.compile(None);
    let held = c.b.spec(
        None,
        "doc",
        Box::new(move || {
            let plan = compile();
            started.send(()).unwrap();
            may.recv().unwrap();
            plan
        }),
    );
    let job = c.b.rt.enqueue(held);
    starts.recv().unwrap();
    c.b.rt.stop_all(std::slice::from_ref(&job));
    go.send(()).unwrap();
    c.b.rt.wait(&job).await.unwrap();
    c.b.let_go(1);
    c.drawn();
    let next = c.b.rt.enqueue(c.b.spec(None, "doc", c.compile(None)));
    c.b.succeeds(&[next]).await;
    assert_eq!(c.drawn(), [6]);
}

/// Some of them had their seeds and come back with these: the others take none of them.
#[tokio::test(flavor = "multi_thread")]
async fn runs_that_come_back_share_no_counted_seed() {
    let c = Counting::new("back");
    let jobs = c.b.batch(6, |_| c.compile(None));
    c.b.goes(&jobs[0]).await;
    let had = c.drawn();
    assert_eq!(had, [5, 6, 7]);
    c.b.rt.cancel_all(&jobs[1..]);
    c.b.let_go(20);
    let back = c.b.batch(5, |n| c.compile(had.get(n as usize).copied()));
    c.b.succeeds(&back).await;
    assert_eq!(c.drawn(), [6, 7, 8, 9, 10]);
}

/// Cancelled together, they leave together: the run behind them is compiled once the seeds of all are back.
#[tokio::test(flavor = "multi_thread")]
async fn the_run_behind_those_cancelled_together_takes_the_first_of_their_seeds() {
    let c = Counting::new("behind");
    let jobs = c.b.batch(4, |_| c.compile(None));
    c.b.goes(&jobs[0]).await;
    assert_eq!(c.drawn(), [5, 6, 7]);
    // A long list, so that there is time between its first and its last.
    let mut gone = vec![jobs[1].clone(); 300_000];
    gone.push(jobs[2].clone());
    c.b.rt.cancel_all(&gone);
    c.b.goes(&jobs[0]).await;
    assert_eq!(c.drawn(), [6], "no cancelled run is compiled meanwhile");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_queue_does_not_push_out_the_runs_that_ended() {
    let b = Bench::new("kept");
    b.let_go(1);
    let good = b.rt.enqueue(b.spec(None, "doc", Box::new(wait_plan)));
    b.succeeds(std::slice::from_ref(&good)).await;
    b.rt.pause_queue(false);
    let waiting = b.batch(1001, |_| Box::new(wait_plan));
    b.rt.cancel_all(&waiting);
    assert!(b.rt.snapshot(&good).is_some());
    assert!(b.rt.manifest(&good).is_some());
    // They have a limit too: the newest thousand.
    assert!(b.rt.snapshot(&waiting[0]).is_none());
    assert!(b.rt.snapshot(&waiting[1]).is_some());
}

/// Hashing what a run made can take long: meanwhile the one engine thread has time for the others.
#[cfg(unix)]
#[test]
fn a_run_that_ends_slowly_does_not_hold_up_another() {
    use graft_types::{ConstValue, FileRef, PortName};
    static PIPE: LazyLock<graft_std::RustNode> = LazyLock::new(|| graft_std::RustNode {
        spec: pipe_spec(),
        run: |ctx, _| {
            let session = ctx.temp_dir.and_then(Path::parent).expect("a session");
            let file = ConstValue::File(FileRef {
                path: session.join("pipe").to_string_lossy().into_owned(),
                sha256: None,
            });
            let port = PortName::new("file");
            Ok([(port, graft_std::RValue::Const(file))].into())
        },
        want: None,
    });
    fn pipe_spec() -> NodeSpec {
        serde_json::from_value(json!({
            "id": "Pipe", "version": "1.0", "title": "", "category": "t", "inputs": [], "output_node": true,
            "outputs": [{"name": "file", "ty": "File<application/octet-stream>"}],
            "implementations": [{"worker": "rust", "entry": "t.pipe"}]
        }))
        .unwrap()
    }
    let threads = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let _inside = threads.enter();
    let b = Bench::new("slow");
    b.rt.set_rust_nodes(|entry| match entry {
        "t.wait" => Some(&*WAIT),
        "t.pipe" => Some(&*PIPE),
        _ => None,
    });
    // A file that is read to its end only when the test writes it.
    let pipe = b.rt.config.temp_dir.join("pipe");
    let made = std::process::Command::new("mkfifo").arg(&pipe).status();
    assert!(made.unwrap().success());
    let work = || Box::new(|| plan(vec![node("pipe", pipe_spec(), "t.pipe", None)]));
    let mut events = b.rt.subscribe();
    let slow = b.rt.enqueue(b.spec(None, "slow", work()));
    let since = Instant::now();
    let soon = |what: &mut dyn FnMut() -> bool| {
        let done = loop {
            if what() {
                break true;
            }
            if since.elapsed() > Duration::from_secs(10) {
                break false;
            }
            // Not with the runtime's clock: its one thread may be the one that waits.
            std::thread::sleep(Duration::from_millis(5));
        };
        std::thread::sleep(Duration::from_millis(100));
        done
    };
    let made = soon(
        &mut || matches!(events.try_recv(), Ok(RunEvent::NodeOutputs { job, .. }) if job == slow),
    );
    b.let_go(1);
    let other = b.rt.enqueue(b.spec(None, "other", Box::new(wait_plan)));
    let ended = soon(&mut || b.status(&other) == JobStatus::Succeeded);
    let still = b.status(&slow);
    std::fs::write(&pipe, "the end").unwrap();
    threads.block_on(b.succeeds(&[slow, other]));
    assert!(made && ended, "{made} {ended}");
    assert_eq!(still, JobStatus::Running);
}
