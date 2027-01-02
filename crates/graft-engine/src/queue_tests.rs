//! What a run ends with does not hold up the others, and does not push them out.

use super::*;
use crate::{
    JobBatch, JobSpec, Runtime,
    storage::{
        StorageLimits,
        tests::{folder, node, plan, runtime},
    },
};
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

    fn status(&self, job: &JobId) -> JobStatus {
        self.rt.snapshot(job).unwrap().status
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
