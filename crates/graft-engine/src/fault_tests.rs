//! Batches whose runs cannot go on, with host nodes that fail as the test says and workers that do not start.

use super::*;
use crate::{
    CacheMode, JobBatch, JobSpec, Runtime,
    storage::{
        StorageLimits,
        tests::{folder, node, plan, runtime},
    },
};
use graft_compile::{ExecTarget, PlanNode};
use graft_std::{NodeError, RustNode};
use graft_types::{NodeSpec, WorkerKind};
use serde_json::json;
use std::{
    path::PathBuf,
    sync::{
        LazyLock,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

static GOOD: LazyLock<RustNode> = LazyLock::new(|| RustNode {
    spec: spec("rust"),
    run: |_, _| Ok(Default::default()),
    want: None,
});
static FAILS: LazyLock<RustNode> = LazyLock::new(|| RustNode {
    spec: spec("rust"),
    run: |_, _| Err(NodeError::Invalid("the lookup table is gone".into())),
    want: None,
});
/// Other words each time: about a value of the run.
static VARIES: LazyLock<RustNode> = LazyLock::new(|| RustNode {
    spec: spec("rust"),
    run: |_, _| {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::SeqCst);
        Err(NodeError::Invalid(format!("cannot read picture {n}")))
    },
    want: None,
});

fn spec(worker: &str) -> NodeSpec {
    serde_json::from_value(json!({
        "id": "Step", "version": "1.0", "title": "Step", "category": "t", "inputs": [], "outputs": [],
        "output_node": true, "implementations": [{"worker": worker, "entry": "t.ok"}]
    }))
    .unwrap()
}

struct Bench {
    rt: Runtime,
    dir: PathBuf,
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn host(entry: &str) -> PlanNode {
    node("step", spec("rust"), entry, None)
}

/// A node of an environment nobody knows: its worker does not start.
fn in_python() -> PlanNode {
    PlanNode {
        exec: ExecTarget::Worker {
            env: "nowhere".into(),
            kind: WorkerKind::Python,
            entry: "t:step".into(),
        },
        ..node("step", spec("python"), "t:step", None)
    }
}

impl Bench {
    fn new(name: &str) -> Self {
        let dir = folder(&format!("fault-{name}"));
        let limits = StorageLimits {
            temp: 1 << 40,
            cache: 1 << 40,
            keep_free: 0,
        };
        let rt = runtime(&dir, limits);
        rt.set_rust_nodes(|entry| match entry {
            "t.ok" => Some(&*GOOD),
            "t.fails" => Some(&*FAILS),
            "t.varies" => Some(&*VARIES),
            _ => None,
        });
        Self { rt, dir }
    }

    /// One batch with a run for each node. It is queued whole before the first run starts.
    async fn batch(&self, nodes: Vec<PlanNode>) -> Vec<JobId> {
        self.rt.pause_queue(false);
        let ids: Vec<JobId> = nodes.iter().map(|_| JobId::fresh()).collect();
        let total = ids.len() as u32;
        for ((id, n), index) in ids.iter().zip(nodes).zip(1..) {
            let batch = JobBatch {
                first: ids[0].clone(),
                index,
                total,
            };
            self.queue(id.clone(), n, (total > 1).then_some(batch));
        }
        self.rt.resume_queue().await;
        ids
    }

    fn queue(&self, job: JobId, n: PlanNode, batch: Option<JobBatch>) {
        let work = plan(vec![n]);
        self.rt.enqueue(JobSpec {
            job,
            title: String::new(),
            compile: Box::new(move || Ok(work)),
            priority: 0,
            cache: CacheMode::Off,
            input_dir: None,
            outputs_dir: None,
            batch,
            doc: Some("doc".into()),
            files: Vec::new(),
            holding: Default::default(),
            by: None,
            values: Default::default(),
            shown: Default::default(),
        });
    }

    async fn paused(&self) -> QueuePause {
        for _ in 0..4000 {
            if let Some(pause) = self.rt.queue_pause() {
                return pause;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("the queue did not pause");
    }

    /// How many of these runs failed, and how many wait, after a moment in which others could start.
    async fn failed_and_waiting(&self, jobs: &[JobId]) -> (usize, usize) {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let count = |status| {
            let of = |j: &&JobId| self.rt.snapshot(j).unwrap().status == status;
            jobs.iter().filter(of).count()
        };
        (count(JobStatus::Failed), count(JobStatus::Queued))
    }

    async fn end(&self, job: &JobId) -> JobStatus {
        let end = tokio::time::timeout(Duration::from_secs(20), self.rt.wait(job));
        end.await.expect("it ends").unwrap().status
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_worker_that_does_not_start_costs_one_run_not_the_batch() {
    let b = Bench::new("start");
    let jobs = b.batch((0..40).map(|_| in_python()).collect()).await;
    let pause = b.paused().await;
    assert_eq!(b.failed_and_waiting(&jobs).await, (1, 39));
    assert_eq!(pause.reason, PauseReason::Fault);
    let fault = pause.fault.clone().unwrap();
    assert_eq!(
        (&fault.job, fault.worker.as_deref()),
        (&jobs[0], Some("nowhere"))
    );
    let said = &pause.message;
    assert!(
        said.starts_with("Paused: Python could not start, because "),
        "{said}"
    );
    assert!(said.contains("Repair") && said.contains("Resume"), "{said}");
    // Who waits is told why, and the person's own pause does not hide it.
    let waits = b.rt.snapshot(&jobs[1]).unwrap();
    assert_eq!(waits.paused.as_ref(), Some(said));
    assert_eq!(b.rt.pause_queue(false), pause);
    // Trying again costs one more.
    b.rt.resume_queue().await;
    b.paused().await;
    assert_eq!(b.failed_and_waiting(&jobs).await, (2, 38));
    // With the runs gone there is nothing to keep: the next run may try.
    b.rt.cancel_all(&jobs);
    assert_eq!(b.rt.queue_pause(), None);
}

#[tokio::test(flavor = "multi_thread")]
async fn one_run_that_fails_alone_pauses_nothing() {
    let b = Bench::new("alone");
    let jobs = b.batch(vec![in_python()]).await;
    assert_eq!(b.end(&jobs[0]).await, JobStatus::Failed);
    assert_eq!(b.rt.queue_pause(), None);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_same_error_twice_in_a_row_keeps_the_rest() {
    let b = Bench::new("twice");
    let nodes = ["t.fails", "t.ok", "t.fails", "t.fails", "t.ok", "t.ok"];
    let jobs = b.batch(nodes.map(host).to_vec()).await;
    let pause = b.paused().await;
    // The first failure was followed by a good run.
    assert_eq!(b.failed_and_waiting(&jobs).await, (3, 2));
    let fault = pause.fault.unwrap();
    assert_eq!((fault.job, fault.worker), (jobs[3].clone(), None));
    assert!(pause.message.contains("two runs in a row") && pause.message.contains(&fault.error));
    b.rt.resume_queue().await;
    assert_eq!(b.end(&jobs[5]).await, JobStatus::Succeeded);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_bad_value_of_one_run_lets_the_others_go_on() {
    let b = Bench::new("values");
    let nodes = ["t.varies", "t.varies", "t.varies", "t.ok"];
    let jobs = b.batch(nodes.map(host).to_vec()).await;
    assert_eq!(b.end(&jobs[3]).await, JobStatus::Succeeded);
    assert_eq!(b.rt.queue_pause(), None);
    // Runs that are no batch have values of their own, whatever their error says.
    let single: Vec<JobId> = (0..4).map(|_| JobId::fresh()).collect();
    for (job, entry) in single.iter().zip(["t.fails", "t.fails", "t.fails", "t.ok"]) {
        b.queue(job.clone(), host(entry), None);
    }
    for job in &single[..3] {
        assert_eq!(b.end(job).await, JobStatus::Failed);
    }
    assert_eq!(b.end(&single[3]).await, JobStatus::Succeeded);
    assert_eq!(b.rt.queue_pause(), None);
}

#[test]
fn what_differs_between_two_reports_of_one_fault_is_left_out() {
    let failure = |batch: Option<&str>, kind: &str, message: String| {
        let mut state = JobState::new(JobId("j".into()), String::new(), 0);
        state.batch = batch.map(|b| JobId(b.into()));
        let error = ErrorSummary {
            node: Some("n".into()),
            kind: kind.into(),
            message,
            detail: None,
            fix: None,
        };
        Failure::of(&state, &error)
    };
    let oom =
        |batch, mb: u32| failure(Some(batch), "out_of_memory", format!("{mb} MB are missing"));
    assert!(oom("b", 20).again(&oom("b", 31)));
    assert!(!oom("b", 20).again(&oom("c", 20)), "another workflow");
    let crash = |exit: u32| {
        failure(
            None,
            "worker_crashed",
            format!("worker crashed (exit {exit})"),
        )
    };
    assert!(crash(1).again(&crash(9)), "the worker is the same for all");
    let bad = |n: u32| failure(Some("b"), "invalid_input", format!("no picture {n}.png"));
    assert!(!bad(1).again(&bad(2)));
    assert!(bad(1).again(&bad(1)));
}

#[test]
fn files_another_graft_changed_are_said_in_plain_words() {
    let error = graft_protocol::ErrorInfo {
        kind: graft_protocol::ErrorKind::Dependency,
        message: "plugin graft.core: its declarations changed since the manifest was built".into(),
        detail: None,
        hint: None,
    };
    let no = NoStart::new(&EnvId("e".into()), &WorkerError::Init(error));
    assert!(no.why.contains("another Graft"), "{}", no.why);
    assert!(no.error.contains("declarations changed"));
}
