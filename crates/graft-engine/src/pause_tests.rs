//! The queue paused and resumed, and the runs of a batch one after the other: jobs of a host node that goes on when the
//! test says so.

use super::*;
use crate::{
    CacheMode, JobBatch, JobId, JobSpec, JobStatus, RunEvent,
    storage::StorageLimits,
    storage::tests::{folder, node, plan, runtime},
};
use graft_types::NodeSpec;
use serde_json::json;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Condvar, LazyLock, Mutex, atomic},
    time::Duration,
};

/// What the nodes of one test did: they wait until they may end.
#[derive(Default)]
struct Gate {
    /// Nodes that began, those that work now, and the most that worked at once.
    state: Mutex<(u32, u32, u32)>,
    may: Mutex<u32>,
    bell: Condvar,
}

/// The gate of each test, by the folder its files go to.
static GATES: LazyLock<Mutex<HashMap<PathBuf, Arc<Gate>>>> = LazyLock::new(Mutex::default);

static WAIT: LazyLock<graft_std::RustNode> = LazyLock::new(|| graft_std::RustNode {
    spec: spec(),
    run: |ctx, _| {
        let session = ctx.temp_dir.and_then(|d| d.parent()).expect("a session");
        let gate = crate::lock(&GATES)[session].clone();
        {
            let mut s = crate::lock(&gate.state);
            (s.0, s.1) = (s.0 + 1, s.1 + 1);
            s.2 = s.2.max(s.1);
        }
        let mut may = crate::lock(&gate.may);
        while *may == 0 {
            may = gate.bell.wait(may).unwrap();
        }
        *may -= 1;
        drop(may);
        crate::lock(&gate.state).1 -= 1;
        Ok(Default::default())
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

struct Bench {
    rt: Runtime,
    dir: PathBuf,
    gate: Arc<Gate>,
    room: Arc<atomic::AtomicU64>,
}

impl Drop for Bench {
    fn drop(&mut self) {
        self.let_go(10_000);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Bench {
    fn new(name: &str) -> Self {
        let dir = folder(name);
        let limits = StorageLimits {
            temp: 1 << 40,
            cache: 1 << 40,
            keep_free: 100,
        };
        let rt = runtime(&dir, limits);
        rt.set_rust_nodes(|entry| (entry == "t.wait").then(|| &*WAIT));
        let gate = Arc::new(Gate::default());
        crate::lock(&GATES).insert(rt.config.temp_dir.clone(), gate.clone());
        let room = Arc::new(atomic::AtomicU64::new(1000));
        let free = room.clone();
        rt.inner
            .storage
            .set_free(move |_| Some(free.load(atomic::Ordering::SeqCst)));
        Self {
            rt,
            dir,
            gate,
            room,
        }
    }

    fn queue(&self, count: u32, doc: &str) -> Vec<JobId> {
        let ids: Vec<JobId> = (0..count).map(|_| JobId::fresh()).collect();
        for (id, index) in ids.iter().zip(1..) {
            let work = plan(vec![node("wait", spec(), "t.wait", None)]);
            self.rt.enqueue(JobSpec {
                job: id.clone(),
                title: String::new(),
                compile: Box::new(move || Ok(work)),
                priority: 0,
                cache: CacheMode::Off,
                input_dir: None,
                outputs_dir: None,
                batch: (count > 1).then(|| JobBatch {
                    first: ids[0].clone(),
                    index,
                    total: count,
                }),
                doc: Some(doc.into()),
                files: Vec::new(),
                holding: Default::default(),
                by: None,
                values: Default::default(),
                shown: Default::default(),
            });
        }
        ids
    }

    fn let_go(&self, runs: u32) {
        *crate::lock(&self.gate.may) += runs;
        self.gate.bell.notify_all();
    }

    fn began(&self) -> u32 {
        crate::lock(&self.gate.state).0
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

    fn status(&self, job: &JobId) -> JobStatus {
        self.rt.snapshot(job).unwrap().status
    }

    /// Long enough for a run that should not start to start.
    async fn a_moment(&self) {
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_runs_of_a_batch_go_one_after_the_other() {
    let b = Bench::new("turns");
    let jobs = b.queue(5, "doc");
    let added = b.queue(3, "doc");
    b.until(|b| b.began() == 1).await;
    b.a_moment().await;
    assert_eq!(b.began(), 1, "the others wait for it");
    assert_eq!(b.status(&jobs[1]), JobStatus::Queued);
    let order: Vec<JobId> = [&jobs[1..], &added].concat();
    assert_eq!(b.rt.queued(), order);
    // Another workflow goes beside it, as before.
    b.queue(1, "another");
    b.until(|b| b.began() == 2).await;
    b.let_go(9);
    for job in jobs.iter().chain(&added) {
        assert_eq!(b.rt.wait(job).await.unwrap().status, JobStatus::Succeeded);
    }
    assert_eq!((b.began(), crate::lock(&b.gate.state).2), (9, 2));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_paused_queue_ends_the_run_that_goes_and_starts_no_other() {
    let b = Bench::new("pause");
    let jobs = b.queue(4, "doc");
    b.until(|b| b.began() == 1).await;
    let pause = b.rt.pause_queue(false);
    assert_eq!(pause.reason, PauseReason::User);
    b.let_go(1);
    let first = b.rt.wait(&jobs[0]).await.unwrap();
    assert_eq!(first.status, JobStatus::Succeeded, "it ends as usual");
    // What comes now waits too, also a workflow of its own.
    let more = b.queue(1, "another");
    b.let_go(100);
    b.a_moment().await;
    assert_eq!(b.began(), 1);
    for job in jobs[1..].iter().chain(&more) {
        let snap = b.rt.snapshot(job).unwrap();
        assert_eq!(snap.status, JobStatus::Queued);
        assert_eq!(snap.paused.as_ref(), Some(&pause.message));
    }
    // An agent changes nothing about it, and one that is cancelled ends at once.
    assert_eq!(b.rt.pause_queue(true), pause);
    b.rt.cancel(&jobs[2]);
    assert_eq!(
        b.rt.wait(&jobs[2]).await.unwrap().status,
        JobStatus::Cancelled
    );
    assert_eq!(b.rt.resume_queue().await, None);
    for job in [&jobs[1], &jobs[3], &more[0]] {
        assert_eq!(b.rt.wait(job).await.unwrap().status, JobStatus::Succeeded);
    }
    assert_eq!(b.began(), 4, "each once");
}

/// Room on the disk again does not end what the person paused, and resuming does not start runs on a full disk.
#[tokio::test(flavor = "multi_thread")]
async fn the_two_pauses_do_not_end_each_other() {
    let b = Bench::new("both");
    b.rt.pause_queue(false);
    b.room.store(0, atomic::Ordering::SeqCst);
    let jobs = b.queue(2, "doc");
    b.let_go(2);
    b.rt.inner.make_room(None);
    b.room.store(1000, atomic::Ordering::SeqCst);
    b.rt.inner.make_room(None);
    b.a_moment().await;
    assert_eq!(b.began(), 0);
    assert_eq!(b.rt.queue_pause().unwrap().reason, PauseReason::User);

    b.room.store(0, atomic::Ordering::SeqCst);
    let still = b.rt.resume_queue().await.expect("no room");
    assert_eq!(still.reason, PauseReason::DiskSpace);
    b.a_moment().await;
    assert_eq!(b.began(), 0);
    b.room.store(1000, atomic::Ordering::SeqCst);
    assert_eq!(b.rt.resume_queue().await, None);
    for job in &jobs {
        assert_eq!(b.rt.wait(job).await.unwrap().status, JobStatus::Succeeded);
    }
}

/// Pause and Resume pressed at every moment of a batch of quick runs: each run goes once, one at a time.
#[tokio::test(flavor = "multi_thread")]
async fn pausing_at_any_moment_loses_and_doubles_no_run() {
    let b = Bench::new("moments");
    b.let_go(10_000);
    let mut events = b.rt.subscribe();
    let jobs = b.queue(60, "doc");
    for n in 0..40 {
        b.rt.pause_queue(n % 3 == 0);
        // After the run that goes, nothing.
        tokio::time::sleep(Duration::from_millis(n % 7)).await;
        b.rt.resume_queue().await;
        tokio::time::sleep(Duration::from_micros(300 * (n % 5))).await;
    }
    for job in &jobs {
        assert_eq!(b.rt.wait(job).await.unwrap().status, JobStatus::Succeeded);
    }
    assert_eq!((b.began(), crate::lock(&b.gate.state).2), (60, 1));
    let mut started = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let RunEvent::JobStarted { job } = event {
            started.push(job);
        }
    }
    assert_eq!(started, jobs, "in their order");
}
