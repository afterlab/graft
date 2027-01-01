//! Lists of runs, counts of batches and the log of each run, with host nodes that do as the test says.

use super::*;
use crate::{
    CacheMode, JobSpec,
    exec::JobState,
    storage::{
        StorageLimits,
        tests::{folder, node, plan, runtime},
    },
    turns::{Ask, Lane},
};
use graft_std::{NodeError, RustNode};
use graft_types::NodeSpec;
use serde_json::json;
use std::{path::PathBuf, sync::Arc, sync::LazyLock, time::Duration};

static GOOD: LazyLock<RustNode> = LazyLock::new(|| RustNode {
    spec: spec(),
    run: |_, _| {
        std::thread::sleep(Duration::from_millis(3));
        Ok(Default::default())
    },
    want: None,
});
static FAILS: LazyLock<RustNode> = LazyLock::new(|| RustNode {
    spec: spec(),
    run: |_, _| Err(NodeError::Invalid("the lookup table is gone".into())),
    want: None,
});

fn spec() -> NodeSpec {
    serde_json::from_value(json!({
        "id": "Step", "version": "1.0", "title": "Step", "category": "t", "inputs": [], "outputs": [],
        "output_node": true, "implementations": [{"worker": "rust", "entry": "t.ok"}]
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

impl Bench {
    fn new(name: &str) -> Self {
        let dir = folder(&format!("runs-{name}"));
        let limits = StorageLimits {
            temp: 1 << 40,
            cache: 1 << 40,
            keep_free: 0,
        };
        let rt = runtime(&dir, limits);
        rt.set_rust_nodes(|entry| match entry {
            "t.ok" => Some(&*GOOD),
            "t.fails" => Some(&*FAILS),
            _ => None,
        });
        Self { rt, dir }
    }

    fn queue(&self, entry: &str, batch: Option<JobBatch>, by: Option<&str>) -> JobId {
        let work = plan(vec![node("step", spec(), entry, None)]);
        self.rt.enqueue(JobSpec {
            job: JobId::fresh(),
            title: "Fox".into(),
            compile: Box::new(move || Ok(work)),
            priority: 0,
            cache: CacheMode::Off,
            input_dir: None,
            outputs_dir: None,
            batch,
            doc: Some("doc".into()),
            files: Vec::new(),
            holding: Default::default(),
            by: by.map(str::to_owned),
            values: [("step:n".to_owned(), json!(1))].into(),
            shown: Default::default(),
        })
    }

    /// A run that has the worker, without a worker.
    fn with_worker(&self, name: &str) -> (Arc<JobState>, impl Drop + use<>) {
        let state = Arc::new(JobState::new(JobId(name.into()), String::new(), 0));
        crate::lock(&self.rt.inner.jobs).insert(state.id.clone(), state.clone());
        let mut slot = self.rt.inner.turns.join(Ask {
            job: state.id.clone(),
            priority: 0,
            seq: 0,
            lane: Lane::default(),
            worker: true,
            begun: false,
        });
        (state, slot.try_recv().expect("the worker is free"))
    }

    fn lines(&self, name: &str) -> Vec<String> {
        self.rt.run_log(&JobId(name.into())).unwrap().lines
    }
}

fn of(first: &JobId, index: u32, total: u32) -> Option<JobBatch> {
    Some(JobBatch {
        first: first.clone(),
        index,
        total,
    })
}

/// A long batch keeps its counts and its failed runs when the oldest runs are no longer kept.
#[tokio::test(flavor = "multi_thread")]
async fn a_batch_of_1490_runs_is_counted_whole() {
    let b = Bench::new("long");
    let first = JobId("j0".into());
    let mut last = None;
    for index in 1..=1490 {
        // Errors that do not follow each other pause nothing.
        let entry = if index % 10 == 1 { "t.fails" } else { "t.ok" };
        last = Some(b.queue(entry, of(&first, index, 1490), Some("Codex")));
        if index == 3 {
            b.rt.wait(last.as_ref().unwrap()).await;
            b.rt.pause_queue(false);
        }
    }
    let now = b.rt.batches().remove(0);
    assert_eq!((now.done, now.failed.len(), now.waiting), (2, 1, 1487));
    let left = now.left_ms.expect("three have ended");
    assert!(left < 1_490_000, "{left}");
    b.rt.resume_queue().await;
    b.rt.wait(&last.unwrap()).await;
    let now = b.rt.batches().remove(0);
    assert_eq!((now.total, now.done, now.failed.len()), (1490, 1341, 149));
    assert_eq!((now.running, now.waiting, now.left_ms), (0, 0, None));
    assert_eq!(
        (now.title.as_str(), now.by.as_deref()),
        ("Fox", Some("Codex"))
    );
    assert!(b.rt.snapshot(&now.failed[0]).is_none(), "it is an old run");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_is_told_in_one_line_with_its_time_and_values() {
    let b = Bench::new("short");
    b.rt.pause_queue(false);
    let first = b.queue("t.fails", None, None);
    let second = b.queue("t.ok", None, Some("Codex"));
    let runs = b.rt.runs();
    assert_eq!(runs[0].job, second, "the newest first");
    assert!(runs[0].elapsed_ms.is_none() && runs[0].values["step:n"] == 1);
    b.rt.resume_queue().await;
    b.rt.wait(&first).await;
    let ok = b.rt.wait(&second).await.unwrap();
    assert!(ok.elapsed_ms.is_some() && ok.values["step:n"] == 1);
    let took = b.rt.snapshot(&second).unwrap().elapsed_ms;
    tokio::time::sleep(Duration::from_millis(5)).await;
    assert_eq!(
        b.rt.snapshot(&second).unwrap().elapsed_ms,
        took,
        "it stands"
    );
    let runs = b.rt.runs();
    assert!(runs[1].error.as_ref().unwrap().contains("lookup table"));
    assert_eq!(
        (runs[1].by.as_deref(), runs[0].by.as_deref()),
        (None, Some("Codex"))
    );
    let made = b.rt.manifest(&second).unwrap();
    assert_eq!(made.values["step:n"], 1, "the record has them");
}

/// One that was cancelled and comes back is counted once.
#[tokio::test(flavor = "multi_thread")]
async fn a_run_that_comes_back_is_no_longer_cancelled() {
    let b = Bench::new("back");
    b.rt.pause_queue(false);
    let first = JobId("j0".into());
    let one = b.queue("t.ok", of(&first, 1, 2), None);
    let two = b.queue("t.ok", of(&first, 2, 2), None);
    b.rt.cancel(&two);
    let now = b.rt.batches().remove(0);
    assert_eq!((now.cancelled, now.waiting), (vec![two], 1));
    let again = b.queue("t.ok", of(&first, 2, 2), None);
    assert_eq!(b.rt.batches()[0].waiting, 2);
    b.rt.resume_queue().await;
    b.rt.wait(&one).await;
    b.rt.wait(&again).await;
    let now = b.rt.batches().remove(0);
    assert_eq!((now.done, now.cancelled.len()), (2, 0));
}

/// What the worker says goes to the run that has it, and a moment later still to the one that had it.
#[tokio::test]
async fn the_log_of_two_runs_in_a_row_is_kept_apart() {
    let b = Bench::new("log");
    let say = |text: &str| b.rt.inner.log("info", "worker:core", text.into());
    say("before any run");
    let (_, slot) = b.with_worker("one");
    say("loading\n\n10%\r20%");
    drop(slot);
    say("Traceback of one");
    let (_, slot) = b.with_worker("two");
    say("loading two");
    drop(slot);
    assert_eq!(b.lines("one"), ["loading", "20%", "Traceback of one"]);
    assert_eq!(b.lines("two"), ["loading two"]);
}

#[test]
fn a_log_keeps_its_last_lines_and_where_the_error_was() {
    let mut log = JobLog::default();
    for n in 0..300 {
        if n == 250 {
            log.error();
        }
        log.add("worker:core", &format!("line {n}"));
    }
    log.error();
    assert_eq!((log.lines.len(), log.gone), (LINES, 100));
    assert_eq!(log.error_at, Some(250), "the first one counts");
    // Letters of more than one byte are not cut in two, and many long lines stay within the bytes.
    for _ in 0..LINES {
        log.add("step", &"ä".repeat(5000));
    }
    assert!(log.bytes <= BYTES && log.lines.len() < 20);
    assert_eq!(log.lines[0].chars().count(), LINE + 1);
    for n in 0..100 {
        log.warn("step", &format!("{}", n % 60));
    }
    assert_eq!(log.warnings.len(), WARNINGS);
}

#[test]
fn what_a_node_logs_is_there_once_with_its_name() {
    let mut log = JobLog::default();
    log.add("node:up/load", "reading x: 3 files");
    log.add("worker:core", "[info] graft_core.load: reading x: 3 files");
    log.add("worker:core", "[info] graft_core.load: then");
    log.add("node:up/load", "then");
    log.add("worker:core", "[info] graft_worker: then something else");
    assert_eq!(
        Vec::from(log.lines.clone()),
        [
            "node:up/load: reading x: 3 files",
            "node:up/load: then",
            "[info] graft_worker: then something else"
        ]
    );
    assert_eq!(log.bytes, log.lines.iter().map(String::len).sum::<usize>());
}

/// The newest fifty have their lines.
#[tokio::test(flavor = "multi_thread")]
async fn an_old_run_says_that_its_log_is_gone() {
    let b = Bench::new("old");
    let mut jobs = Vec::new();
    for _ in 0..=KEEP_LOGS {
        let job = b.queue("t.ok", None, None);
        b.rt.wait(&job).await;
        jobs.push(job);
    }
    // The last one is put away a moment after it is seen to end.
    while !b.rt.run_log(&jobs[0]).unwrap().dropped {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(!b.rt.run_log(&jobs[1]).unwrap().dropped);
}
