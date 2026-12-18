//! More scenarios: cancel during worker start-up, the job queue with
//! a Rust-only job beside two worker jobs, model-set swaps with the worker's own load counts, prefetch
//! after a worker restart, releases at the end of map elements, the out-of-memory fix transaction (with
//! the demo's loader stand-in and with the diagnostic memory-mode loader), and whole-type variables bound
//! by constants.

use crate::{graphs, support::*};
use graft_engine::*;
use graft_graph::{Origin, Scope};
use graft_types::{NodeId, PortName};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

pub fn worker_pid(rt: &Runtime) -> Option<u32> {
    rt.workers.workers().into_iter().find_map(|w| w.pid)
}

/// Counts log lines whose source starts with `source` and whose message contains `needle`.
fn counter(rt: &Runtime, source: &'static str, needle: &'static str) -> Arc<AtomicUsize> {
    let n = Arc::new(AtomicUsize::new(0));
    let (c, mut rx) = (n.clone(), rt.subscribe());
    tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            if let RunEvent::Log {
                source: s, message, ..
            } = ev
                && s.starts_with(source)
                && message.contains(needle)
            {
                c.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    n
}

/// Scheduler swaps and the worker's own model loads, counted from the moment it is made.
struct Loads {
    swaps: Arc<AtomicUsize>,
    loads: Arc<AtomicUsize>,
    reloads: Arc<AtomicUsize>,
    prefetches: Arc<AtomicUsize>,
    declined: Arc<AtomicUsize>,
}

impl Loads {
    fn new(rt: &Runtime) -> Self {
        Self {
            swaps: counter(rt, "scheduler", "model set swap"),
            loads: counter(rt, "worker:", "graft.models: loaded"),
            reloads: counter(rt, "worker:", "graft.models: reloaded"),
            prefetches: counter(rt, "scheduler", ": prefetch "),
            declined: counter(rt, "scheduler", "no prefetch of"),
        }
    }

    fn report(&self, what: &str) {
        let n = |a: &Arc<AtomicUsize>| a.load(Ordering::Relaxed);
        say(format!(
            "DEMO    {what}: scheduler model-set swaps {}; worker model loads {} (first loads) + reloads {} = {} loads; prefetches sent {}, declined {}",
            n(&self.swaps),
            n(&self.loads),
            n(&self.reloads),
            n(&self.loads) + n(&self.reloads),
            n(&self.prefetches),
            n(&self.declined)
        ));
    }
}

/// Cancel while the worker is still starting: before the fix the task was sent anyway and ran its 10 s.
pub async fn cancel_start(o: &Options) {
    let demo = Demo::start(o.clone());
    let mut rx = demo.rt.subscribe();
    let id = demo
        .rt
        .enqueue(demo.job(&graphs::sleep(10.0, 50), CacheMode::Off));
    while let Some(ev) = rx.recv().await {
        if let RunEvent::WorkerState { state, .. } = &ev
            && state.starts_with("starting")
        {
            break;
        }
    }
    let t = Instant::now();
    say(format!(
        "DEMO    cancel {} while its worker is starting (the Sleep task would run 10 s)",
        id.0
    ));
    demo.rt.cancel(&id);
    let s = demo.rt.wait(&id).await.expect("job");
    say(format!(
        "DEMO    job ended {:?} {} ms after cancel",
        s.status,
        t.elapsed().as_millis()
    ));
    summary(&demo.rt, &s);
    tokio::time::sleep(Duration::from_millis(300)).await;
    say("--- the worker is up and takes the next job");
    demo.run(&graphs::short("after the cancel"), CacheMode::Off)
        .await;
    demo.stop().await;
}

/// Two worker jobs and a Rust-only job queued behind them: the Rust-only job runs at once.
pub async fn queue(o: &Options) {
    let demo = Demo::start(o.clone());
    demo.run(&graphs::short("warm up"), CacheMode::Off).await;
    say(
        "--- enqueue job 1 (Sleep 3 s, worker), job 2 (Sleep 1 s, worker), job 3 (Rust only), in this order",
    );
    let j1 = demo
        .rt
        .enqueue(demo.job(&graphs::sleep(3.0, 15), CacheMode::Off));
    let j2 = demo
        .rt
        .enqueue(demo.job(&graphs::sleep(1.0, 5), CacheMode::Off));
    let j3 = demo
        .rt
        .enqueue(demo.job(&graphs::rust_only("queued third"), CacheMode::Off));
    let s3 = demo.rt.wait(&j3).await.expect("job 3");
    let status = |j: &JobId| {
        demo.rt
            .snapshot(j)
            .map(|s| format!("{:?}", s.status))
            .unwrap_or_default()
    };
    say(format!(
        "DEMO    job 3 finished {:?}; at that moment job 1 is {}, job 2 is {}",
        s3.status,
        status(&j1),
        status(&j2)
    ));
    for (n, j) in [(1, &j1), (2, &j2)] {
        let s = demo.rt.wait(j).await.expect("job");
        say(format!("DEMO    job {n} finished {:?}", s.status));
    }
    demo.stop().await;
}

/// A map over four prompts using model A, then model B, under a RAM budget that holds one of them.
pub async fn swap(o: &Options) {
    for order in [RunOrder::Scored, RunOrder::Fifo] {
        say(format!(
            "--- run order {order:?}; worker RAM budget 600 MiB, two 400 MiB fake models (only one fits)"
        ));
        let demo = Demo::start(Options {
            run_order: order,
            ram_budget_mb: Some(600),
            ..o.clone()
        });
        let loads = Loads::new(&demo.rt);
        demo.run(&graphs::swap(4, 0), CacheMode::Off).await;
        loads.report(&format!("{order:?}, 4 elements x 2 model sets"));
        demo.stop().await;
    }
}

/// Prefetch that fits: after a worker restart nothing is loaded, so while the first model set runs
/// the next one is prefetched into free room and the swap needs no reload.
pub async fn swap_restart(o: &Options) {
    say(
        "--- RAM budget 1000 MiB, two 400 MiB fake models; run 1 loads both, then the worker is killed",
    );
    let demo = Demo::start(Options {
        ram_budget_mb: Some(1000),
        ..o.clone()
    });
    demo.run(&graphs::swap(4, 0), CacheMode::Use).await;
    let pid = worker_pid(&demo.rt).expect("worker running");
    say(format!(
        "DEMO    kill -9 {pid}: the new worker starts empty; the loaders stay cached (descriptor-backed handles)"
    ));
    let _ = std::process::Command::new("kill")
        .arg("-9")
        .arg(pid.to_string())
        .status();
    tokio::time::sleep(Duration::from_millis(1500)).await;
    say("--- run 2: other prompts (new map elements), same loaders (memory-cache hits)");
    let loads = Loads::new(&demo.rt);
    demo.run(&graphs::swap(4, 10), CacheMode::Use).await;
    loads.report("run 2 after the restart");
    demo.stop().await;
}

/// A map with the cache off: each element's tensor is released when the element ends.
pub async fn release(o: &Options) {
    let demo = Demo::start(o.clone());
    let released = counter(&demo.rt, "release", "released");
    demo.run(&graphs::release_map(4), CacheMode::Off).await;
    say(format!(
        "DEMO    {} release message(s); see the 'release' log lines above (one per map element)",
        released.load(Ordering::Relaxed)
    ));
    demo.stop().await;
}

/// A map whose first element finishes its work last: the output node of every element still runs in
/// list order (what Save image's file numbers rely on). Exits non-zero on another order.
pub async fn order(o: &Options) {
    let _ = std::fs::remove_file(order_log());
    let delays = [300, 200, 100, 0];
    let demo = Demo::start(o.clone());
    demo.run(&graphs::order_map(&delays), CacheMode::Off).await;
    demo.stop().await;
    let got: Vec<i64> = std::fs::read_to_string(order_log())
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect();
    let ok = got == delays;
    say(format!(
        "DEMO    output nodes ran in order {got:?} (list order {delays:?}): {}",
        if ok { "PASS" } else { "FAIL" }
    ));
    if !ok {
        std::process::exit(1);
    }
}

/// Prints the failed job's fix (`ErrorSummary.fix`, `Runtime::failure_fix`) and applies it to `doc`
/// through an editing session, showing `loader`'s `memory_mode` before and after. The fixed
/// document, or None when the job offered no fix.
pub fn apply_fix(
    demo: &Demo,
    doc: &graft_graph::GraphDoc,
    s: &JobSnapshot,
    loader: &str,
) -> Option<graft_graph::GraphDoc> {
    let Some(error) = s.error.clone() else {
        say("DEMO    the job did not fail: no fix");
        return None;
    };
    say(format!(
        "DEMO    ErrorSummary as JSON: {}",
        serde_json::to_string(&error).unwrap_or_default()
    ));
    let Some(fix) = demo.rt.failure_fix(&s.job) else {
        say("DEMO    Runtime::failure_fix: None");
        return None;
    };
    say(format!(
        "DEMO    Runtime::failure_fix equals ErrorSummary.fix: {}",
        error.fix.as_ref() == Some(&fix)
    ));
    say(format!(
        "DEMO    fix transaction: {}",
        serde_json::to_string(&fix).unwrap_or_default()
    ));
    let (mut session, _) = demo.session(doc);
    let mode = |s: &graft_graph::Session| {
        let d = s.snapshot();
        d.node(&Scope::Root, &NodeId::new(loader))
            .and_then(|n| n.inputs.get(&PortName::new("memory_mode")).cloned())
    };
    say(format!(
        "DEMO    before the fix: {loader}.memory_mode = {:?}",
        mode(&session)
    ));
    match session.apply(fix, Origin::Ui, None) {
        Ok(applied) => say(format!(
            "DEMO    applied {:?} (revision {:?}); {loader}.memory_mode = {:?}",
            applied.changes,
            applied.revision,
            mode(&session)
        )),
        Err(e) => say(format!("DEMO    the fix did not apply: {e}")),
    }
    Some((*session.snapshot()).clone())
}

/// Out of memory twice behind a node with a `memory_mode` input: the error carries the fix, and the
/// fix applies to the document as an ordinary edit transaction.
pub async fn oom_fix(o: &Options) {
    let demo = Demo::start(o.clone());
    let doc = graphs::oom_fix();
    let s = demo.run(&doc, CacheMode::Off).await;
    let Some(fixed) = apply_fix(&demo, &doc, &s, "n_loader") else {
        demo.stop().await;
        return;
    };
    say(
        "--- the fixed document runs again (the diagnostic Crash fails whatever the mode; the stand-in reports the mode it got)",
    );
    let s2 = demo.run(&fixed, CacheMode::Off).await;
    say(format!(
        "DEMO    fix offered now: {:?}",
        s2.error.and_then(|e| e.fix).map(|t| t.label)
    ));
    demo.stop().await;
}

/// The diagnostic memory-mode loader feeding a node that runs out of memory: in `auto` the one retry
/// (`hints.oom_retry`) succeeds; in `gpu` the failure carries the fix that sets the loader to
/// `model_offload`, and the fixed document runs.
pub async fn oom_diag(o: &Options) {
    let demo = Demo::start(o.clone());
    say("--- loader memory_mode = auto: out of memory in gpu, retried once, fits in model_offload");
    demo.run(&graphs::oom_diag("auto"), CacheMode::Off).await;
    say(
        "--- loader memory_mode = gpu: out of memory, no automatic retry (not auto); the failure offers the fix",
    );
    let doc = graphs::oom_diag("gpu");
    let s = demo.run(&doc, CacheMode::Off).await;
    if let Some(fixed) = apply_fix(&demo, &doc, &s, "n_load") {
        say("--- the fixed document runs again");
        let s2 = demo.run(&fixed, CacheMode::Off).await;
        say(format!(
            "DEMO    after the fix: {:?}, fix offered now: {:?}",
            s2.status,
            s2.error.and_then(|e| e.fix).map(|t| t.label)
        ));
    }
    demo.stop().await;
}

/// Echo fed only by constants: the editor and the compiler bind `T` from them; a list constant
/// leaves `T` unbound and the reader's link is a compile error, not a silent null.
pub async fn typing(o: &Options) {
    let demo = Demo::start(o.clone());
    let doc = graphs::typing_const();
    let (session, _) = demo.session(&doc);
    for n in ["n_echo_int", "n_echo_text"] {
        let p = session.port_types(&Scope::Root, &NodeId::new(n));
        say(format!(
            "EDITOR  {n}: inputs {:?} outputs {:?}",
            p.inputs, p.outputs
        ));
    }
    say(format!(
        "EDITOR  validate: {:?}",
        session
            .validate()
            .0
            .iter()
            .map(|d| format!("{} {}", d.code, d.message))
            .collect::<Vec<_>>()
    ));
    demo.run(&doc, CacheMode::Off).await;
    say("--- a list constant does not bind T");
    demo.run(&graphs::typing_unbound(), CacheMode::Off).await;
    demo.stop().await;
}
