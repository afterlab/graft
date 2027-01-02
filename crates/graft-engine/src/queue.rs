//! The job queue: `Queued → Compiling → Running → Succeeded | Failed | Cancelled`. A job is compiled
//! when it reaches the head (latest seed state and model index) and commits its seeds then. Jobs with
//! worker nodes run one at a time, in queue order; jobs of only Rust nodes, or whose outputs are all
//! cached, run at once alongside, also while a worker job waits for its turn. The runs of a batch start one after the
//! other (`turns`). A paused queue (`Inner::pause`) starts no job; the one that runs goes on.

use crate::{
    CacheMode,
    exec::{BodyData, Instance, JobCtx, JobState},
    jobs::*,
    manifest::*,
    outputs,
    runtime::{Inner, Queued},
    turns::{Ask, Lane, Slot},
};
use graft_compile::{Body, ExecTarget, Plan, PlanNode};
use graft_types::{ConstValue, ModelRef};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
    time::Instant,
};
use tokio::sync::oneshot;

fn set_status(inner: &Inner, state: &JobState, status: JobStatus) {
    {
        let mut ran = crate::lock(&state.ran);
        match status {
            JobStatus::Running => ran.0 = Some(Instant::now()),
            JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled => {
                ran.1 = ran.0.map(|began| began.elapsed().as_millis() as u64);
                drop(ran);
                inner.batches.ended(state, status);
            }
            _ => {}
        }
    }
    crate::lock(&state.snap).status = status;
    // Kept also while nobody waits for the job yet: who asks later sees how it ended.
    state.status.send_replace(status);
    if status == JobStatus::Running {
        inner.events.send(RunEvent::JobStarted {
            job: state.id.clone(),
        });
    }
}

/// Ends a job that never ran (cancelled in the queue, or failed to compile).
pub(crate) fn finish_unstarted(
    inner: &Inner,
    state: &JobState,
    status: JobStatus,
    error: Option<ErrorSummary>,
) {
    crate::lock(&state.snap).error = error.clone();
    inner.run_ended(state, status, error.as_ref());
    set_status(inner, state, status);
    inner.storage.forget(&state.id);
    inner.retire(state);
    inner.events.send(RunEvent::JobFinished {
        job: state.id.clone(),
        status,
        outputs: Vec::new(),
        error,
    });
}

fn first(q: &[Queued]) -> Option<usize> {
    (0..q.len()).max_by_key(|&i| (q[i].state.priority, std::cmp::Reverse(q[i].seq)))
}

fn pop(inner: &Inner) -> Option<Queued> {
    let mut q = crate::lock(&inner.queue);
    let best = first(&q)?;
    Some(q.remove(best))
}

/// Where the first waiting job saves its files.
fn next_outputs(inner: &Inner) -> Option<std::path::PathBuf> {
    let q = crate::lock(&inner.queue);
    let spec = &q[first(&q)?].spec;
    Some(
        spec.outputs_dir
            .clone()
            .unwrap_or_else(|| inner.outputs_dir()),
    )
}

/// The disk has room for the next job (see `Inner::make_room`).
async fn room(inner: &Arc<Inner>, outputs: Option<std::path::PathBuf>) -> bool {
    let look = move |i: &Inner| i.make_room(outputs.as_deref());
    crate::storage::off_thread(inner, look)
        .await
        .unwrap_or(true)
}

pub(crate) async fn dispatch(inner: Arc<Inner>) {
    loop {
        let wake = inner.queue_wake.notified();
        tokio::pin!(wake);
        wake.as_mut().enable();
        let resumed = inner.storage.resumed.notified();
        tokio::pin!(resumed);
        resumed.as_mut().enable();
        if inner.paused_by().is_some() {
            tokio::select! {
                () = wake => {}
                () = resumed => {}
            }
            continue;
        }
        let outputs = next_outputs(&inner);
        if outputs.is_none() && inner.storage.paused().is_none() {
            wake.await;
            continue;
        }
        if !room(&inner, outputs).await {
            tokio::select! {
                () = wake => {}
                () = resumed => {}
            }
            continue;
        }
        let Some(Queued { spec, state, seq }) = pop(&inner) else {
            continue;
        };
        if state.cancel.is_set() {
            finish_unstarted(&inner, &state, JobStatus::Cancelled, None);
            continue;
        }
        set_status(&inner, &state, JobStatus::Compiling);
        let compiled = tokio::task::spawn_blocking(spec.compile).await;
        let plan = match compiled {
            Ok(Ok(plan)) => plan,
            Ok(Err(diags)) => {
                let errors: Vec<String> = diags
                    .0
                    .iter()
                    .filter(|d| d.severity == graft_graph::Severity::Error)
                    .map(|d| format!("{}: {}", d.code, d.message))
                    .collect();
                let message = errors
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "the graph did not compile".into());
                let error = ErrorSummary {
                    node: None,
                    kind: "invalid_graph".into(),
                    message,
                    detail: Some(errors.join("\n")),
                    fix: None,
                };
                finish_unstarted(&inner, &state, JobStatus::Failed, Some(error));
                continue;
            }
            Err(e) => {
                let error = ErrorSummary {
                    node: None,
                    kind: "internal".into(),
                    message: format!("compiler panicked: {e}"),
                    detail: None,
                    fix: None,
                };
                finish_unstarted(&inner, &state, JobStatus::Failed, Some(error));
                continue;
            }
        };
        // Every node the job will run is listed from the start, so job snapshots (and progress totals
        // built from them) cover the whole job rather than only the nodes reached so far.
        {
            let mut snap = crate::lock(&state.snap);
            for n in &plan.nodes {
                snap.nodes
                    .entry(n.path.0.clone())
                    .or_insert(NodeRunState::Queued);
            }
        }
        // Committed now, so the next job compiled (possibly before this one starts) sees them.
        // A run that holds something is a test: the next real run draws the same seeds as without it.
        if !plan.seeds_given
            && spec.holding.is_none()
            && let Some(seeds) = crate::lock(&inner.seeds).clone()
        {
            seeds.commit(&plan.graph_id, &plan.seeds);
        }
        // The job takes its place here, so the dispatcher goes on to the jobs behind it: a Rust-only job
        // behind a waiting worker job starts at once.
        set_status(&inner, &state, JobStatus::Queued);
        let turn = inner.turns.join(Ask {
            job: state.id.clone(),
            priority: state.priority,
            seq,
            lane: Lane {
                batch: spec.batch.map(|b| b.first),
                doc: spec.doc.clone(),
            },
            worker: needs_worker(&inner, &plan, spec.cache),
            begun: false,
        });
        let bits = Bits {
            cache: spec.cache,
            input_dir: spec.input_dir,
            outputs_dir: spec.outputs_dir,
            doc: spec.doc,
            holding: spec.holding,
            shown: spec.shown,
        };
        tokio::spawn(start_job(inner.clone(), state, plan, bits, seq, turn));
    }
}

/// Waits for the job's turn (cancel ends the job unstarted), then runs it.
pub(crate) async fn start_job(
    inner: Arc<Inner>,
    state: Arc<JobState>,
    plan: Plan,
    bits: Bits,
    seq: u64,
    turn: oneshot::Receiver<Slot>,
) {
    let slot = tokio::select! {
        slot = turn => slot.ok(),
        () = state.cancel.wait() => {
            inner.turns.leave(&BTreeSet::from([&state.id]));
            None
        }
    };
    if state.cancel.is_set() {
        finish_unstarted(&inner, &state, JobStatus::Cancelled, None);
        return;
    }
    run_job(inner, state, plan, bits, seq, slot).await;
}

fn uses_workers(nodes: &[PlanNode], regions: &[graft_compile::Region]) -> bool {
    nodes.iter().any(|n| matches!(n.exec, ExecTarget::Worker { .. }))
        || regions.iter().any(|r| {
            uses_workers(&r.body.nodes, &r.body.regions)
                || matches!(&r.kind, graft_compile::RegionKind::If { otherwise, .. } if uses_workers(&otherwise.nodes, &otherwise.regions))
        })
}

/// A job needs the worker slot unless it has no worker nodes or every node it must run is a valid
/// memory-cache hit.
fn needs_worker(inner: &Inner, plan: &Plan, cache: CacheMode) -> bool {
    if !uses_workers(&plan.nodes, &plan.regions) {
        return false;
    }
    if cache != CacheMode::Use {
        return true;
    }
    let targets = plan.outputs.iter().map(|o| o.node).chain(
        plan.nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.spec.output_node || n.spec.effect.is_some())
            .map(|(i, _)| i),
    );
    !targets.into_iter().all(|i| {
        plan.nodes[i]
            .key
            .is_some_and(|k| inner.memory.get(&k).is_some_and(|o| inner.readable(&o)))
    })
}

#[derive(Default)]
pub(crate) struct Bits {
    cache: CacheMode,
    input_dir: Option<std::path::PathBuf>,
    outputs_dir: Option<std::path::PathBuf>,
    doc: Option<String>,
    holding: crate::Holding,
    shown: BTreeMap<String, (String, String)>,
}

fn walk<'a>(
    nodes: &'a [PlanNode],
    regions: &'a [graft_compile::Region],
    out: &mut Vec<&'a PlanNode>,
) {
    out.extend(nodes);
    for r in regions {
        walk(&r.body.nodes, &r.body.regions, out);
        if let graft_compile::RegionKind::If { otherwise, .. } = &r.kind {
            walk(&otherwise.nodes, &otherwise.regions, out);
        }
    }
}

/// The manifest as far as it is known at the start: resolved graph, seeds, models, plugins.
fn initial_manifest(inner: &Inner, plan: &Plan, state: &JobState) -> RunManifest {
    let mut all = Vec::new();
    walk(&plan.nodes, &plan.regions, &mut all);
    let mut models: Vec<ModelRef> = Vec::new();
    let mut plugins = BTreeMap::new();
    let registry = inner.nodes.get();
    for n in &all {
        for c in n.inputs.values() {
            if let graft_compile::PlanInput::Const(ConstValue::ModelFile(m)) = c {
                let mut m = m.clone();
                if m.sha256.is_none() {
                    m.sha256 = inner.models.resolve(&m).and_then(|e| e.sha256);
                }
                if !models.contains(&m) {
                    models.push(m);
                }
            }
        }
        if let graft_types::NodeTypeRef::Plugin { plugin, .. } = &n.ty
            && let Some(p) = registry.plugin(plugin)
        {
            let m = &p.manifest;
            plugins.insert(
                m.name.to_string(),
                PluginRecord {
                    name: m.name.to_string(),
                    version: m.version.to_string(),
                    manifest_hash: m.manifest_hash.clone(),
                    code_hash: m.code_hash.clone(),
                },
            );
        }
    }
    let (assets, prompts) = asset_records(&plan.assets);
    RunManifest {
        format: MANIFEST_FORMAT.into(),
        version: MANIFEST_VERSION,
        job: state.id.0.clone(),
        created: graft_types::fs_util::rfc3339_now(),
        app: AppInfo::current(),
        graph: serde_json::to_value(&plan.resolved).unwrap_or_default(),
        seeds: plan.seeds.iter().map(|(k, v)| (k.0.clone(), *v)).collect(),
        values: crate::lock(&state.snap).values.clone(),
        models,
        plugins: plugins.into_values().collect(),
        assets,
        prompts,
        workers: Vec::new(),
        outputs: Vec::new(),
        timings: Timings::default(),
        cache: CacheStats::default(),
    }
}

async fn run_job(
    inner: Arc<Inner>,
    state: Arc<JobState>,
    plan: Plan,
    bits: Bits,
    seq: u64,
    slot: Option<Slot>,
) {
    set_status(&inner, &state, JobStatus::Running);
    let manifest = initial_manifest(&inner, &plan, &state);
    let banks = {
        let src = graft_std::BankSource::new(inner.config.wildcard_dirs.clone())
            .with_document(&plan.resolved.banks);
        match &bits.input_dir {
            Some(d) => src.with_input_dir(d.clone()),
            None => src,
        }
    };
    let job = Arc::new(JobCtx {
        rt: inner.clone(),
        state: state.clone(),
        cache: bits.cache,
        banks,
        input_dir: bits.input_dir,
        outputs_dir: bits.outputs_dir.unwrap_or_else(|| inner.outputs_dir()),
        doc: bits.doc,
        holding: bits.holding,
        shown: bits.shown,
        beside: inner.records.beside(),
        graph_json: serde_json::to_string(&plan.resolved).unwrap_or_default(),
        names: graft_graph::assets::known(&plan.resolved.assets),
        said: Mutex::default(),
        manifest: Mutex::new(manifest),
        outputs: Mutex::default(),
        started: Instant::now(),
        background: Mutex::default(),
        seq,
        slot: tokio::sync::Mutex::new(slot),
    });
    let Plan {
        nodes,
        regions,
        outputs: outs,
        folded,
        ..
    } = plan;
    // Constant nodes the compiler already evaluated (primitives, pure helpers): their values exist.
    for path in folded {
        job.set_node(&path.0, NodeRunState::Done { ms: 0 });
    }
    let root = Instance::root(
        job.clone(),
        BodyData::new(Body {
            nodes,
            regions,
            outputs: outs,
            given: Vec::new(),
        }),
    );
    let result = root.run_body().await;
    for path in job.unread(&root.body) {
        job.not_run(&path, "nothing that ran reads it".into());
    }
    let background: Vec<_> = std::mem::take(&mut *crate::lock(&job.background));
    for t in background {
        let _ = t.await;
    }
    // Before the next job starts: what this one made and no cache keeps goes, and the cache is back within
    // its limits.
    root.finish();
    drop(root);
    inner.results_changed();
    let error = crate::lock(&state.snap).error.clone();
    let status = match (&error, &result) {
        (Some(_), _) => JobStatus::Failed,
        (
            None,
            Err(crate::exec::Fail::Error {
                node,
                kind,
                message,
                detail,
            }),
        ) => {
            let fix = crate::lock(&state.fix).clone();
            crate::lock(&state.snap).error = Some(ErrorSummary {
                node: node.clone(),
                kind: kind.clone(),
                message: message.clone(),
                detail: detail.clone(),
                fix,
            });
            JobStatus::Failed
        }
        _ if state.cancel.is_set() => JobStatus::Cancelled,
        _ => JobStatus::Succeeded,
    };
    // The next job starts only when this one's fault would not stop it too, and when there is room for it.
    let error = crate::lock(&state.snap).error.clone();
    inner.run_ended(&state, status, error.as_ref());
    room(&inner, Some(job.outputs_dir.clone())).await;
    drop(job.slot.lock().await.take());
    // Hashes of what it made, records and pictures written again: that can take long.
    let made = job.clone();
    let records = crate::storage::off_thread(&inner, move |_| outputs::finish(&made)).await;
    let records = records.unwrap_or_else(|| {
        let made = crate::lock(&job.outputs);
        made.iter().map(|(record, _)| record.clone()).collect()
    });
    *crate::lock(&state.manifest) = Some(crate::lock(&job.manifest).clone());
    // No node of a finished job stays queued or running. A node still waiting when the run succeeded was
    // not needed (what it feeds came from the cache); otherwise it never ran.
    let open: Vec<(String, bool)> = crate::lock(&state.snap)
        .nodes
        .iter()
        .filter_map(|(p, s)| match s {
            NodeRunState::Queued => Some((p.clone(), false)),
            NodeRunState::Running { .. } => Some((p.clone(), true)),
            _ => None,
        })
        .collect();
    for (path, running) in open {
        let end = match (status, running) {
            (JobStatus::Succeeded, false) => NodeRunState::Cached,
            (JobStatus::Succeeded, true) => continue,
            (_, false) => NodeRunState::Skipped,
            (_, true) => NodeRunState::Cancelled,
        };
        job.set_node(&path, end);
    }
    {
        let mut s = crate::lock(&state.snap);
        s.outputs = records.clone();
        job.holding.targets_first(&mut s.held);
        s.current = None;
        s.eta_ms = None;
    }
    let (id, shown) = (state.id.clone(), records.clone());
    crate::storage::off_thread(&inner, move |i| i.job_files_done(&id, &shown)).await;
    set_status(&inner, &state, status);
    inner.retire(&state);
    let error = crate::lock(&state.snap).error.clone();
    inner.events.send(RunEvent::JobFinished {
        job: state.id.clone(),
        status,
        outputs: records,
        error,
    });
}

#[cfg(test)]
#[path = "queue_tests.rs"]
mod tests;
