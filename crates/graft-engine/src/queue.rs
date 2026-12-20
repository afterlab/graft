//! The job queue: `Queued → Compiling → Running → Succeeded | Failed | Cancelled`. A job is compiled
//! when it reaches the head (latest seed state and model index) and commits its seeds then. Jobs with
//! worker nodes run one at a time, in queue order; jobs of only Rust nodes, or whose outputs are all
//! cached, run at once alongside, also while a worker job waits for its turn.

use crate::{
    CacheMode,
    exec::{BodyData, Instance, JobCtx, JobState},
    jobs::*,
    manifest::*,
    outputs,
    runtime::{Inner, Queued, Runtime},
};
use graft_compile::{Body, ExecTarget, Plan, PlanNode};
use graft_types::{ConstValue, ModelRef};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex},
    time::Instant,
};
use tokio::sync::oneshot;

fn set_status(inner: &Inner, state: &JobState, status: JobStatus) {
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
    set_status(inner, state, status);
    inner.retire(state);
    inner.events.send(RunEvent::JobFinished {
        job: state.id.clone(),
        status,
        outputs: Vec::new(),
        error,
    });
}

fn pop(inner: &Inner) -> Option<Queued> {
    let mut q = crate::lock(&inner.queue);
    let best = (0..q.len()).max_by_key(|&i| (q[i].state.priority, std::cmp::Reverse(q[i].seq)))?;
    Some(q.remove(best))
}

/// A compiled job that waits for the worker slot.
struct Waiting {
    job: JobId,
    priority: i32,
    seq: u64,
    start: oneshot::Sender<Slot>,
}

/// The worker slot, one for all jobs with worker nodes, and the compiled jobs that wait for it. It goes to the
/// first in the queue's order, which can still change while they wait.
#[derive(Default)]
pub(crate) struct Turns(Mutex<State>);

#[derive(Default)]
struct State {
    busy: bool,
    waiting: Vec<Waiting>,
}

/// The worker slot in the hands of a job; dropped, it goes to the next one.
pub(crate) struct Slot(Arc<Turns>);

impl Drop for Slot {
    fn drop(&mut self) {
        crate::lock(&self.0.0).busy = false;
        self.0.call_next();
    }
}

impl Turns {
    /// Takes a place among the waiting jobs; the slot comes through the receiver.
    fn join(self: &Arc<Self>, job: JobId, priority: i32, seq: u64) -> oneshot::Receiver<Slot> {
        let (start, slot) = oneshot::channel();
        crate::lock(&self.0).waiting.push(Waiting {
            job,
            priority,
            seq,
            start,
        });
        self.call_next();
        slot
    }

    /// A job was cancelled while it waited.
    fn leave(&self, job: &JobId) {
        crate::lock(&self.0).waiting.retain(|w| w.job != *job);
    }

    fn call_next(self: &Arc<Self>) {
        let mut state = crate::lock(&self.0);
        if state.busy {
            return;
        }
        let order = |&i: &usize| (Reverse(state.waiting[i].priority), state.waiting[i].seq);
        let Some(first) = (0..state.waiting.len()).min_by_key(order) else {
            return;
        };
        let next = state.waiting.swap_remove(first);
        state.busy = true;
        drop(state);
        // A job cancelled just now does not take it: the slot drops and goes to the one after.
        drop(next.start.send(Slot(self.clone())));
    }
}

/// Puts `first` in that order before the other jobs of one priority, by handing out their sequence numbers
/// again.
fn reorder(mut jobs: Vec<(&JobId, &mut u64)>, first: &HashMap<&JobId, usize>) {
    jobs.sort_by_key(|(id, seq)| (first.get(*id).copied().unwrap_or(usize::MAX), **seq));
    let mut slots: Vec<u64> = jobs.iter().map(|(_, seq)| **seq).collect();
    slots.sort_unstable();
    for ((_, seq), slot) in jobs.into_iter().zip(slots) {
        *seq = slot;
    }
}

impl Runtime {
    /// The jobs that wait for their turn (compiled already or not), in the order they will be taken.
    pub fn queued(&self) -> Vec<JobId> {
        let q = crate::lock(&self.inner.queue);
        let turns = crate::lock(&self.inner.turns.0);
        let mut order: Vec<(i32, u64, &JobId)> = q
            .iter()
            .map(|j| (j.state.priority, j.seq, &j.state.id))
            .chain(turns.waiting.iter().map(|w| (w.priority, w.seq, &w.job)))
            .collect();
        order.sort_by_key(|(priority, seq, _)| (Reverse(*priority), *seq));
        order.into_iter().map(|(_, _, id)| id.clone()).collect()
    }

    /// Puts these waiting jobs at the front of the queue, in the order given; the others follow as they were. A
    /// job of a higher priority still runs before one of a lower priority.
    pub fn run_first(&self, jobs: &[JobId]) {
        let first: HashMap<&JobId, usize> = jobs.iter().zip(0..).collect();
        let mut q = crate::lock(&self.inner.queue);
        let mut turns = crate::lock(&self.inner.turns.0);
        let mut by_priority: BTreeMap<i32, Vec<(&JobId, &mut u64)>> = BTreeMap::new();
        for Queued { state, seq, .. } in q.iter_mut() {
            let group = by_priority.entry(state.priority).or_default();
            group.push((&state.id, seq));
        }
        for w in turns.waiting.iter_mut() {
            let group = by_priority.entry(w.priority).or_default();
            group.push((&w.job, &mut w.seq));
        }
        for group in by_priority.into_values() {
            reorder(group, &first);
        }
    }
}

pub(crate) async fn dispatch(inner: Arc<Inner>) {
    loop {
        let wake = inner.queue_wake.notified();
        tokio::pin!(wake);
        wake.as_mut().enable();
        let Some(Queued { spec, state, seq }) = pop(&inner) else {
            wake.await;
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
        if let Some(seeds) = crate::lock(&inner.seeds).clone() {
            seeds.commit(&plan.graph_id, &plan.seeds);
        }
        // The job takes its place here, so the dispatcher goes on to the jobs behind it: a Rust-only job
        // behind a waiting worker job starts at once.
        let turn = needs_worker(&inner, &plan, spec.cache).then(|| {
            set_status(&inner, &state, JobStatus::Queued);
            inner.turns.join(state.id.clone(), state.priority, seq)
        });
        let bits = Bits {
            cache: spec.cache,
            input_dir: spec.input_dir,
            outputs_dir: spec.outputs_dir,
        };
        tokio::spawn(start_job(inner.clone(), state, plan, bits, turn));
    }
}

/// Waits for its turn when the job needs the worker slot (cancel ends the job unstarted), then runs the job.
async fn start_job(
    inner: Arc<Inner>,
    state: Arc<JobState>,
    plan: Plan,
    bits: Bits,
    turn: Option<oneshot::Receiver<Slot>>,
) {
    let slot = match turn {
        None => None,
        Some(turn) => tokio::select! {
            slot = turn => slot.ok(),
            () = state.cancel.wait() => {
                inner.turns.leave(&state.id);
                None
            }
        },
    };
    if state.cancel.is_set() {
        finish_unstarted(&inner, &state, JobStatus::Cancelled, None);
        return;
    }
    run_job(inner, state, plan, bits, slot).await;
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

struct Bits {
    cache: CacheMode,
    input_dir: Option<std::path::PathBuf>,
    outputs_dir: Option<std::path::PathBuf>,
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
fn initial_manifest(inner: &Inner, plan: &Plan, job: &JobId) -> RunManifest {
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
    RunManifest {
        format: MANIFEST_FORMAT.into(),
        version: MANIFEST_VERSION,
        job: job.0.clone(),
        created: graft_types::fs_util::rfc3339_now(),
        app: AppInfo::current(),
        graph: serde_json::to_value(&plan.resolved).unwrap_or_default(),
        seeds: plan.seeds.iter().map(|(k, v)| (k.0.clone(), *v)).collect(),
        models,
        plugins: plugins.into_values().collect(),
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
    slot: Option<Slot>,
) {
    set_status(&inner, &state, JobStatus::Running);
    let manifest = initial_manifest(&inner, &plan, &state.id);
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
        graph_json: serde_json::to_string(&plan.resolved).unwrap_or_default(),
        manifest: Mutex::new(manifest),
        outputs: Mutex::default(),
        started: Instant::now(),
        background: Mutex::default(),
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
        }),
    );
    let result = root.run_body().await;
    let background: Vec<_> = std::mem::take(&mut *crate::lock(&job.background));
    for t in background {
        let _ = t.await;
    }
    // Before the next job starts: what this one made and no cache keeps goes, and the cache is back within
    // its limits.
    root.finish();
    drop(root);
    inner.results_changed();
    drop(slot);
    let records = outputs::finish(&job);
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
        s.current = None;
        s.eta_ms = None;
    }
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
mod tests {
    use super::*;

    fn job(name: &str) -> JobId {
        JobId(name.into())
    }

    #[test]
    fn the_slot_goes_to_the_first_in_the_changed_order() {
        let turns = Arc::new(Turns::default());
        let mut ready: Vec<_> = ["a", "b", "c", "d"]
            .iter()
            .zip(0..)
            .map(|(name, seq)| (*name, turns.join(job(name), 0, seq)))
            .collect();
        let mut urgent = turns.join(job("urgent"), 1, 9);
        let (_, mut first) = ready.remove(0);
        let running = first.try_recv().expect("the slot was free");
        assert!(urgent.try_recv().is_err(), "one job at a time");

        // "b" is cancelled, "d" moves before "c".
        turns.leave(&job("b"));
        ready.remove(0);
        let (d, c) = (job("d"), job("c"));
        let first = HashMap::from([(&d, 0), (&c, 1)]);
        let mut state = crate::lock(&turns.0);
        let same = state.waiting.iter_mut().filter(|w| w.priority == 0);
        reorder(same.map(|w| (&w.job, &mut w.seq)).collect(), &first);
        drop(state);

        drop(running);
        let running = urgent.try_recv().expect("a higher priority is first");
        drop(running);
        let (_, mut d) = ready.pop().expect("d");
        let (_, mut c) = ready.pop().expect("c");
        assert!(c.try_recv().is_err());
        let running = d.try_recv().expect("then the one moved up");
        // "c" goes away without a word: the slot is not lost.
        drop(c);
        drop(running);
        assert!(!crate::lock(&turns.0).busy);
    }
}
