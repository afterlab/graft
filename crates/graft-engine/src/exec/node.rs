//! One node of one instance: cache lookup (memory, then disk for `cache: disk` nodes) before its inputs
//! are even read, then the effect checks (approval, ledger), execution, caching and output records.

use super::{BodyData, Fail, Instance, Outs, memory, pick, regions, remesh, rust, store, worker};
use crate::{
    CacheMode,
    jobs::*,
    ledger::LedgerEntry,
    outputs,
    value::{Value, digest, hex, run_ident},
};
use graft_compile::{ExecTarget, PlanInput, PlanNode};
use graft_types::*;
use graft_workers::EnvId;
use std::{collections::BTreeMap, sync::Arc, time::Instant};

/// Whether a region has nodes in it that show or save something. Their results are told by themselves, each from its own
/// place in the cache: the region's would leave a run without them.
fn shows(body: &BodyData, n: &PlanNode) -> bool {
    let ExecTarget::Region(r) = n.exec else {
        return false;
    };
    let inner = |b: &Arc<BodyData>| (b.nodes.iter()).any(|n| outputs::records(n) || shows(b, n));
    (body.regions.get(r)).is_some_and(|r| inner(&r.body) || r.otherwise.as_ref().is_some_and(inner))
}

pub(crate) async fn run(inst: Arc<Instance>, i: usize) -> Result<Arc<Outs>, Fail> {
    let job = inst.job.clone();
    let n = &inst.body.nodes[i];
    let path = inst.display(&n.path.0);
    if job.state.cancel.is_set() {
        return Err(Fail::Cancelled);
    }
    if let Some((held, what)) = job.holding.of(n) {
        return Err(hold(&inst, n, &path, held, what).await);
    }
    let key = inst.key_of(n);
    if let Some(k) = &key
        && job.cache == CacheMode::Use
        && !shows(&inst.body, n)
        && let Some(hit) = store::lookup(&job, k, n.spec.cache == CachePolicy::Disk, &path).await
    {
        job.count(Some(&path));
        job.set_node(&path, NodeRunState::Cached);
        let warned = crate::lock(&job.rt.warned).get(k).cloned();
        for message in warned.into_iter().flatten() {
            job.warn(&path, message);
        }
        if outputs::records(n) && !memory::is_memory(n) {
            inst.wait_turn().await;
            outputs::record(&job, n, &path, &hit, false, inst.element());
        }
        memory::after_use(&inst, i, &hit);
        return Ok(hit);
    }
    if key.is_some() {
        job.count(None);
    }
    let t0 = Instant::now();
    match execute(&inst, i, n, &path, key.is_none()).await {
        // An identical earlier run saved these files and they still exist: nothing is written again.
        Ok((outs, true)) => {
            let outs = Arc::new(outs);
            job.set_node(&path, NodeRunState::Cached);
            outputs::record(&job, n, &path, &outs, false, inst.element());
            memory::after_use(&inst, i, &outs);
            Ok(outs)
        }
        Ok((outs, false)) => {
            let outs = Arc::new(outs);
            if let Some(k) = key
                && job.cache != CacheMode::Off
                && job.holding.is_none()
            {
                store::save(&job, k, n, outs.clone(), &path);
            }
            if outputs::records(n) && !memory::is_memory(n) {
                outputs::record(&job, n, &path, &outs, true, inst.element());
            }
            let ms = job
                .running_ms(&path)
                .unwrap_or_else(|| t0.elapsed().as_millis() as u64);
            job.timing(&path, ms);
            job.set_node(&path, NodeRunState::Done { ms });
            memory::after_use(&inst, i, &outs);
            Ok(outs)
        }
        Err(f) => {
            match &f {
                // An upstream failure: this node never ran.
                Fail::Error {
                    node: Some(origin), ..
                } if *origin != path => job.set_node(&path, NodeRunState::Skipped),
                Fail::Held { node } => {
                    let why = crate::holding::needs(node);
                    let names = inst.names(n);
                    names.iter().for_each(|name| job.not_run(name, why.clone()));
                }
                _ => job.fail(&path, &f),
            }
            Err(f)
        }
    }
}

/// A node the run holds: what it reads is made, as in every run, but it does not start, and nothing of it is looked up
/// or kept. A node before it that fails is the run's failure.
async fn hold(
    inst: &Arc<Instance>,
    n: &PlanNode,
    path: &str,
    held: graft_graph::HeldFor,
    what: String,
) -> Fail {
    let job = &inst.job;
    inst.prime(n);
    let links = n.inputs.values().filter_map(|pi| match pi {
        PlanInput::Link { node, .. } => Some(*node),
        _ => None,
    });
    match inst.settle(links).await {
        Ok(()) => {
            job.held(job.holding.entry(path, held, what));
            Fail::Held {
                node: path.to_owned(),
            }
        }
        Err(f) => {
            if !matches!(f, Fail::Cancelled) {
                job.set_node(path, NodeRunState::Skipped);
            }
            f
        }
    }
}

/// The key under which a Save's files are remembered (`saved::SavedOutputs`): its path, the folder it
/// writes into, its inputs' identities, and the hash of everything that made them, with the code and the
/// model files, which an identity does not know. Only keyless output nodes that write outside the session
/// folder, on runs that keep what they make.
fn saved_key(
    inst: &Instance,
    n: &PlanNode,
    path: &str,
    keyless: bool,
    inputs: &BTreeMap<PortName, Value>,
) -> Option<String> {
    let job = &inst.job;
    let save = n.spec.output_node
        && keyless
        && n.spec.effect.is_none()
        && !n.spec.id.starts_with("Preview")
        && !memory::is_memory(n);
    if !save || job.cache == CacheMode::Off || !job.holding.is_none() {
        return None;
    }
    let dir = job.save_folder(n, inputs).ok()?;
    let dir = dir.to_string_lossy();
    Some(hex(&digest(&[
        b"saved",
        path.as_bytes(),
        dir.as_bytes(),
        &run_ident(&n.ty.to_string(), inputs, false),
        &n.hash.0,
        &inst.behind,
    ])))
}

/// What a request that already went through gave; `None` when it has not.
fn sent_before(job: &crate::exec::JobCtx, path: &str, key: &str) -> Option<Outs> {
    let done = job.rt.ledger.get(key)?;
    job.log(
        "info",
        path,
        format!(
            "effects ledger: {} already ran (job {}, {}); not repeated",
            key, done.job, done.at
        ),
    );
    let outs = done.outputs.iter().map(|(p, v)| {
        let value = Value::constant(crate::value::typed_const(None, v));
        (PortName::new(p), value)
    });
    Some(outs.collect())
}

/// Runs the node; `true` when an identical earlier run's saved files were reused instead.
async fn execute(
    inst: &Arc<Instance>,
    i: usize,
    n: &PlanNode,
    path: &str,
    keyless: bool,
) -> Result<(Outs, bool), Fail> {
    let job = &inst.job;
    inst.prime(n);
    if let ExecTarget::Region(r) = &n.exec {
        job.set_node(
            path,
            NodeRunState::Running {
                step: 0,
                total: 0,
                activity: "region".into(),
            },
        );
        return regions::run(inst, n, &inst.body.regions[*r], path)
            .await
            .map(|o| (o, false));
    }
    let mut inputs = BTreeMap::new();
    for (port, pi) in &n.inputs {
        let lazy_rust =
            matches!(pi, PlanInput::Lazy(_)) && matches!(n.exec, ExecTarget::Rust { .. });
        if !lazy_rust {
            inputs.insert(port.clone(), inst.coerced(n, port, pi).await?);
        }
    }
    super::reach::judge(job, n, path, &mut inputs)?;
    // In a later `Map` element an output node writes only after the previous element ended.
    if n.spec.output_node && !memory::is_memory(n) {
        inst.wait_turn().await;
    }
    let ident = run_ident(
        &n.ty.to_string(),
        &inputs,
        n.spec.cache == CachePolicy::None,
    );
    let saved = saved_key(inst, n, path, keyless, &inputs);
    let known = saved.as_ref().filter(|_| job.cache == CacheMode::Use);
    if let Some(outs) = known.and_then(|k| job.rt.saved.get(k)) {
        job.log(
            "info",
            path,
            "an identical run already saved these files; not written again",
        );
        return Ok((outs, true));
    }
    let idem = match (&n.effect, n.spec.effect.is_some()) {
        (_, false) => None,
        // The run was approved before it was queued (graft-core asks an agent's runs; your own runs need no question).
        (plan, true) => {
            // The inputs' identities without the fresh nonce a `cache: none` node's run identity carries:
            // the same effect on the same inputs is the same key in every run.
            let base = plan.as_ref().map_or("", |k| k.0.as_str());
            let inputs_ident = run_ident(&n.ty.to_string(), &inputs, false);
            let key = hex(&digest(&[base.as_bytes(), path.as_bytes(), &inputs_ident]));
            if let Some(outs) = sent_before(job, path, &key) {
                return Ok((outs, false));
            }
            Some(key)
        }
    };
    // Until the request is in the ledger, has failed or was cancelled, no other run sends the same one.
    let mut _alone = None;
    if let Some(key) = &idem {
        // The worker slot comes first: a run that waited for it with the request in hand could wait for one that waits for
        // the request.
        if matches!(n.exec, ExecTarget::Worker { .. }) {
            job.take_turn().await;
        }
        let turn = job.rt.ledger.turn(key);
        _alone = tokio::select! {
            alone = turn.lock_owned() => Some(alone),
            () = job.state.cancel.wait() => None,
        };
        if job.state.cancel.is_set() {
            return Err(Fail::Cancelled);
        }
        if let Some(outs) = sent_before(job, path, key) {
            return Ok((outs, false));
        }
    }
    let outs = match &n.exec {
        ExecTarget::Rust { entry } if entry == graft_std::FREE_VRAM => {
            memory::free_vram(inst, inputs, path).await?
        }
        ExecTarget::Rust { entry } if entry == graft_std::UNLOAD_MODEL => {
            memory::unload_model(inst, i, inputs, path).await?
        }
        ExecTarget::Rust { entry } if entry == graft_std::PICK => {
            pick::run(inst, n, inputs, path, ident).await?
        }
        ExecTarget::Rust { entry } if entry == graft_std::REMESH => {
            remesh::run(inst, n, inputs, path, ident).await?
        }
        ExecTarget::Rust { entry } => rust::run(inst, n, entry, inputs, path, ident).await?,
        ExecTarget::Worker { env, entry, .. } => {
            let call = worker::Call {
                env: EnvId(env.clone()),
                entry,
                inputs,
                path,
                ident,
                key: inst.key_of(n),
                idem: idem.clone(),
                depth: i as u32,
            };
            worker::run(inst, n, call).await?
        }
        ExecTarget::Region(_) => unreachable!("regions return above"),
    };
    // An effect that answers `ok = false` (a request the server refused, with "continue" on error) did not
    // take effect: it is not recorded, so the next run tries it again.
    let refused = matches!(
        outs.get(&PortName::new("ok")).and_then(|v| v.as_const()),
        Some(ConstValue::Bool(false))
    );
    if let Some(key) = idem.filter(|_| !refused) {
        let consts = outs
            .iter()
            .filter_map(|(p, v)| {
                Some((
                    p.as_str().to_owned(),
                    serde_json::to_value(v.as_const()?).ok()?,
                ))
            })
            .collect();
        let entry = LedgerEntry {
            key: key.clone(),
            job: job.id().0.clone(),
            node: path.to_owned(),
            at: fs_util::rfc3339_now(),
            outputs: consts,
        };
        match job.rt.ledger.record(entry) {
            Ok(()) => job.log("debug", path, format!("effects ledger: recorded {key}")),
            Err(e) => job.log(
                "error",
                path,
                format!("effects ledger: could not record {key}: {e}"),
            ),
        }
    }
    if let Some(key) = saved
        && let Err(e) = job.rt.saved.put(key, &outs, &job.rt.config.temp_dir)
    {
        job.log(
            "warning",
            path,
            format!("could not remember the saved files: {e}"),
        );
    }
    Ok((outs, false))
}
