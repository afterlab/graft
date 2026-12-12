//! One node of one instance: cache lookup (memory, then disk for `cache: disk` nodes) before its inputs
//! are even read, then the effect checks (approval, ledger), execution, caching and output records.

use super::{memory, regions, rust, store, worker, Fail, Instance, Outs};
use crate::{
    jobs::*,
    ledger::LedgerEntry,
    manifest::now_rfc3339,
    outputs,
    value::{digest, hex, run_ident, Value},
    CacheMode,
};
use graft_compile::{ExecTarget, PlanInput, PlanNode};
use graft_types::*;
use graft_workers::EnvId;
use std::{collections::BTreeMap, sync::Arc, time::Instant};

pub(crate) async fn run(inst: Arc<Instance>, i: usize) -> Result<Arc<Outs>, Fail> {
    let job = inst.job.clone();
    let n = &inst.body.nodes[i];
    let path = inst.display(&n.path.0);
    if job.state.cancel.is_set() {
        return Err(Fail::Cancelled);
    }
    let key = inst.key_of(n);
    if let Some(k) = &key
        && job.cache == CacheMode::Use
        && let Some(hit) = store::lookup(&job, k, n.spec.cache == CachePolicy::Disk, &path)
    {
        job.count(true);
        job.keep(&hit);
        job.set_node(&path, NodeRunState::Cached);
        if n.spec.output_node && !memory::is_memory(n) {
            outputs::record(&job, n, &path, &hit, false, inst.element());
        }
        memory::after_use(&inst, i, &hit);
        return Ok(hit);
    }
    if key.is_some() {
        job.count(false);
    }
    let t0 = Instant::now();
    match execute(&inst, i, n, &path).await {
        Ok(outs) => {
            let outs = Arc::new(outs);
            match key {
                Some(k) if job.cache != CacheMode::Off => {
                    job.keep(&outs);
                    store::save(&job, k, n, outs.clone(), &path);
                }
                _ => inst.unkept(&outs),
            }
            if n.spec.output_node && !memory::is_memory(n) {
                outputs::record(&job, n, &path, &outs, true, inst.element());
            }
            let ms = job.running_ms(&path).unwrap_or_else(|| t0.elapsed().as_millis() as u64);
            job.timing(&path, ms);
            job.set_node(&path, NodeRunState::Done { ms });
            memory::after_use(&inst, i, &outs);
            Ok(outs)
        }
        Err(f) => {
            match &f {
                // An upstream failure: this node never ran.
                Fail::Error { node: Some(origin), .. } if *origin != path => job.set_node(&path, NodeRunState::Skipped),
                _ => job.fail(&path, &f),
            }
            Err(f)
        }
    }
}

async fn execute(inst: &Arc<Instance>, i: usize, n: &PlanNode, path: &str) -> Result<Outs, Fail> {
    let job = &inst.job;
    inst.prime(n);
    if let ExecTarget::Region(r) = &n.exec {
        job.set_node(path, NodeRunState::Running { step: 0, total: 0, activity: "region".into() });
        return regions::run(inst, n, &inst.body.regions[*r], path).await;
    }
    let mut inputs = BTreeMap::new();
    for (port, pi) in &n.inputs {
        let lazy_rust = matches!(pi, PlanInput::Lazy(_)) && matches!(n.exec, ExecTarget::Rust { .. });
        if !lazy_rust {
            inputs.insert(port.clone(), inst.coerced(n, port, pi).await?);
        }
    }
    let ident = run_ident(&n.ty.to_string(), &inputs, n.spec.cache == CachePolicy::None);
    let idem = match (&n.effect, n.spec.effect.is_some()) {
        (_, false) => None,
        _ if !job.approve_effects => {
            job.log("warning", path, format!("effect.unapproved: {} has a side effect and the run did not approve effects; it does not run", n.spec.title));
            return Err(Fail::Skipped);
        }
        (plan, true) => {
            // The inputs' identities without the fresh nonce a `cache: none` node's run identity carries:
            // the same effect on the same inputs is the same key in every run.
            let base = plan.as_ref().map_or("", |k| k.0.as_str());
            let inputs_ident = run_ident(&n.ty.to_string(), &inputs, false);
            let key = hex(&digest(&[base.as_bytes(), path.as_bytes(), &inputs_ident]));
            if let Some(done) = job.rt.ledger.get(&key) {
                job.log("info", path, format!("effects ledger: {} already ran (job {}, {}); not repeated", key, done.job, done.at));
                return Ok(done.outputs.iter().map(|(p, v)| (PortName::new(p), Value::constant(crate::value::typed_const(None, v)))).collect());
            }
            Some(key)
        }
    };
    let outs = match &n.exec {
        ExecTarget::Rust { entry } if entry == graft_std::FREE_VRAM => memory::free_vram(inst, inputs, path).await?,
        ExecTarget::Rust { entry } if entry == graft_std::UNLOAD_MODEL => memory::unload_model(inst, i, inputs, path).await?,
        ExecTarget::Rust { entry } => rust::run(inst, n, entry, inputs, path, ident).await?,
        ExecTarget::Worker { env, entry, .. } => {
            let call = worker::Call { env: EnvId(env.clone()), entry, inputs, path, ident, key: inst.key_of(n), idem: idem.clone(), depth: i as u32 };
            worker::run(inst, n, call).await?
        }
        ExecTarget::Region(_) => unreachable!("regions return above"),
    };
    if let Some(key) = idem {
        let consts = outs.iter().filter_map(|(p, v)| Some((p.as_str().to_owned(), serde_json::to_value(v.as_const()?).ok()?))).collect();
        let entry = LedgerEntry { key: key.clone(), job: job.id().0.clone(), node: path.to_owned(), at: now_rfc3339(), outputs: consts };
        match job.rt.ledger.record(entry) {
            Ok(()) => job.log("info", path, format!("effects ledger: recorded {key}")),
            Err(e) => job.log("error", path, format!("effects ledger: could not record {key}: {e}")),
        }
    }
    Ok(outs)
}
