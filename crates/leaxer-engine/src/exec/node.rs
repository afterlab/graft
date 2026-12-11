//! One node of one instance: cache lookup (memory, then disk for `cache: disk` nodes) before its inputs
//! are even read, then the effect checks (approval, ledger), execution, caching and output records.

use super::{regions, rust, store, worker, Fail, Instance, Outs};
use crate::{
    jobs::*,
    ledger::LedgerEntry,
    manifest::now_rfc3339,
    outputs,
    value::{digest, Ident, Value},
    CacheMode,
};
use leaxer_compile::{ExecTarget, PlanInput, PlanNode};
use leaxer_types::*;
use leaxer_workers::EnvId;
use std::{collections::BTreeMap, sync::Arc, time::Instant};

fn hex(id: &Ident) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

/// The identity of a node run: its type and its inputs' identities; a `cache: none` node gets a fresh
/// one every time (its output is not a function of its inputs).
fn ident_of(n: &PlanNode, inputs: &BTreeMap<PortName, Value>) -> Ident {
    let ty = n.ty.to_string();
    let mut parts: Vec<Vec<u8>> = vec![ty.into_bytes()];
    for (p, v) in inputs {
        parts.push(p.as_str().as_bytes().to_vec());
        parts.push(v.id.to_vec());
    }
    if n.spec.cache == CachePolicy::None {
        parts.push(uuid::Uuid::now_v7().as_bytes().to_vec());
    }
    let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    digest(&refs)
}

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
        job.set_node(&path, NodeRunState::Cached);
        if n.spec.output_node {
            outputs::record(&job, &path, &hit, false);
        }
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
                Some(k) if job.cache != CacheMode::Off => store::save(&job, k, n, outs.clone(), &path),
                _ => job.unkept(&outs),
            }
            if n.spec.output_node {
                outputs::record(&job, &path, &outs, true);
            }
            let ms = job.running_ms(&path).unwrap_or_else(|| t0.elapsed().as_millis() as u64);
            job.timing(&path, ms);
            job.set_node(&path, NodeRunState::Done { ms });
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
    let ident = ident_of(n, &inputs);
    let idem = match (&n.effect, n.spec.effect.is_some()) {
        (_, false) => None,
        _ if !job.approve_effects => {
            job.log("warning", path, format!("effect.unapproved: {} has a side effect and the run did not approve effects; it does not run", n.spec.title));
            return Err(Fail::Skipped);
        }
        (plan, true) => {
            let base = plan.as_ref().map_or("", |k| k.0.as_str());
            let key = hex(&digest(&[base.as_bytes(), path.as_bytes(), &ident]));
            if let Some(done) = job.rt.ledger.get(&key) {
                job.log("info", path, format!("effects ledger: {} already ran (job {}, {}); not repeated", key, done.job, done.at));
                return Ok(done.outputs.iter().map(|(p, v)| (PortName::new(p), Value::constant(crate::value::typed_const(None, v)))).collect());
            }
            Some(key)
        }
    };
    let outs = match &n.exec {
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
        if let Err(e) = job.rt.ledger.record(entry) {
            job.log("error", path, format!("effects ledger: could not record {key}: {e}"));
        }
        job.log("info", path, format!("effects ledger: recorded {key}"));
    }
    Ok(outs)
}
