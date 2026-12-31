//! The memory nodes of `graft.std`: Free VRAM (frees the accelerator, passes its value on) and Unload
//! Model (drops exactly the models wired in once every other node using them has finished). Both run
//! here rather than in `graft_std` because they talk to the worker pool.

use super::{BodyData, Fail, Instance, Outs};
use crate::{
    jobs::NodeRunState,
    memory::describe,
    value::{Val, Value},
};
use futures::FutureExt;
use graft_compile::{PlanInput, PlanNode};
use graft_protocol::{FreeMode, ValueRepr};
use graft_types::fs_util::memory_label;
use graft_types::{ConstValue, PortName, Type};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    sync::Arc,
};

/// The node is one of the memory nodes (they record no outputs and run in the engine).
pub(crate) fn is_memory(n: &PlanNode) -> bool {
    matches!(&n.exec, graft_compile::ExecTarget::Rust { entry } if entry == graft_std::FREE_VRAM || entry == graft_std::UNLOAD_MODEL)
}

fn text<'a>(inputs: &'a BTreeMap<PortName, Value>, port: &str, default: &'a str) -> &'a str {
    match inputs.get(&PortName::new(port)).and_then(Value::as_const) {
        Some(ConstValue::String(s)) => s,
        _ => default,
    }
}

fn number(inputs: &BTreeMap<PortName, Value>, port: &str) -> Option<f64> {
    match inputs.get(&PortName::new(port)).and_then(Value::as_const)? {
        ConstValue::Float(f) => Some(*f),
        ConstValue::Int(i) => Some(*i as f64),
        _ => None,
    }
}

/// The value of `port` passed on as the output of the same name.
fn pass(inputs: &BTreeMap<PortName, Value>, port: &str, path: &str) -> Result<Outs, Fail> {
    let p = PortName::new(port);
    let v = inputs
        .get(&p)
        .cloned()
        .ok_or_else(|| Fail::error(path, "invalid_input", format!("{port} is not connected")))?;
    Ok(BTreeMap::from([(p, v)]))
}

pub(crate) async fn free_vram(
    inst: &Arc<Instance>,
    inputs: BTreeMap<PortName, Value>,
    path: &str,
) -> Result<Outs, Fail> {
    let job = inst.job.clone();
    let mode = match text(&inputs, "mode", "offload") {
        "offload" => FreeMode::Offload,
        "unload" => FreeMode::Unload,
        "trim" => FreeMode::Trim,
        other => {
            return Err(Fail::error(
                path,
                "invalid_input",
                format!("mode must be offload, unload or trim, got {other}"),
            ));
        }
    };
    let target = (mode == FreeMode::Trim).then(|| {
        (number(&inputs, "target_free_gb").unwrap_or(8.0).max(0.0) * (1u64 << 30) as f64) as u64
    });
    job.set_node(
        path,
        NodeRunState::Running {
            step: 0,
            total: 1,
            activity: "free_vram".into(),
        },
    );
    // Wait for the GPU: no worker task holds the card while its models move.
    let _gpu = tokio::select! {
        p = job.rt.gpu.clone().acquire_owned() => p.ok(),
        () = job.state.cancel.wait() => return Err(Fail::Cancelled),
    };
    let report = job
        .rt
        .free_vram(mode, target)
        .await
        .map_err(|e| Fail::error(path, "internal", format!("Free VRAM failed: {e}")))?;
    let _ = job.rt.mem_tx.send(job.rt.memory_state());
    let mode_name = match mode {
        FreeMode::Offload => "offload to CPU",
        FreeMode::Unload => "unload completely",
        FreeMode::Trim => "trim",
    };
    let moved = if report.moved.is_empty() {
        "nothing to move".to_owned()
    } else {
        report.moved.join(", ")
    };
    job.log(
        "info",
        path,
        format!(
            "Free VRAM ({mode_name}{}): freed {}; VRAM before {}, after {}; {moved}",
            target
                .map(|t| format!(" to {} free", memory_label(t)))
                .unwrap_or_default(),
            memory_label(report.freed_bytes),
            describe(report.before),
            describe(report.after),
        ),
    );
    job.node_info(
        path,
        json!({
            "kind": "free_vram",
            "mode": mode,
            "freed_bytes": report.freed_bytes,
            "vram_free_before": report.before.map(|m| m.free()),
            "vram_free_bytes": report.after.map(|m| m.free()),
            "vram_total_bytes": report.after.or(report.before).map(|m| m.total),
            "moved": report.moved,
        }),
    );
    pass(&inputs, "value", path)
}

/// Inputs that read a link: (producer node, port).
fn links(n: &PlanNode) -> impl Iterator<Item = (&PortName, usize, &PortName)> {
    fn link(pi: &PlanInput) -> Option<(usize, &PortName)> {
        match pi {
            PlanInput::Link { node, port } => Some((*node, port)),
            PlanInput::Lazy(inner) => link(inner),
            _ => None,
        }
    }
    n.inputs
        .iter()
        .filter_map(|(p, pi)| link(pi).map(|(node, port)| (p, node, port)))
}

/// Values that carry a model handle on (a LoRA loader's output does): followed to the last consumer.
fn carries_model(ty: &Type) -> bool {
    match ty {
        Type::Model(_) | Type::Clip(_) | Type::Vae(_) | Type::Opaque(_) => true,
        Type::List(inner) => carries_model(inner),
        _ => false,
    }
}

const HANDLE_PORTS: [&str; 4] = ["model", "clip", "vae", "other"];

/// Every other node of the body that uses the models wired into node `me`: their direct readers and,
/// through nodes that pass a model on, the readers of those. Nodes downstream of `me` (they wait for
/// it) are left out.
pub(crate) fn consumers(body: &BodyData, me: usize) -> Vec<usize> {
    let n = &body.nodes[me];
    let frontier = links(n)
        .filter(|(p, _, _)| HANDLE_PORTS.contains(&p.base()))
        .map(|(_, node, port)| (node, port.clone()))
        .collect();
    followers(body, frontier, Some(me))
}

/// The nodes of the body that use the models node `loader` produced (directly or through nodes that
/// pass a model on).
fn users(body: &BodyData, loader: usize) -> Vec<usize> {
    let n = &body.nodes[loader];
    let frontier = n
        .output_types
        .iter()
        .filter(|(_, ty)| carries_model(ty))
        .map(|(p, _)| (loader, p.clone()))
        .collect();
    followers(body, frontier, None)
}

/// Readers of the `frontier` outputs and, through model-carrying outputs, their readers; with `skip`,
/// nodes downstream of that node are left out. Plan nodes are in dependency order, so one forward pass
/// sees producers first.
fn followers(
    body: &BodyData,
    mut frontier: HashSet<(usize, PortName)>,
    skip: Option<usize>,
) -> Vec<usize> {
    let mut down: HashSet<usize> = skip.into_iter().collect();
    let mut found = BTreeSet::new();
    for (j, other) in body.nodes.iter().enumerate() {
        if Some(j) == skip {
            continue;
        }
        let reads: Vec<(usize, PortName)> = links(other)
            .map(|(_, node, port)| (node, port.clone()))
            .collect();
        if reads.iter().any(|(node, _)| down.contains(node)) {
            down.insert(j);
            continue;
        }
        if reads.iter().any(|r| frontier.contains(r)) {
            found.insert(j);
            frontier.extend(
                other
                    .output_types
                    .iter()
                    .filter(|(_, ty)| carries_model(ty))
                    .map(|(p, _)| (j, p.clone())),
            );
        }
    }
    found.into_iter().collect()
}

/// A worker loader whose `residency` input is `unload_after_use`: once every node of the body that uses
/// its models has finished, the engine unloads them (also when the loader itself was a cache hit, so the
/// models a cached run rebuilds from their descriptors go too).
pub(crate) fn after_use(inst: &Arc<Instance>, i: usize, outs: &Arc<Outs>) {
    let n = &inst.body.nodes[i];
    let unload = matches!(n.inputs.get(&PortName::new("residency")), Some(PlanInput::Const(ConstValue::String(s))) if s == "unload_after_use");
    if !unload {
        return;
    }
    let mut models = Vec::new();
    outs.values().for_each(|v| handles(v, &mut models));
    models.sort();
    models.dedup();
    if models.is_empty() {
        return;
    }
    let path = inst.display(&n.path.0);
    // Started here, while the instance still has its results: it forgets them when it ends.
    let users: Vec<_> = users(&inst.body, i)
        .into_iter()
        .map(|j| inst.node(j).map(|_| ()))
        .collect();
    let job = inst.job.clone();
    tokio::spawn(async move {
        let count = users.len();
        futures::future::join_all(users).await;
        // All at once, so the commands reach the worker before tasks queued meanwhile.
        let results = futures::future::join_all(models.iter().map(|(env, key, _)| {
            let job = &job;
            async move {
                job.rt
                    .unload_model(&graft_workers::EnvId(env.clone()), key)
                    .await
            }
        }))
        .await;
        for ((_, _, label), result) in models.iter().zip(results) {
            match result {
                Ok(true) => job.log("info", &path, format!("residency unload_after_use: unloaded {label} after the {count} node(s) that used it")),
                Ok(false) => {}
                Err(e) => job.log("warning", &path, format!("residency unload_after_use: could not unload {label}: {e}")),
            }
        }
        let _ = job.rt.mem_tx.send(job.rt.memory_state());
    });
}

/// (environment, key, label) of every model handle in a value.
fn handles(v: &Value, out: &mut Vec<(String, String, String)>) {
    match &v.v {
        Val::Worker { env, desc, .. } => {
            if let ValueRepr::Resident {
                descriptor: Some(d),
                ..
            } = &desc.repr
                && let Some(key) = d.0.get("key").and_then(|k| k.as_str())
            {
                let label = d.0.get("name").and_then(|k| k.as_str()).unwrap_or(key);
                out.push((env.0.clone(), key.to_owned(), label.to_owned()));
            }
        }
        Val::List(items) => items.iter().for_each(|i| handles(i, out)),
        Val::Const(_) | Val::Host(_) => {}
    }
}

pub(crate) async fn unload_model(
    inst: &Arc<Instance>,
    me: usize,
    inputs: BTreeMap<PortName, Value>,
    path: &str,
) -> Result<Outs, Fail> {
    let job = inst.job.clone();
    let mut models = Vec::new();
    for port in HANDLE_PORTS {
        if let Some(v) = inputs.get(&PortName::new(port)) {
            handles(v, &mut models);
        }
    }
    models.sort();
    models.dedup();
    let waiting = consumers(&inst.body, me);
    job.set_node(
        path,
        NodeRunState::Running {
            step: 0,
            total: 1,
            activity: "waiting".into(),
        },
    );
    if !waiting.is_empty() {
        let names: Vec<String> = waiting
            .iter()
            .map(|&j| inst.display(&inst.body.nodes[j].path.0))
            .collect();
        job.log(
            "debug",
            path,
            format!("Unload model waits for {}", names.join(", ")),
        );
        // Their own failures are theirs; the models go once they have ended either way.
        let _ = futures::future::join_all(waiting.iter().map(|&j| inst.node(j))).await;
    }
    if job.state.cancel.is_set() {
        return Err(Fail::Cancelled);
    }
    let mut done = Vec::new();
    let results = futures::future::join_all(models.iter().map(|(env, key, _)| {
        let job = &job;
        async move {
            job.rt
                .unload_model(&graft_workers::EnvId(env.clone()), key)
                .await
        }
    }))
    .await;
    for ((_, _, label), result) in models.iter().zip(results) {
        match result {
            Ok(true) => done.push(label.clone()),
            Ok(false) => job.log(
                "info",
                path,
                format!("{label} is not loaded (its worker is not running)"),
            ),
            Err(e) => job.log("warning", path, format!("could not unload {label}: {e}")),
        }
    }
    let state = job.rt.memory_state();
    let _ = job.rt.mem_tx.send(state.clone());
    let summary = if done.is_empty() {
        "nothing was loaded".to_owned()
    } else {
        done.join(", ")
    };
    job.log(
        "info",
        path,
        format!(
            "Unload model: unloaded {summary}; VRAM {}",
            describe(state.vram)
        ),
    );
    job.node_info(path, json!({"kind": "unload_model", "unloaded": done, "vram_free_bytes": state.vram.map(|m| m.free())}));
    pass(&inputs, "trigger", path)
}
