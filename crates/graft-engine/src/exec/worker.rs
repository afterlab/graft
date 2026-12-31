//! Worker nodes: wait for the worker in its run queue, describe the inputs, execute, forward progress,
//! previews and logs, and retry once after an out-of-memory failure in `auto` memory mode.

use super::{Fail, Instance, JobCtx, Outs, convert, job::folder_input};
use crate::{
    hold::{Hold, Holder},
    jobs::*,
    live::{LiveTask, Steered},
    sched::TaskInfo,
    value::{Held, Ident, Val, Value, fresh, sub_ident},
};
use graft_compile::{CacheKey, PlanInput, PlanNode};
use graft_graph::{EditOp, Scope, Transaction};
use graft_protocol::*;
use graft_types::*;
use graft_workers::{EnvId, TaskEvent, TaskOutcome, WorkerError, WorkerHandle};
use std::{collections::BTreeMap, sync::Arc};
use tokio::sync::mpsc;

pub(crate) struct Call<'a> {
    pub env: EnvId,
    pub entry: &'a str,
    pub inputs: BTreeMap<PortName, Value>,
    pub path: &'a str,
    pub ident: Ident,
    pub key: Option<CacheKey>,
    /// Run-time idempotency key of a side-effect node.
    pub idem: Option<String>,
    pub depth: u32,
}

/// The model set of a task: model file hashes the compiler resolved, plus the descriptor keys of the
/// model handles it reads (fake or real loaders alike).
fn task_info(inst: &Instance, n: &PlanNode, call: &Call<'_>) -> TaskInfo {
    let mut models: Vec<String> = n
        .resources
        .models
        .iter()
        .map(|m| m.as_str().to_owned())
        .collect();
    let mut descriptors = Vec::new();
    for (port, v) in &call.inputs {
        if !n
            .spec
            .resources
            .models
            .iter()
            .any(|m| m.as_str() == port.base())
        {
            continue;
        }
        if let Val::Worker { desc, .. } = &v.v
            && let ValueRepr::Resident {
                descriptor: Some(d),
                ..
            } = &desc.repr
            && let Some(key) = d.0.get("key").and_then(|k| k.as_str())
        {
            models.push(key.to_owned());
            descriptors.push(d.clone());
        }
    }
    models.sort();
    models.dedup();
    let producers = n
        .inputs
        .values()
        .filter_map(|pi| match pi {
            PlanInput::Link { node, .. } => Some(inst.display(&inst.body.nodes[*node].path.0)),
            _ => None,
        })
        .collect();
    TaskInfo {
        path: call.path.to_owned(),
        priority: inst.job.state.priority,
        depth: call.depth,
        models,
        descriptors,
        producers,
        chain: n.resources.chain,
        gpu: n.resources.device == Device::Gpu,
        model_bytes: n.resources.model_bytes,
        vram_hint_mb: n.resources.vram_hint_mb,
    }
}

const MEMORY_MODE: &str = "memory_mode";

/// The node itself, then the nodes feeding it: where a `memory_mode` input (a loader's) is looked for.
fn with_producers<'a>(inst: &'a Instance, n: &'a PlanNode) -> impl Iterator<Item = &'a PlanNode> {
    std::iter::once(n).chain(n.inputs.values().filter_map(|pi| match pi {
        PlanInput::Link { node, .. } => Some(&inst.body.nodes[*node]),
        _ => None,
    }))
}

fn has_memory_mode(n: &PlanNode) -> bool {
    n.spec.inputs.iter().any(|p| p.name.as_str() == MEMORY_MODE)
}

/// The memory mode the task runs in: its own `memory_mode` input, else that of the loader feeding it
/// (a constant), else the worker setting.
fn memory_mode(inst: &Instance, n: &PlanNode, inputs: &BTreeMap<PortName, Value>) -> String {
    if let Some(ConstValue::String(s)) = inputs
        .get(&PortName::new(MEMORY_MODE))
        .and_then(Value::as_const)
    {
        return s.clone();
    }
    let loader = with_producers(inst, n).skip(1).find(|p| has_memory_mode(p));
    match loader.and_then(|l| l.inputs.get(&PortName::new(MEMORY_MODE))) {
        Some(PlanInput::Const(ConstValue::String(s))) => s.clone(),
        _ => inst.job.rt.pool.config.settings.memory_mode.clone(),
    }
}

/// After an out-of-memory failure that stands (the one retry in `auto` failed too, or the mode was not
/// `auto`): move the loader feeding this node (or the node itself), when it is a root node with a
/// `memory_mode` input, one mode down: `auto`/`gpu` → `model_offload` → `sequential_offload`; none
/// once it is already the most conservative.
fn oom_fix(inst: &Instance, n: &PlanNode) -> Option<Transaction> {
    let port = PortName::new(MEMORY_MODE);
    let target = with_producers(inst, n).find(|c| !c.path.0.contains('/') && has_memory_mode(c))?;
    let next = match target.inputs.get(&port) {
        Some(PlanInput::Const(ConstValue::String(m))) if m == "sequential_offload" => return None,
        Some(PlanInput::Const(ConstValue::String(m))) if m == "model_offload" => {
            "sequential_offload"
        }
        _ => "model_offload",
    };
    let to = InPortRef {
        node: NodeId::new(&target.path.0),
        port,
    };
    let label = Some(format!("Set {} memory mode to {next}", target.spec.title));
    Some(Transaction {
        ops: vec![EditOp::SetInput {
            scope: Scope::Root,
            to,
            value: serde_json::json!(next),
        }],
        label,
        coalesce: None,
    })
}

fn kind_name(k: ErrorKind) -> String {
    serde_json::to_value(k)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| "internal".into())
}

/// What an output node writes with. A save node's folder is made here; one that cannot be written to fails
/// the node before it starts.
fn sink(
    inst: &Instance,
    n: &PlanNode,
    path: &str,
    inputs: &BTreeMap<PortName, Value>,
) -> Result<Option<SinkCtx>, Fail> {
    if !n.spec.output_node {
        return Ok(None);
    }
    let job = &inst.job;
    let dir = if n.spec.id.starts_with("Preview") {
        job.temp_dir()
    } else {
        let fail = |message| Fail::error(path, "invalid_input", message);
        let dir = job.save_folder(n, inputs).map_err(fail)?;
        let ready = graft_types::folder::ready(&dir);
        if folder_input(n).is_some() {
            ready.map_err(fail)?;
        }
        dir
    };
    let safe: String = path
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let short = job
        .id()
        .0
        .chars()
        .rev()
        .take(8)
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>();
    Ok(Some(SinkCtx {
        manifest_json: serde_json::to_string(&*crate::lock(&job.manifest)).unwrap_or_default(),
        graph_json: job.graph_json.clone(),
        output_dir: dir.to_string_lossy().into_owned(),
        filename_prefix: format!("{safe}-{short}"),
        model_roots: job.rt.model_roots(),
    }))
}

/// The logger of `ctx.log`: its warnings are for the person who runs the node, so they also show on it.
const NODE_LOGGER: &str = "graft.node";

/// Whether a log line of a task is a warning for the person who runs the node.
fn for_the_user(l: &LogLine) -> bool {
    l.level == "warn" && l.logger.as_deref() == Some(NODE_LOGGER)
}

/// Passes a task's events on; ends with the task, and gives the warnings the node wrote. `live`: the task takes changes from
/// its start on, and hears again what an attempt before it was told.
fn forward(
    inst: Arc<Instance>,
    path: String,
    mut live: Option<(LiveTask, Steered)>,
    mut rx: mpsc::UnboundedReceiver<TaskEvent>,
) -> tokio::task::JoinHandle<Vec<String>> {
    tokio::spawn(async move {
        let job = &inst.job;
        let mut warned = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                TaskEvent::Started => {
                    // Before the state: who sees the node run may steer it.
                    if let Some((task, before)) = live.take() {
                        job.state.live.begin(&path, task, before);
                        job.emit(RunEvent::NodeLive {
                            job: job.id().clone(),
                            node: path.clone(),
                        });
                    }
                    job.set_node(
                        &path,
                        NodeRunState::Running {
                            step: 0,
                            total: 0,
                            activity: String::new(),
                        },
                    )
                }
                TaskEvent::Progress(p) => {
                    job.progress(&path, p.step, p.total, p.activity, p.message)
                }
                TaskEvent::Preview(p) => job.emit(RunEvent::NodePreview {
                    job: job.id().clone(),
                    node: path.clone(),
                    step: p.step,
                    width: p.width,
                    height: p.height,
                    rgb: p.rgb,
                }),
                // Streamed playback: the audio viewer plays the chunks as they come.
                TaskEvent::AudioChunk(c) => job.emit(RunEvent::NodeAudio {
                    job: job.id().clone(),
                    node: path.clone(),
                    port: c.port.to_string(),
                    sample_rate: c.sample_rate,
                    channels: c.channels,
                    pcm: c.pcm,
                }),
                TaskEvent::TextChunk(c) => job.emit(RunEvent::NodeText {
                    job: job.id().clone(),
                    node: path.clone(),
                    port: c.port.to_string(),
                    text: c.text,
                }),
                TaskEvent::ImageChunk(c) => job.emit(RunEvent::NodeImage {
                    job: job.id().clone(),
                    node: path.clone(),
                    port: c.port.to_string(),
                    index: c.index,
                    width: c.width,
                    height: c.height,
                    rgb: c.rgb,
                }),
                TaskEvent::Log(l) => {
                    if for_the_user(&l) && !warned.contains(&l.message) {
                        warned.push(l.message.clone());
                        job.warn(&path, l.message.clone());
                    }
                    job.log(&l.level, &format!("node:{path}"), l.message)
                }
            }
        }
        warned
    })
}

/// Runs one task and sends it `Cancel` when the job is cancelled, also when the cancel came before the
/// worker connection registered the task (a cancel for a task it does not know yet is dropped there).
/// `biased` polls `execute` first, and its first poll registers the task before it waits, so the cancel
/// branch only ever runs for a registered task.
async fn execute(
    job: &JobCtx,
    handle: &WorkerHandle,
    req: Execute,
    events: mpsc::UnboundedSender<TaskEvent>,
) -> Result<TaskOutcome, WorkerError> {
    let task = req.task;
    let run = handle.execute(req, events);
    tokio::pin!(run);
    tokio::select! {
        biased;
        outcome = &mut run => outcome,
        () = job.state.cancel.wait() => {
            handle.cancel(task, job.state.cancel.reason().unwrap_or(CancelReason::User)).await;
            run.await
        }
    }
}

/// Inputs whose size the task changed (a clip that read its frames) or that were measured only now.
fn note_sizes(rt: &crate::runtime::Inner, holder: &Holder, inputs: &BTreeMap<PortName, Value>) {
    for v in inputs.values() {
        v.held(&mut |h| {
            if let Held::Worker(hold) = h
                && hold.worker == holder.worker
                && let Some(parts) = holder.sizes.get(&hold.id)
            {
                hold.set_parts(parts.clone());
                rt.memory.resized(hold);
            }
        });
    }
}

pub(crate) async fn run(inst: &Arc<Instance>, n: &PlanNode, call: Call<'_>) -> Result<Outs, Fail> {
    let job = inst.job.clone();
    let rt = job.rt.clone();
    let path = call.path;
    let sched = rt.scheduler(&call.env);
    let info = task_info(inst, n, &call);
    let auto = memory_mode(inst, n, &call.inputs) == "auto";
    let mut retried = false;
    let mut steered = Steered::default();
    job.take_turn().await;
    tokio::select! {
        () = rt.make_way(&sched, &info) => {}
        () = job.state.cancel.wait() => return Err(Fail::Cancelled),
    }
    loop {
        let lease = tokio::select! {
            l = sched.acquire(info.clone()) => l,
            _ = job.state.cancel.wait() => return Err(Fail::Cancelled),
        };
        // The start runs in its own task: a cancel ends this task at once, and the worker still comes up
        // for the next one (a start is never dropped half-way).
        let start = tokio::spawn({
            let (rt, env) = (rt.clone(), call.env.clone());
            async move { rt.handle(&env).await }
        });
        let handle = tokio::select! {
            h = start => h.map_err(|e| Fail::error(path, "internal", format!("the worker start panicked: {e}")))?,
            () = job.state.cancel.wait() => return Err(Fail::Cancelled),
        };
        let handle = handle.map_err(|e| {
            Fail::error(
                path,
                "worker_crashed",
                format!("the worker for {} could not start: {e}", n.spec.title),
            )
        })?;
        job.note_worker(&call.env, &handle);
        let mut inputs = BTreeMap::new();
        let mut imported: Vec<Arc<Hold>> = Vec::new();
        for (port, v) in &call.inputs {
            if job.state.cancel.is_set() {
                return Err(Fail::Cancelled);
            }
            let ty = convert::port_type(&n.spec, port);
            inputs.insert(
                port.clone(),
                convert::to_desc(&job, &mut imported, v, ty, &call.env, &handle, path).await?,
            );
        }
        let task = rt.next_task();
        let req = Execute {
            task,
            job: job.id().0.clone(),
            node_path: path.to_owned(),
            node_type: n.ty.to_string(),
            entry: call.entry.to_owned(),
            inputs,
            want: n.output_types.keys().cloned().collect(),
            cache_key: call.key.map(|k| k.to_string()),
            preview: crate::lock(&rt.pool.config.preview).clone(),
            hints: ExecHints {
                oom_retry: retried,
                ..Default::default()
            },
            outputs_dir: Some(job.outputs_dir.to_string_lossy().into_owned()),
            model_roots: rt.model_roots(),
            sink: sink(inst, n, path, &call.inputs)?,
            effect: call.idem.clone().map(|k| EffectCtx {
                idempotency_key: k,
                approved: true,
            }),
        };
        // A cancel that came in while the worker started or the inputs moved: the task never starts.
        if job.state.cancel.is_set() {
            return Err(Fail::Cancelled);
        }
        let (tx, rx) = mpsc::unbounded_channel();
        let live = LiveTask::new(n, &handle, task).map(|t| (t, std::mem::take(&mut steered)));
        let fwd = forward(inst.clone(), path.to_owned(), live, rx);
        let outcome = execute(&job, &handle, req, tx).await;
        let warned = fwd.await.unwrap_or_default();
        steered = job.state.live.end(path);
        drop(imported);
        drop(lease);
        match outcome {
            Ok(TaskOutcome::Done { outputs, stats }) => {
                if let Some(key) = call.key.filter(|_| !steered.any()) {
                    let mut known = crate::lock(&rt.warned);
                    if warned.is_empty() {
                        known.remove(&key);
                    } else {
                        known.insert(key, warned);
                    }
                }
                let holder = Holder::new(&rt, &call.env, handle.worker_id(), stats.sizes);
                note_sizes(&rt, &holder, &call.inputs);
                // What was steered is not what its inputs give: nobody may take it for that.
                let ident = match steered.any() {
                    true => fresh(&call.ident),
                    false => call.ident,
                };
                return Ok(outputs
                    .into_iter()
                    .map(|(p, d)| {
                        let id = sub_ident(&ident, p.as_str(), 0);
                        (p, Value::from_worker(&holder, d, id))
                    })
                    .collect());
            }
            Ok(TaskOutcome::Cancelled) => return Err(Fail::Cancelled),
            Ok(TaskOutcome::Returned { .. }) => {
                let message = "the worker answered a node as if it were a call";
                return Err(Fail::error(path, "protocol", message));
            }
            Ok(TaskOutcome::Failed(e))
                if e.kind == ErrorKind::OutOfMemory
                    && auto
                    && !retried
                    && !job.state.cancel.is_set() =>
            {
                job.log(
                    "warning",
                    path,
                    format!(
                        "out of memory ({}); retrying once with a more conservative memory mode",
                        e.message
                    ),
                );
                retried = true;
            }
            Ok(TaskOutcome::Failed(e)) => {
                let mut detail: Vec<String> = e.detail.iter().cloned().collect();
                if let Some(h) = &e.hint {
                    detail.push(format!("hint: {h}"));
                }
                let mut message = e.message.clone();
                if e.kind == ErrorKind::OutOfMemory {
                    if retried {
                        message
                            .push_str(" (also after a retry with a more conservative memory mode)");
                    }
                    let fix = oom_fix(inst, n);
                    detail.push(match &fix {
                        Some(t) => format!("fix: {}", t.label.clone().unwrap_or_default()),
                        None => "fix: lower the resolution or batch size, or choose an offloading memory mode on the model loader".into(),
                    });
                    *crate::lock(&job.state.fix) = fix;
                }
                return Err(Fail::Error {
                    node: Some(path.to_owned()),
                    kind: kind_name(e.kind),
                    message,
                    detail: (!detail.is_empty()).then(|| detail.join("\n")),
                });
            }
            Err(e) => return Err(Fail::error(path, "worker_crashed", e.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warnings_of_node_code_are_for_the_user() {
        let line = |level: &str, logger: &str| LogLine {
            level: level.into(),
            message: "Step cache did nothing in this run".into(),
            task: None,
            logger: Some(logger.into()),
        };
        assert!(for_the_user(&line("warn", "graft.node")));
        assert!(!for_the_user(&line("info", "graft.node")));
        assert!(!for_the_user(&line("warn", "graft.models")));
    }
}
