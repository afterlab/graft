//! Live inputs (provisional): values of a node that change while it runs, where the sound it streams is played, and the wish
//! that it finishes. They reach the one running task they are for; the job's plan and cache keys stay as they were. A take
//! that was steered or ended early is not the result of the values it started with, so from then on nothing that comes from
//! a live node is kept under a key that says so.

use crate::{exec::JobState, runtime::Runtime};
use graft_compile::{PlanInput, PlanNode};
use graft_graph::check_const;
use graft_protocol::{Live, Playback, TaskId, ValueDesc, ValueMeta, ValueRepr};
use graft_types::{PortName, PortSpec, Type};
use graft_workers::WorkerHandle;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

/// What changes for a running node. Every part may be missing: it is then as before.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LiveUpdate {
    /// The node's path, as run events name it.
    pub node: String,
    /// New values of inputs its declaration marks `live`, in their document form.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<PortName, Value>,
    /// How far its streamed sound has been heard. Whoever plays it says so about ten times a second, and at once when
    /// that starts, stops or jumps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playback: Option<Playback>,
    /// End early with what there is, as a full result.
    #[serde(default)]
    pub finish: bool,
}

/// A running task of a node with live inputs.
pub(crate) struct LiveTask {
    handle: WorkerHandle,
    task: TaskId,
    title: String,
    ports: Vec<PortSpec>,
    /// Live inputs that get their value over a link.
    linked: Vec<PortName>,
}

impl LiveTask {
    /// Only for a node with live inputs in a worker that takes them.
    pub fn new(n: &PlanNode, handle: &WorkerHandle, task: TaskId) -> Option<Self> {
        let ports: Vec<PortSpec> = n.spec.inputs.iter().filter(|p| p.live).cloned().collect();
        if ports.is_empty() || !handle.takes_live() {
            return None;
        }
        let is_linked = |p: &PortName| !matches!(n.inputs.get(p), None | Some(PlanInput::Const(_)));
        Some(Self {
            handle: handle.clone(),
            task,
            title: n.spec.title.clone(),
            linked: ports
                .iter()
                .map(|p| p.name.clone())
                .filter(is_linked)
                .collect(),
            ports,
        })
    }

    /// The values as the worker reads them, or why one is refused.
    fn check(
        &self,
        values: &BTreeMap<PortName, Value>,
    ) -> Result<BTreeMap<PortName, ValueDesc>, String> {
        let title = &self.title;
        let one = |(name, value): (&PortName, &Value)| {
            let port = self.ports.iter().find(|p| p.name == *name);
            let port =
                port.ok_or_else(|| format!("{title} has no live input {}", name.as_str()))?;
            if self.linked.contains(name) {
                return Err(format!(
                    "{} of {title} comes over a link, so it cannot be changed while the node runs",
                    name.as_str()
                ));
            }
            let ty = port.ty.concrete();
            check_const(ty, port, value)
                .map_err(|e| format!("{} of {title}: {e}", name.as_str()))?;
            let ty = ty.cloned().unwrap_or(Type::String);
            let value = match (&ty, value.as_f64()) {
                (Type::Int, Some(n)) if !value.is_i64() => (n as i64).into(),
                _ => value.clone(),
            };
            let desc = ValueDesc {
                ty,
                repr: ValueRepr::Inline { value },
                meta: ValueMeta::None,
            };
            Ok((name.clone(), desc))
        };
        values.iter().map(one).collect()
    }
}

/// The live tasks of one job.
#[derive(Default)]
pub(crate) struct LiveTasks {
    running: Mutex<HashMap<String, (LiveTask, Steered)>>,
    /// A task of this job was steered or told to finish.
    steered: AtomicBool,
}

/// What one task was told beyond the values it started with.
#[derive(Clone, Default)]
pub(crate) struct Steered {
    values: BTreeMap<PortName, ValueDesc>,
    finish: bool,
}

impl Steered {
    pub fn any(&self) -> bool {
        self.finish || !self.values.is_empty()
    }
}

impl LiveTasks {
    pub fn steered(&self) -> bool {
        self.steered.load(Ordering::SeqCst)
    }

    /// The task at `path` has started. `before`: what an earlier attempt of the same node was told; it hears it again.
    pub fn begin(&self, path: &str, task: LiveTask, before: Steered) {
        let mut running = crate::lock(&self.running);
        if before.any() {
            let _ = task.handle.live(Live {
                task: task.task,
                values: before.values.clone(),
                playback: None,
                finish: before.finish,
            });
        }
        running.insert(path.to_owned(), (task, before));
    }

    /// The task at `path` has ended: what it was told.
    pub fn end(&self, path: &str) -> Steered {
        let task = crate::lock(&self.running).remove(path);
        task.map(|(_, steered)| steered).unwrap_or_default()
    }

    /// Held until the message is on its way, so that `end` knows of everything the task may have heard.
    fn update(&self, update: LiveUpdate) -> Result<(), String> {
        let mut running = crate::lock(&self.running);
        let (task, steered) = running
            .get_mut(&update.node)
            .ok_or("this node is not running, or it takes no changes while it runs")?;
        let values = task.check(&update.values)?;
        let msg = Live {
            task: task.task,
            values: values.clone(),
            playback: update.playback,
            finish: update.finish,
        };
        task.handle
            .live(msg)
            .map_err(|_| "this node has just ended".to_owned())?;
        steered.values.extend(values);
        steered.finish |= update.finish;
        if steered.any() {
            self.steered.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
}

impl JobState {
    pub(crate) fn steer(&self, update: LiveUpdate) -> Result<(), String> {
        self.live.update(update)
    }
}

impl Runtime {
    /// Tells a running node what changed. An error is a sentence for the user, and nothing has changed then.
    pub fn steer(&self, job: &crate::JobId, update: LiveUpdate) -> Result<(), String> {
        let state = crate::lock(&self.inner.jobs).get(job).cloned();
        state.ok_or("this run is not known any more")?.steer(update)
    }
}

#[cfg(test)]
#[path = "live_tests.rs"]
mod tests;
