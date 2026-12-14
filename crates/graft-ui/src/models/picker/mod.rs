//! The loader picker additions (MI): a model picked for a loader input applies its per-model defaults
//! (sampler, scheduler, steps, CFG, shift from its sidecar) to the samplers it feeds, in the same
//! transaction as the pick, and becomes the model the Model Info sidebar shows.

use gpui_kit::*;
use graft_graph::{EditOp, Scope};
use graft_registry::{ModelEntry, sidecar::ModelDefaults};
use graft_types::{InPortRef, NodeId, PortName};
use std::{collections::VecDeque, path::PathBuf};

use crate::canvas::model::{CanvasGraph, InputRow, WidgetKind};
use crate::mounts::Section;

/// The model last picked in a loader (the Model Info sidebar follows it).
#[derive(Default)]
pub(crate) struct PickedModel {
    pub path: Option<PathBuf>,
}

impl Global for PickedModel {}

pub(crate) fn install(cx: &mut App) {
    cx.set_global(PickedModel::default());
}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// Called after a model was set on a loader input.
pub(crate) fn picked(entry: &ModelEntry, cx: &mut App) {
    cx.set_global(PickedModel {
        path: Some(entry.path.clone()),
    });
}

/// The edits that apply a picked model's defaults, and a one-line note of what they set.
#[derive(Default)]
pub(crate) struct Applied {
    pub ops: Vec<EditOp>,
    pub note: Option<String>,
}

/// The defaults of `entry` as edits on every node the loader `loader` feeds (directly or through
/// other nodes) that has a matching unlinked input: `sampler` (or `sampler_name`), `scheduler`,
/// `steps`, `cfg`, `shift`. A sampler with `denoise` below 1 (a hires or img2img pass) keeps its
/// steps. A choice the input does not offer is skipped.
pub(crate) fn default_ops(
    graph: &CanvasGraph,
    scope: &Scope,
    loader: &str,
    entry: &ModelEntry,
) -> Applied {
    let defaults = graft_registry::sidecar::read_defaults(&entry.path);
    if defaults.is_empty() {
        return Applied::default();
    }
    let Some(start) = graph.find(loader) else {
        return Applied::default();
    };
    let start = start as usize;
    let mut seen = vec![false; graph.nodes.len()];
    seen[start] = true;
    let mut queue = VecDeque::from([start]);
    let mut ops = Vec::new();
    let mut nodes = 0;
    while let Some(ix) = queue.pop_front() {
        for w in graph.wires.iter().filter(|w| w.from.0 as usize == ix) {
            let to = w.to.0 as usize;
            if to < seen.len() && !seen[to] {
                seen[to] = true;
                queue.push_back(to);
            }
        }
        if ix == start {
            continue;
        }
        let node = &graph.nodes[ix];
        let partial = node
            .inputs
            .iter()
            .any(|r| r.port.name.as_str() == "denoise" && r.value.as_f64() < 0.999);
        let before = ops.len();
        for row in node
            .inputs
            .iter()
            .filter(|r| !r.linked && r.widget.is_some())
        {
            if let Some(value) = value_for(row, &defaults, partial) {
                ops.push(EditOp::SetInput {
                    scope: scope.clone(),
                    to: InPortRef {
                        node: NodeId::new(node.id.as_ref()),
                        port: PortName::new(row.port.name.as_str()),
                    },
                    value,
                });
            }
        }
        nodes += usize::from(ops.len() > before);
    }
    if ops.is_empty() {
        return Applied::default();
    }
    let what = summary(&defaults);
    let leaf = entry.name.rsplit('/').next().unwrap_or(&entry.name);
    let note = format!(
        "Applied the defaults of {leaf} to {nodes} node{}: {what}",
        if nodes == 1 { "" } else { "s" }
    );
    Applied {
        ops,
        note: Some(note),
    }
}

fn value_for(row: &InputRow, d: &ModelDefaults, partial: bool) -> Option<serde_json::Value> {
    let choice = |v: &Option<String>| {
        let v = v.as_ref()?;
        match &row.widget {
            Some(WidgetKind::Select { options })
                if !options.iter().any(|o| o.as_ref() == v.as_str()) =>
            {
                None
            }
            _ => Some(serde_json::Value::from(v.as_str())),
        }
    };
    let number = |v: Option<f64>| v.filter(|x| x.is_finite()).map(serde_json::Value::from);
    match row.port.name.as_str() {
        "sampler" | "sampler_name" => choice(&d.sampler),
        "scheduler" => choice(&d.scheduler),
        "steps" if !partial => d.steps.map(serde_json::Value::from),
        "cfg" => number(d.cfg),
        "shift" => number(d.shift),
        _ => None,
    }
}

/// "sampler euler, steps 8, CFG 1, shift 3".
pub(crate) fn summary(d: &ModelDefaults) -> String {
    let mut parts = Vec::new();
    if let Some(s) = &d.sampler {
        parts.push(format!("sampler {s}"));
    }
    if let Some(s) = &d.scheduler {
        parts.push(format!("scheduler {s}"));
    }
    if let Some(s) = d.steps {
        parts.push(format!("steps {s}"));
    }
    if let Some(c) = d.cfg {
        parts.push(format!("CFG {c}"));
    }
    if let Some(s) = d.shift {
        parts.push(format!("shift {s}"));
    }
    parts.join(", ")
}
