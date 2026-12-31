//! The loader picker additions (MI): a model picked for a loader input applies its per-model defaults
//! (sampler, scheduler, steps, CFG, shift from its sidecar) to the samplers it feeds, in the same
//! transaction as the pick, and becomes the model selected in the Models panel.
//!
//! Repeat-rows inputs (Z2): a pick for one row edits that row; every edit of the rows also sets the
//! input the hint names as `files` (the rows' model references, which the engine resolves), and a
//! prompt's `<lora:name:w>` tags add the files they name to the rows that read that prompt. The
//! LoRA picker (`lora`) shows previews, trigger words and base models from the sidecars.

pub(crate) mod keys;
pub(crate) mod lora;

use gpui_kit::*;
use graft_graph::{EditOp, Scope};
use graft_registry::{ModelEntry, sidecar::ModelDefaults};
use graft_types::{InPortRef, NodeId, PortName};
use std::{collections::VecDeque, path::PathBuf};

use crate::canvas::InputTarget;
use crate::canvas::controls::Key;
use crate::canvas::controls::repeat_rows::{self, Row};
use crate::canvas::model::{CanvasGraph, InputRow, Value, WidgetKind};
use crate::mounts::Section;
use graft_registry::{ModelQuery, ModelRegistry};
use serde_json::Value as Json;

/// The model last picked in a loader (the Models panel selects it).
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
/// steps. A choice the input does not offer is skipped. `from_0`: the loader counts CFG from 0.
pub(crate) fn default_ops(
    graph: &CanvasGraph,
    scope: &Scope,
    loader: &str,
    from_0: bool,
    entry: &ModelEntry,
) -> Applied {
    let defaults = graft_registry::sidecar::read_defaults(&entry.path);
    let mut defaults = defaults.current(entry.detected.arch.as_ref());
    if from_0 {
        defaults.cfg = defaults.cfg.map(|c| (c - 1.0).max(0.0));
    }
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

/// The model reference a pick writes (the same fields a loader input gets).
fn model_ref(entry: &ModelEntry) -> Json {
    serde_json::to_value(graft_types::ModelRef {
        sha256: entry.sha256.clone(),
        name: entry.name.clone(),
        kind: entry.detected.kind.clone(),
        arch: entry.detected.arch.clone(),
        size: Some(entry.size),
        folder: entry.is_folder(),
        sources: Vec::new(),
    })
    .unwrap_or(Json::Null)
}

/// The row a pick for a repeat-rows input is for (set when its picker opens).
#[derive(Default)]
struct PendingRow(Option<(InputTarget, usize)>);

impl Global for PendingRow {}

pub(crate) fn pending_row(target: InputTarget, row: usize, cx: &mut App) {
    cx.set_global(PendingRow(Some((target, row))));
}

/// The model kind and the current name for row `n` of a repeat-rows input.
pub(crate) fn row_request(row: &InputRow, n: usize) -> Option<(String, Option<String>)> {
    let Some(WidgetKind::Rows { columns, list, .. }) = &row.widget else {
        return None;
    };
    let repeat_rows::Cell::Model { kind } = &repeat_rows::model_column(columns)?.cell else {
        return None;
    };
    let rows = repeat_rows::decode(&text_of(&row.value), *list, columns);
    let current = rows
        .get(n)
        .map(|r| repeat_rows::model_name(r, columns).to_owned())
        .filter(|n| !n.is_empty());
    Some((kind.to_string(), current))
}

fn text_of(v: &Value) -> String {
    match v {
        Value::Text(t) => t.to_string(),
        _ => String::new(),
    }
}

/// The edits that set a repeat-rows input to `rows`: the input itself and its `files` input.
fn rows_ops(scope: &Scope, node: &str, row: &InputRow, rows: &[Row]) -> Vec<EditOp> {
    let Some(WidgetKind::Rows {
        columns,
        list,
        files,
        ..
    }) = &row.widget
    else {
        return Vec::new();
    };
    let text = repeat_rows::encode(rows, *list, columns);
    let value = if *list {
        serde_json::from_str(&text).unwrap_or(Json::Array(Vec::new()))
    } else {
        Json::String(text)
    };
    let set = |port: &str, value: Json| EditOp::SetInput {
        scope: scope.clone(),
        to: InPortRef {
            node: NodeId::new(node),
            port: PortName::new(port),
        },
        value,
    };
    let mut ops = vec![set(row.port.name.as_ref(), value)];
    ops.extend(
        files
            .as_ref()
            .map(|f| set(f.as_ref(), repeat_rows::files_of(rows, columns))),
    );
    ops
}

/// A picked model for the row its picker was opened for: the edits, or `None` when the pick is for
/// an ordinary model input.
pub(crate) fn row_pick_ops(
    graph: &CanvasGraph,
    scope: &Scope,
    target: &InputTarget,
    entry: &ModelEntry,
    cx: &mut App,
) -> Option<Vec<EditOp>> {
    let pending = cx.try_global::<PendingRow>().and_then(|p| p.0.clone());
    cx.set_global(PendingRow(None));
    let (t, n) = pending.filter(|(t, _)| t.node == target.node && t.port == target.port)?;
    let node = &graph.nodes[graph.find(&t.node)? as usize];
    let row = node.inputs.iter().find(|r| r.port.name == t.port)?;
    let Some(WidgetKind::Rows { columns, list, .. }) = &row.widget else {
        return None;
    };
    let model = repeat_rows::model_column(columns)?.name.to_string();
    let mut rows = repeat_rows::decode(&text_of(&row.value), *list, columns);
    if n >= rows.len() {
        rows.push(repeat_rows::new_row(columns));
    }
    let i = n.min(rows.len() - 1);
    rows[i].insert(model, model_ref(entry));
    Some(rows_ops(scope, node.id.as_ref(), row, &rows))
}

/// The edits that go with setting input `key` to `value`: a repeat-rows input's `files` input, or for a
/// prompt input the files its `<lora:…>` tags name, added to the rows that read it (`tags_from`).
pub(crate) fn derived_ops(
    graph: &CanvasGraph,
    scope: &Scope,
    key: Key,
    kind: &WidgetKind,
    value: &Value,
    registry: Option<&ModelRegistry>,
) -> Vec<EditOp> {
    let Some(node) = graph.nodes.get(key.0 as usize) else {
        return Vec::new();
    };
    let Some(row) = node.inputs.get(key.1 as usize) else {
        return Vec::new();
    };
    if let WidgetKind::Rows {
        columns,
        list,
        files: Some(_),
        ..
    } = kind
    {
        let rows = repeat_rows::decode(&text_of(value), *list, columns);
        return rows_ops(scope, node.id.as_ref(), row, &rows)
            .into_iter()
            .skip(1)
            .collect();
    }
    let Value::Text(prompt) = value else {
        return Vec::new();
    };
    let Some(registry) = registry else {
        return Vec::new();
    };
    let mut ops = Vec::new();
    for reader in node.inputs.iter().filter(|r| matches!(&r.widget, Some(WidgetKind::Rows { tags_from: Some(p), .. }) if *p == row.port.name) && !r.linked) {
        let Some(WidgetKind::Rows { columns, list, .. }) = &reader.widget else { continue };
        let Some(col) = repeat_rows::model_column(columns) else { continue };
        let repeat_rows::Cell::Model { kind } = &col.cell else { continue };
        let mut rows = repeat_rows::decode(&text_of(&reader.value), *list, columns);
        let entries = registry.list(&ModelQuery { kind: Some(kind.to_string()), ..ModelQuery::default() });
        let mut added = false;
        for name in tag_names(prompt) {
            let have = rows.iter().any(|r| name_keys(repeat_rows::model_name(r, columns)).contains(&name));
            let Some(entry) = entries.iter().find(|e| name_keys(&e.name).contains(&name)).filter(|_| !have) else { continue };
            let mut r = repeat_rows::new_row(columns);
            r.insert(col.name.to_string(), model_ref(entry));
            rows.push(r);
            added = true;
        }
        if added {
            ops.extend(rows_ops(scope, node.id.as_ref(), reader, &rows));
        }
    }
    ops
}

/// The lower-case names of a prompt's `<lora:name:…>` (and `<lyco:…>`) tags, in order.
pub(crate) fn tag_names(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    let mut rest = lower.as_str();
    while let Some(start) = rest.find('<') {
        rest = &rest[start + 1..];
        let Some(body) = rest
            .strip_prefix("lora:")
            .or_else(|| rest.strip_prefix("lyco:"))
        else {
            continue;
        };
        let Some(end) = body.find(['>', '<']) else {
            break;
        };
        if body.as_bytes()[end] == b'>' {
            let name = body[..end]
                .split(':')
                .next()
                .unwrap_or_default()
                .trim()
                .replace('\\', "/");
            if !name.is_empty() && !out.contains(&name) {
                out.push(name);
            }
        }
        rest = &body[end..];
    }
    out
}

/// The lower-case forms a tag may name a model by (`sub/detail.safetensors`): the name, its last part,
/// and both without the extension (the Prompt LoRAs node matches the same way).
pub(crate) fn name_keys(name: &str) -> Vec<String> {
    let name = name.replace('\\', "/").to_lowercase();
    let leaf = name.rsplit('/').next().unwrap_or(&name).to_owned();
    let mut keys = vec![name.clone(), leaf.clone()];
    for k in [&name, &leaf] {
        if k.rsplit('/').next().is_some_and(|l| l.contains('.'))
            && let Some((stem, _)) = k.rsplit_once('.')
        {
            keys.push(stem.to_owned());
        }
    }
    keys
}
