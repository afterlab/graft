//! Tool arguments. Unknown fields are refused so a misspelt option is reported instead of ignored.

use graft_core::{PrepareAction, graph::GraphDoc};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescribeNode {
    #[serde(rename = "type", alias = "ty")]
    pub ty: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpenGraph {
    pub path: Option<PathBuf>,
    pub new_title: Option<String>,
    pub png: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GetGraph {
    pub doc: Option<String>,
    #[serde(default)]
    pub include_layout: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditGraph {
    pub doc: Option<String>,
    pub base_revision: Option<u64>,
    pub label: Option<String>,
    pub ops: Vec<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetSelection {
    pub doc: Option<String>,
    /// Either the whole `SelectOp` object, or the op name with `items` beside it.
    pub op: Value,
    pub items: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Validate {
    pub doc: Option<String>,
    pub path: Option<PathBuf>,
    pub graph: Option<GraphDoc>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Save {
    pub doc: Option<String>,
    pub path: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DocOnly {
    pub doc: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportWorkflow {
    pub doc: Option<String>,
    /// A `.zip` file or a new folder.
    pub path: PathBuf,
    #[serde(default)]
    pub vendor_plugins: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReloadPlugins {
    /// Only rebuild these plugins' manifests (names); default: every plugin whose manifest is out of date.
    #[serde(default)]
    pub plugins: Vec<String>,
    #[serde(default = "yes")]
    pub regenerate: bool,
}

fn yes() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub doc: Option<String>,
    pub path: Option<PathBuf>,
    pub graph: Option<GraphDoc>,
    #[serde(default)]
    pub inputs: BTreeMap<String, Value>,
    /// Node ids, or the string `"interface"` (the interface outputs).
    pub targets: Option<Value>,
    pub count: Option<u32>,
    #[serde(default)]
    pub wait: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobStatus {
    pub job_id: String,
    #[serde(default)]
    pub wait: bool,
    pub timeout_s: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CancelJob {
    pub job_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Queue {
    #[serde(default = "Queue::status")]
    pub action: graft_core::QueueAction,
}

impl Queue {
    fn status() -> graft_core::QueueAction {
        graft_core::QueueAction::Status
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GetOutputs {
    pub job_id: String,
    pub thumbnails: Option<bool>,
    pub max_side: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ListOutputs {
    pub mark: Option<graft_core::MarkFilter>,
    pub limit: Option<u32>,
}

/// `mark` of `mark_outputs`.
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Mark {
    Keep,
    Reject,
    None,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct MarkOutputs {
    pub paths: Vec<PathBuf>,
    pub mark: Mark,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Prepare {
    pub doc: Option<String>,
    pub path: Option<PathBuf>,
    pub graph: Option<GraphDoc>,
    /// Without it the answer is the plan alone, and nothing happens.
    #[serde(default)]
    pub start: bool,
    /// Model ids of the plan's rows to leave out.
    #[serde(default)]
    pub skip: Vec<String>,
    /// Model ids of the rows' `others` to take in place of the chosen ones.
    #[serde(default)]
    pub instead: Vec<String>,
    #[serde(default)]
    pub then_run: bool,
    #[serde(default)]
    pub wait: bool,
    /// A preparation that began earlier: how far it is, or `action` for it.
    pub id: Option<String>,
    pub action: Option<PrepareAction>,
}

/// Tools that take no arguments.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NoArgs {}

/// Decodes the arguments object of a call into `T`.
pub fn parse<T: serde::de::DeserializeOwned>(
    tool: &str,
    args: Option<serde_json::Map<String, Value>>,
) -> Result<T, crate::reply::Reply> {
    serde_json::from_value(Value::Object(args.unwrap_or_default()))
        .map_err(|e| crate::reply::bad_args(tool, e))
}
