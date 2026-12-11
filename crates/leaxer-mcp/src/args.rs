//! Tool arguments. Unknown fields are refused so a misspelt option is reported instead of ignored.

use leaxer_core::graph::GraphDoc;
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescribeNode {
    #[serde(rename = "type")]
    pub ty: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenGraph {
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
pub struct Run {
    pub doc: Option<String>,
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
pub struct CancelJob {
    pub job_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GetOutputs {
    pub job_id: String,
    pub thumbnails: Option<bool>,
    pub max_side: Option<u32>,
}

/// Decodes the arguments object of a call into `T`.
pub fn parse<T: serde::de::DeserializeOwned>(tool: &str, args: Option<serde_json::Map<String, Value>>) -> Result<T, crate::reply::Reply> {
    serde_json::from_value(Value::Object(args.unwrap_or_default())).map_err(|e| crate::reply::bad_args(tool, e))
}
