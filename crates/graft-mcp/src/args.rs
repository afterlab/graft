//! Tool arguments. Unknown fields are refused so a misspelt option is reported instead of ignored.

use crate::reply::{Reply, bad_args};
use graft_core::{
    PrepareAction,
    graph::{
        CheckLevel, Diagnostic, Find, GraphDoc, GraphQuery, HeldFor, Revision, Scope, Severity,
    },
};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DescribeNode {
    #[serde(rename = "type", alias = "ty")]
    pub ty: String,
    /// The document of an `@sub/...` type.
    pub doc: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ListDocuments {
    /// The files of the workflows folder, in place of the open documents.
    #[serde(default)]
    pub saved: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpenGraph {
    pub path: Option<PathBuf>,
    pub new_title: Option<String>,
    pub png: Option<PathBuf>,
    /// The id of an open document.
    pub copy: Option<String>,
}

#[derive(Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GetGraph {
    pub doc: Option<String>,
    #[serde(default)]
    pub include_layout: bool,
    #[serde(default, rename = "as")]
    pub form: GraphForm,
    pub scope: Option<String>,
    pub depth: Option<u32>,
    #[serde(default)]
    pub nodes: Vec<String>,
    #[serde(default)]
    pub types: Vec<String>,
    pub find: Option<Find>,
    pub upstream: Option<String>,
    pub downstream: Option<String>,
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub values: bool,
    pub since: Option<Revision>,
    pub edit: Option<String>,
    /// Another open document, a file, or `saved`.
    pub against: Option<String>,
    /// `node:port`: this one text, from `offset` on.
    pub text: Option<String>,
    pub offset: Option<usize>,
}

#[derive(Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphForm {
    #[default]
    Json,
    Lines,
}

impl GetGraph {
    /// The part that is asked for; none for the whole document.
    pub(crate) fn part(&self) -> Result<Option<GraphQuery>, Reply> {
        let scope = match &self.scope {
            Some(s) => Some(s.parse::<Scope>().map_err(|e| bad_args("get_graph", e))?),
            None => None,
        };
        let query = GraphQuery {
            scope,
            depth: self.depth,
            nodes: self.nodes.clone(),
            types: self.types.clone(),
            find: self.find,
            upstream: self.upstream.clone(),
            downstream: self.downstream.clone(),
            active: self.active,
            values: self.values,
        };
        Ok((query != GraphQuery::default()).then_some(query))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditGraph {
    pub doc: Option<String>,
    pub base_revision: Option<u64>,
    pub label: Option<String>,
    pub ops: Option<Vec<Value>>,
    #[serde(default)]
    pub preview: bool,
    /// The id of the edit to take back, in place of `ops`.
    pub undo: Option<String>,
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
    pub level: Option<CheckLevel>,
    /// As in `run`.
    pub targets: Option<Value>,
    #[serde(default)]
    pub hold: Vec<HeldFor>,
    // Which problems are listed.
    pub severity: Option<Severity>,
    pub code: Option<String>,
    pub scope: Option<String>,
    pub node: Option<String>,
    #[serde(default)]
    pub ids: Vec<String>,
    #[serde(default)]
    pub offset: usize,
    pub limit: Option<usize>,
}

impl Validate {
    /// Whether it asks for more than every version answers.
    pub(crate) fn is_plain(&self) -> bool {
        self.level.is_none()
            && self.targets.is_none()
            && self.hold.is_empty()
            && self.severity.is_none()
            && self.code.is_none()
            && self.scope.is_none()
            && self.node.is_none()
            && self.ids.is_empty()
            && self.offset == 0
            && self.limit.is_none()
    }

    /// Whether this problem is one of those asked for.
    pub(crate) fn lists(&self, d: &Diagnostic) -> bool {
        fn is<T: ToString>(asked: &Option<String>, has: Option<&T>) -> bool {
            asked
                .as_ref()
                .is_none_or(|a| has.is_some_and(|h| h.to_string() == *a))
        }
        self.severity.is_none_or(|s| s == d.severity)
            && is(&self.code, Some(&d.code))
            && is(&self.scope, Some(&d.scope))
            && is(&self.node, d.node.as_ref())
            && (self.ids.is_empty() || d.id.as_ref().is_some_and(|id| self.ids.contains(id)))
    }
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
    #[serde(default)]
    pub hold: Vec<HeldFor>,
    #[serde(default)]
    pub sets: Vec<graft_core::ValueSet>,
    pub seed: Option<graft_core::SetSeed>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobStatus {
    pub job_id: String,
    /// Up to so many lines of its log.
    pub log: Option<u32>,
    #[serde(default)]
    pub brief: bool,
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
    #[serde(default)]
    pub action: QueueDo,
    #[serde(default)]
    pub jobs: Vec<graft_core::RunRef>,
    pub state: Option<graft_core::JobStatus>,
    pub limit: Option<u32>,
}

/// `action` of `queue`.
#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum QueueDo {
    #[default]
    Status,
    Pause,
    Resume,
    List,
    Retry,
    First,
    Cancel,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ViewResult {
    pub of: Vec<graft_core::ResultRef>,
    /// x, y, width and height, from 0 to 1.
    pub crop: Option<[f64; 4]>,
    /// Seconds into a film.
    pub at: Option<f64>,
    #[serde(default)]
    pub details: bool,
    #[serde(default)]
    pub offset: usize,
    pub max_side: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Memory {
    /// Names of loaded models, `all` or `results`.
    #[serde(default)]
    pub free: Vec<String>,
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
    pub query: Option<String>,
    #[serde(default)]
    pub offset: u32,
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

/// `list_models`: a `ModelQuery`, and how to look.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ListModels {
    pub kind: Option<String>,
    pub arch: Option<String>,
    pub query: Option<String>,
    pub folder: Option<bool>,
    pub resolve: Option<String>,
    #[serde(default)]
    pub rescan: bool,
    pub limit: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ImportModel {
    pub path: PathBuf,
    pub kind: Option<String>,
    pub folder: Option<PathBuf>,
    pub name: Option<String>,
    #[serde(default)]
    pub how: graft_core::ImportHow,
    #[serde(default)]
    pub start: bool,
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
