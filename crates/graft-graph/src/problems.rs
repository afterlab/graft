//! Problems told in groups, how far a check goes, and what a run would do: the shapes the app, MCP and the Assistant share.

use crate::{Scope, Severity};
use graft_types::{NodeId, PortName};
use serde::{Deserialize, Serialize};

fn none(n: &usize) -> bool {
    *n == 0
}

/// How much a check proves. Each level holds the ones before it.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum CheckLevel {
    /// Ids, sockets, types, cycles, scopes and the calls of subgraphs.
    Structural,
    /// The values too: limits, choices, required inputs, families of models, a switch with a known index.
    Semantic,
    /// What a run of the targets would do: its order, what is held, skipped or not reached.
    Execution,
    /// The files, models, plugins, Python parts and disk space it needs.
    Resource,
}

/// All problems in short: how many, and what they are, equal ones once.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ProblemSummary {
    pub errors: usize,
    pub warnings: usize,
    pub infos: usize,
    pub groups: Vec<ProblemGroup>,
    /// Groups past those listed.
    #[serde(default, skip_serializing_if = "none")]
    pub more_groups: usize,
}

/// Problems with one code and one cause.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ProblemGroup {
    pub code: String,
    pub severity: Severity,
    pub count: usize,
    /// The file or model all of them lack.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<String>,
    /// How many different files or models they lack, when those are too many to name.
    #[serde(default, skip_serializing_if = "none")]
    pub causes: usize,
    /// The first scopes they are in.
    pub scopes: Vec<Scope>,
    #[serde(default, skip_serializing_if = "none")]
    pub more_scopes: usize,
    /// How many calls of subgraphs they reach; a problem inside a subgraph counts once in `count`.
    #[serde(default, skip_serializing_if = "none")]
    pub calls: usize,
    pub examples: Vec<ProblemExample>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ProblemExample {
    /// The problem's `id`.
    pub id: String,
    pub scope: Scope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<NodeId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<PortName>,
    pub message: String,
}

/// What a run must not do. Nothing is held by default.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Hold {
    /// Nothing is sent or uploaded: nodes with an effect, and nodes of plugins that may reach the network, do not run.
    #[serde(default)]
    pub requests: bool,
    /// Nothing is saved outside the session's temporary files.
    #[serde(default)]
    pub files: bool,
}

impl Hold {
    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }
}

/// Which half of [`Hold`] kept a node from running.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HeldFor {
    Requests,
    Files,
}

/// A node that did not run, or would not, because the run holds it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HeldNode {
    /// Its path, as in the nodes of a job.
    pub node: String,
    pub held: HeldFor,
    /// One sentence: what it would have done.
    pub why: String,
}

/// A node that did not run, or would not, and the reason: what it needs was held, or nothing reads it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NotRun {
    pub node: String,
    pub why: String,
}

/// What a run of the targets would do.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunPath {
    /// The paths of the nodes that would run, in order.
    pub runs: Vec<String>,
    /// Those past a limit, here and in `not_run`.
    #[serde(default, skip_serializing_if = "none")]
    pub more_runs: usize,
    #[serde(default, skip_serializing_if = "none")]
    pub more_not_run: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<HeldNode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_run: Vec<NotRun>,
    /// The ids of the problems that stop it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<String>,
}

/// What only a run can show.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Unproven {
    pub scope: Scope,
    pub node: NodeId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<PortName>,
    /// One sentence: what is decided in the run.
    pub why: String,
    /// The inputs or branches that would fail if the run took them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub would_fail: Vec<String>,
}
