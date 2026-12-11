//! Validation diagnostics shared by edit results, compile errors, the UI and MCP.

use crate::Scope;
use leaxer_types::{NodeId, PortName};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Diagnostic {
    pub severity: Severity,
    /// Stable dotted code: `type.mismatch`, `type.arch`, `input.required`, `input.range`,
    /// `model.missing`, `model.unsupported`, `node.unknown`, `node.deprecated`, `graph.cycle`,
    /// `flow.interface`, `list.length`, `vae.no_encoder`, `migration.applied`, …
    pub code: String,
    pub message: String,
    pub scope: Scope,
    #[serde(default)]
    pub node: Option<NodeId>,
    #[serde(default)]
    pub port: Option<PortName>,
    #[serde(default)]
    pub hint: Option<String>,
    /// A suggested fix the UI offers as one click and MCP returns as data (e.g. switch FLUX to
    /// model offload after an out-of-memory failure).
    #[serde(default)]
    pub fix: Option<crate::Transaction>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Diagnostics(pub Vec<Diagnostic>);

impl Diagnostics {
    pub fn has_errors(&self) -> bool {
        self.0.iter().any(|d| d.severity == Severity::Error)
    }
}
