//! Validation diagnostics shared by edit results, compile errors, the UI and MCP.

use crate::{GraphDoc, Scope};
use graft_types::{NodeId, PortName};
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
    /// The label the node type gives that port, when it declares one (`port` is always the name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port_label: Option<String>,
    #[serde(default)]
    pub hint: Option<String>,
    /// A suggested fix the UI offers as one click and MCP returns as data (e.g. switch FLUX to
    /// model offload after an out-of-memory failure).
    #[serde(default)]
    pub fix: Option<crate::Transaction>,
    /// `model.missing` for a model a plugin declares: the app offers "Download", MCP and the CLI name
    /// `download_models` / `graft models download <plugin> <model>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download: Option<crate::DeclaredModelRef>,
    /// `p_...`: names the problem until it is gone, also over later edits and a reopen. Left out where nobody gave one.
    /// Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Diagnostics(pub Vec<Diagnostic>);

impl Diagnostics {
    /// Fills `port_label` of every diagnostic that names a port, from the node type's declaration.
    pub fn label_ports(&mut self, doc: &GraphDoc, specs: &dyn crate::SpecSource) {
        for d in &mut self.0 {
            let (Some(node), Some(port)) = (&d.node, &d.port) else {
                continue;
            };
            let Some(node) = doc.node(&d.scope, node) else {
                continue;
            };
            let Some(spec) = specs.spec(&node.ty) else {
                continue;
            };
            // A variadic input is named `parts.0`: its declaration is `parts`.
            let base = port.as_str().split('.').next().unwrap_or_default();
            d.port_label = spec
                .inputs
                .iter()
                .find(|p| p.name.as_str() == base || p.name == *port)
                .and_then(|p| p.label.clone())
                .or_else(|| {
                    spec.outputs
                        .iter()
                        .find(|p| p.name == *port)
                        .and_then(|p| p.label.clone())
                });
        }
    }

    pub fn has_errors(&self) -> bool {
        self.0.iter().any(|d| d.severity == Severity::Error)
    }
}
