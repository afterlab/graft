//! Collecting diagnostics against the user document (`core-api.md` §4 codes).

use crate::NodePath;
use crate::flat::Origin;
use graft_graph::{Diagnostic, Diagnostics, Scope, Severity};
use graft_types::PortName;

#[derive(Default)]
pub(crate) struct Diags(pub Vec<Diagnostic>);

impl Diags {
    /// A diagnostic on a node. Nodes inlined from a plugin's subgraph node point at the calling node
    /// and name their inner path in the message.
    pub fn at(
        &mut self,
        severity: Severity,
        code: &str,
        message: impl Into<String>,
        origin: &Origin,
        path: &NodePath,
        port: Option<&PortName>,
    ) {
        let message = message.into();
        let message = if origin.exact {
            message
        } else {
            format!("{path}: {message}")
        };
        self.0.push(Diagnostic {
            severity,
            code: code.to_owned(),
            message,
            scope: origin.scope.clone(),
            node: Some(origin.node.clone()),
            port: if origin.exact { port.cloned() } else { None },
            port_label: None,
            hint: None,
            fix: None,
            download: None,
            id: None,
        });
    }
    pub fn error(
        &mut self,
        code: &str,
        message: impl Into<String>,
        origin: &Origin,
        path: &NodePath,
        port: Option<&PortName>,
    ) {
        self.at(Severity::Error, code, message, origin, path, port);
    }
    pub fn warn(
        &mut self,
        code: &str,
        message: impl Into<String>,
        origin: &Origin,
        path: &NodePath,
        port: Option<&PortName>,
    ) {
        self.at(Severity::Warning, code, message, origin, path, port);
    }
    /// A diagnostic about the document as a whole (interface, overrides).
    pub fn root(
        &mut self,
        severity: Severity,
        code: &str,
        message: impl Into<String>,
        port: Option<&PortName>,
    ) {
        self.0.push(Diagnostic {
            severity,
            code: code.to_owned(),
            message: message.into(),
            scope: Scope::Root,
            node: None,
            port: port.cloned(),
            port_label: None,
            hint: None,
            fix: None,
            download: None,
            id: None,
        });
    }
    /// Whether a node (the user-document node an inlined node reports on) has an error already.
    pub(crate) fn has_error_at(&self, origin: &Origin) -> bool {
        self.0.iter().any(|d| {
            d.severity == Severity::Error
                && d.scope == origin.scope
                && d.node.as_ref() == Some(&origin.node)
        })
    }
    pub fn has_errors(&self) -> bool {
        self.0.iter().any(|d| d.severity == Severity::Error)
    }
    pub fn take(&mut self) -> Diagnostics {
        Diagnostics(std::mem::take(&mut self.0))
    }
}
