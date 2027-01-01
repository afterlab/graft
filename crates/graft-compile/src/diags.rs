//! Collecting diagnostics against the user document (`core-api.md` §4 codes).

use crate::NodePath;
use crate::flat::Origin;
use graft_graph::{Diagnostic, Diagnostics, Scope, Severity};
use graft_types::{NodeId, PortName};
use std::collections::{BTreeMap, BTreeSet};

/// A node of the document.
pub(crate) type Place = (Scope, NodeId);

/// A diagnostic and the flat node it was found on: one node of a subgraph is several flat ones, one per call.
pub(crate) struct Found {
    pub diag: Diagnostic,
    pub path: Option<NodePath>,
    /// The input there, also where the diagnostic leaves it out.
    pub port: Option<PortName>,
    /// It lies in a part this run does not take (`unused::settle`).
    pub unused: bool,
}

#[derive(Default)]
pub(crate) struct Diags(pub Vec<Found>);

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
        let diag = Diagnostic {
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
        };
        self.0.push(Found {
            diag,
            path: Some(path.clone()),
            port: port.cloned(),
            unused: false,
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
        let diag = Diagnostic {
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
        };
        self.0.push(Found {
            diag,
            path: None,
            port: port.cloned(),
            unused: false,
        });
    }
    /// Whether a node (the user-document node an inlined node reports on) has an error already.
    pub(crate) fn has_error_at(&self, origin: &Origin) -> bool {
        self.0.iter().map(|f| &f.diag).any(|d| {
            d.severity == Severity::Error
                && d.scope == origin.scope
                && d.node.as_ref() == Some(&origin.node)
        })
    }
    pub fn has_errors(&self) -> bool {
        self.errors().next().is_some()
    }
    pub fn errors(&self) -> impl Iterator<Item = &Found> {
        self.0.iter().filter(|f| f.diag.severity == Severity::Error)
    }
    /// All of them, each problem of a node once. A problem that only some calls of a subgraph have names those calls
    /// (`placed`: the paths each node of the document is in the run with).
    pub fn take(&mut self, placed: &BTreeMap<Place, BTreeSet<String>>) -> Diagnostics {
        let mut out: Vec<(Found, BTreeSet<String>)> = Vec::new();
        for f in std::mem::take(&mut self.0) {
            let path: Option<String> = f.path.as_ref().map(|p| p.0.clone());
            let same = |had: &&mut (Found, BTreeSet<String>)| {
                let (a, b) = (&had.0.diag, &f.diag);
                f.path.is_some()
                    && (&a.code, &a.scope, &a.node, &a.port)
                        == (&b.code, &b.scope, &b.node, &b.port)
                    && (a.message == b.message || had.0.unused != f.unused)
            };
            match out.iter_mut().find(same) {
                // One call needs what another leaves: it is an error.
                Some(had) if had.0.unused && !f.unused => {
                    *had = (f, path.into_iter().collect());
                }
                Some(had) if f.unused && !had.0.unused => {}
                Some(had) => had.1.extend(path),
                None => out.push((f, path.into_iter().collect())),
            }
        }
        let named = out.into_iter().map(|(mut f, paths)| {
            let place = f.diag.node.clone().map(|n| (f.diag.scope.clone(), n));
            let all = place.and_then(|p| placed.get(&p));
            let some = all.is_some_and(|all| paths.is_subset(all) && paths.len() < all.len());
            if some && f.diag.scope != Scope::Root && f.diag.hint.is_none() {
                let calls: Vec<&str> = (paths.iter())
                    .filter_map(|p| Some(p.rsplit_once('/')?.0))
                    .collect();
                let more = match calls.len() {
                    0..=3 => String::new(),
                    n => format!(" and {} more", n - 3),
                };
                let first = calls[..calls.len().min(3)].join(", ");
                f.diag.hint = Some(format!("Only in the call {first}{more}"));
            }
            f.diag
        });
        Diagnostics(named.collect())
    }
}
