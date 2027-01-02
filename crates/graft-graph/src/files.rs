//! The input files a document names (`File` constants, also inside lists) and how to point them
//! somewhere else. Pure: reading, hashing and copying the files is the engine facade's job
//! (`graft-core` `portable`), which keeps saved documents free of absolute paths.

use crate::typer::Typer;
use crate::*;
use graft_types::*;
use serde_json::Value;
use std::{collections::BTreeMap, path::Path};

/// One `File` constant of a node input; `index` is its position when the input holds a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSite {
    pub scope: Scope,
    pub to: InPortRef,
    pub index: Option<usize>,
    pub file: FileRef,
}

impl FileSite {
    /// `node:port` or `node:port[i]`, for messages.
    pub fn label(&self) -> String {
        match self.index {
            Some(i) => format!("{}[{i}]", self.to),
            None => self.to.to_string(),
        }
    }
}

/// Every `File` constant in the document's scopes, typed by the node specs.
pub fn file_sites(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
) -> Vec<FileSite> {
    let typer = Typer::new(doc, specs, models);
    let mut out = Vec::new();
    for scope in doc.scopes() {
        for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            let Some(typing) = typer.typing(&scope, id) else {
                continue;
            };
            for (port, input) in &node.inputs {
                let Input::Const { value } = input else {
                    continue;
                };
                let Some(Some(ty)) = typing
                    .inputs
                    .iter()
                    .find(|(p, _)| p == port)
                    .map(|(_, t)| t)
                else {
                    continue;
                };
                let to = InPortRef {
                    node: id.clone(),
                    port: port.clone(),
                };
                match (ty, value) {
                    (Type::File(_), v) => out.extend(file_ref(v).map(|file| FileSite {
                        scope: scope.clone(),
                        to,
                        index: None,
                        file,
                    })),
                    (Type::List(e), Value::Array(items)) if matches!(**e, Type::File(_)) => {
                        out.extend(items.iter().enumerate().filter_map(|(i, v)| {
                            file_ref(v).map(|file| FileSite {
                                scope: scope.clone(),
                                to: to.clone(),
                                index: Some(i),
                                file,
                            })
                        }));
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

fn file_ref(v: &Value) -> Option<FileRef> {
    serde_json::from_value(v.clone()).ok()
}

/// The constants after pointing each site at its new file: one `(scope, input, value)` per input,
/// with every list element of that input replaced at once.
pub(crate) fn rewritten_inputs(
    doc: &GraphDoc,
    changes: &[(FileSite, FileRef)],
) -> Vec<(Scope, InPortRef, Value)> {
    let mut by_input: BTreeMap<(Scope, InPortRef), Value> = BTreeMap::new();
    for (site, new) in changes {
        let key = (site.scope.clone(), site.to.clone());
        let current = by_input.get(&key).cloned().or_else(|| {
            match doc
                .node(&site.scope, &site.to.node)?
                .inputs
                .get(&site.to.port)?
            {
                Input::Const { value } => Some(value.clone()),
                Input::Link { .. } => None,
            }
        });
        let Some(mut value) = current else { continue };
        let json = serde_json::to_value(new).unwrap_or(Value::Null);
        match (site.index, &mut value) {
            (None, v) => *v = json,
            (Some(i), Value::Array(items)) if i < items.len() => items[i] = json,
            _ => continue,
        }
        by_input.insert(key, value);
    }
    by_input
        .into_iter()
        .map(|((scope, to), v)| (scope, to, v))
        .collect()
}

/// The same as `set_input` ops, for a transaction.
pub fn rewrite_ops(doc: &GraphDoc, changes: &[(FileSite, FileRef)]) -> Vec<EditOp> {
    rewritten_inputs(doc, changes)
        .into_iter()
        .map(|(scope, to, value)| EditOp::SetInput { scope, to, value })
        .collect()
}

/// The document leaves the folder `dir` its relative input files are named from: the ones that are there get their
/// full path, and so do the files of assets it brought along.
pub fn name_inputs_in_full(
    doc: &mut GraphDoc,
    dir: &Path,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
) {
    let changes: Vec<_> = file_sites(doc, specs, models)
        .into_iter()
        .filter(|site| !FileRef::is_absolute_anywhere(&site.file.path))
        .filter_map(|site| {
            let full = site.file.resolve_in(dir);
            let file = FileRef {
                path: full.to_str()?.to_owned(),
                sha256: site.file.sha256.clone(),
            };
            full.is_file().then_some((site, file))
        })
        .collect();
    rewrite_in_place(doc, &changes);
    let brought = doc.assets.values_mut().flat_map(|a| &mut a.files);
    for path in brought.filter_map(|f| f.path.as_mut()) {
        let file = FileRef {
            path: path.clone(),
            sha256: None,
        };
        let full = file.resolve_in(dir);
        if !FileRef::is_absolute_anywhere(path)
            && full.is_file()
            && let Some(full) = full.to_str()
        {
            *path = full.to_owned();
        }
    }
}

/// Applies the changes to a document directly (a copy written into a bundle).
pub fn rewrite_in_place(doc: &mut GraphDoc, changes: &[(FileSite, FileRef)]) {
    for (scope, to, value) in rewritten_inputs(doc, changes) {
        if let Some(n) = doc.node_mut(&scope, &to.node) {
            n.inputs.insert(to.port, Input::Const { value });
        }
    }
}
