//! An open workflow that came from elsewhere reads only what its [`Reach`] holds. What its user or an agent sets in it is
//! noted here, so that the engine can let it read that too; a paste and what Graft changes by itself are not. What is
//! copied out of it takes paths that lead outside along as names only.

use crate::*;
use graft_types::{
    reach::{font_path, names_font, reads_path},
    *,
};
use serde_json::Value;
use std::{collections::BTreeMap, path::Path, sync::Arc};

/// A value somebody set in the workflow. The input `$in:<name>` is the value of a subgraph's input.
#[derive(Clone, Debug, PartialEq)]
pub struct Chosen {
    pub scope: Scope,
    pub to: InPortRef,
    pub value: Value,
}

#[derive(Default)]
pub(crate) struct Elsewhere {
    reach: Option<Arc<Reach>>,
    chosen: Vec<Chosen>,
}

/// Every text in a value.
fn texts<'v>(v: &'v Value, out: &mut Vec<&'v str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Array(items) => items.iter().for_each(|v| texts(v, out)),
        Value::Object(map) => map.values().for_each(|v| texts(v, out)),
        _ => {}
    }
}

/// Whether the document holds this text as, or in, a value somewhere.
fn says(doc: &GraphDoc, text: &str) -> bool {
    let has = |v: &Value| {
        let mut all = Vec::new();
        texts(v, &mut all);
        all.contains(&text)
    };
    let nodes = doc
        .nodes
        .values()
        .chain(doc.subgraphs.values().flat_map(|s| s.nodes.values()));
    let defaults = doc
        .subgraphs
        .values()
        .flat_map(|s| &s.inputs)
        .filter_map(|i| i.default.as_ref());
    let files = doc
        .assets
        .values()
        .flat_map(|a| &a.files)
        .filter_map(|f| f.path.as_deref());
    nodes
        .flat_map(|n| n.inputs.values())
        .any(|i| matches!(i, Input::Const { value } if has(value)))
        || defaults.into_iter().any(has)
        || files.into_iter().any(|p| p == text)
}

impl Session {
    /// `None`: a workflow made here, which reads everything.
    pub fn set_reach(&mut self, reach: Option<Arc<Reach>>) {
        self.elsewhere.reach = reach;
    }

    /// Whether the workflow may read the file at this full path. What was set a moment ago counts.
    pub fn reads(&self, path: &Path) -> bool {
        let Some(reach) = &self.elsewhere.reach else {
            return true;
        };
        let folder = self
            .path()
            .and_then(|p| p.parent())
            .unwrap_or(Path::new(""));
        let chosen = || {
            let mut all = Vec::new();
            for c in &self.elsewhere.chosen {
                texts(&c.value, &mut all);
            }
            let mut all = all.into_iter().map(|text| FileRef {
                path: text.to_owned(),
                sha256: None,
            });
            all.any(|f| f.resolve_in(folder) == path)
        };
        reach.allows(path) || chosen()
    }

    /// The document to show: files of its assets that it may not read have no path.
    pub fn to_show(&self) -> Arc<GraphDoc> {
        let doc = self.snapshot();
        if self.elsewhere.reach.is_none() {
            return doc;
        }
        let folder = self
            .path()
            .and_then(|p| p.parent())
            .unwrap_or(Path::new(""));
        let out = |f: &BoundFile| {
            f.path
                .as_ref()
                .is_some_and(|p| !self.reads(&folder.join(p)))
        };
        if !doc.assets.values().flat_map(|a| &a.files).any(out) {
            return doc;
        }
        let mut shown = (*doc).clone();
        for file in shown.assets.values_mut().flat_map(|a| &mut a.files) {
            if out(file) {
                file.path = None;
            }
        }
        Arc::new(shown)
    }

    /// What was set since the last call.
    pub fn take_chosen(&mut self) -> Vec<Chosen> {
        std::mem::take(&mut self.elsewhere.chosen)
    }

    /// Notes what an edit sets. A value that only repeats what the workflow says already is nobody's choice.
    pub(crate) fn note_chosen(&mut self, ops: &[EditOp], origin: &Origin, before: &GraphDoc) {
        if self.elsewhere.reach.is_none()
            || !matches!(origin, Origin::Ui | Origin::Mcp { .. } | Origin::Cli)
        {
            return;
        }
        let mut set: Vec<(Scope, InPortRef, &Value)> = Vec::new();
        for op in ops {
            match op {
                EditOp::SetInput { scope, to, value } => {
                    set.push((scope.clone(), to.clone(), value))
                }
                EditOp::AddNode {
                    scope,
                    id: Some(id),
                    inputs,
                    ..
                } => {
                    for (port, input) in inputs {
                        if let Input::Const { value } = input {
                            let to = InPortRef {
                                node: id.clone(),
                                port: port.clone(),
                            };
                            set.push((scope.clone(), to, value));
                        }
                    }
                }
                EditOp::SetSubgraphInterface { id, inputs, .. } => {
                    for input in inputs {
                        if let Some(value) = &input.default {
                            let to = InPortRef {
                                node: NodeId::new(NodeId::SUBGRAPH_INPUTS),
                                port: input.name.clone(),
                            };
                            set.push((Scope::Subgraph(id.clone()), to, value));
                        }
                    }
                }
                _ => {}
            }
        }
        for (scope, to, value) in set {
            let mut all = Vec::new();
            texts(value, &mut all);
            // In a list of files only those that are new are chosen.
            let new = |t: &str| !says(before, t);
            let value = match value {
                Value::Array(items) => Value::Array(
                    items
                        .iter()
                        .filter(|v| {
                            let mut all = Vec::new();
                            texts(v, &mut all);
                            all.iter().any(|t| new(t))
                        })
                        .cloned()
                        .collect(),
                ),
                Value::Object(map) => {
                    let path = map.get("path").and_then(Value::as_str);
                    if !path.is_some_and(new) {
                        continue;
                    }
                    value.clone()
                }
                value if all.iter().any(|t| new(t)) => value.clone(),
                _ => continue,
            };
            self.elsewhere.chosen.push(Chosen { scope, to, value });
        }
    }

    /// What is copied out of a workflow from elsewhere: a path that leads out of its folder is only a name there.
    pub(crate) fn names_only(&self, mut part: Fragment) -> Fragment {
        let Some(reach) = &self.elsewhere.reach else {
            return part;
        };
        let folder = self.path().and_then(|p| p.parent());
        let out = |text: &str| {
            let text = FileRef {
                path: text.to_owned(),
                sha256: None,
            };
            let portable = FileRef::is_portable(&FileRef::portable_path(&text.path));
            let whole = text.resolve_in(folder.unwrap_or(Path::new("")));
            !(portable || reach.names(&whole))
        };
        let specs = self.sources().0;
        let scopes = std::iter::once(&mut part.nodes)
            .chain(part.subgraphs.values_mut().map(|s| &mut s.nodes));
        let mut names = Names::new(&out, &|_| None);
        for nodes in scopes {
            names.nodes(nodes, &*specs);
        }
        names.rest(&mut part.subgraphs, &mut part.assets);
        part
    }
}

/// The workflow as it may leave this computer inside a picture it made: a path that says where something lies (a full one,
/// or one with `..`) is only its last part, with the file's hash beside it. So is any text that lies in the `home` folder.
/// `hash` reads a file that has none yet. Gives what was shortened: each text and what stands for it now.
pub fn names_for_sharing(
    doc: &mut GraphDoc,
    specs: &dyn SpecSource,
    home: Option<&Path>,
    hash: &dyn Fn(&str) -> Option<Sha256>,
) -> BTreeMap<String, String> {
    let out = |text: &str| !FileRef::is_portable(&FileRef::portable_path(text));
    let mut names = Names::new(&out, hash);
    names.nodes(&mut doc.nodes, specs);
    for s in doc.subgraphs.values_mut() {
        names.nodes(&mut s.nodes, specs);
    }
    names.rest(&mut doc.subgraphs, &mut doc.assets);
    let named = names.named;
    let mut more = BTreeMap::new();
    let scopes =
        std::iter::once(&mut doc.nodes).chain(doc.subgraphs.values_mut().map(|s| &mut s.nodes));
    for nodes in scopes {
        for_each_node_mut(nodes, |_, node| {
            for input in node.inputs.values_mut() {
                if let Input::Const { value } = input {
                    names_of_value(value, &named, home, &mut more);
                }
            }
        });
    }
    for s in doc.subgraphs.values_mut() {
        for input in &mut s.inputs {
            if let Some(value) = &mut input.default {
                names_of_value(value, &named, home, &mut more);
            }
        }
    }
    more.extend(named);
    more
}

/// A value given for a run, as it may stand inside a picture; `named` is what [`names_for_sharing`] gave.
pub fn value_for_sharing(
    value: &mut Value,
    home: Option<&Path>,
    named: &BTreeMap<String, String>,
    hash: &dyn Fn(&str) -> Option<Sha256>,
) {
    let out = |text: &str| !FileRef::is_portable(&FileRef::portable_path(text));
    Names::new(&out, hash).shorten(value, false);
    names_of_value(value, named, home, &mut BTreeMap::new());
}

/// Replaces the texts that are in `named`, and those that lie in `home`.
fn names_of_value(
    value: &mut Value,
    named: &BTreeMap<String, String>,
    home: Option<&Path>,
    more: &mut BTreeMap<String, String>,
) {
    match value {
        Value::Array(items) => {
            for v in items {
                names_of_value(v, named, home, more);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                names_of_value(v, named, home, more);
            }
        }
        Value::String(s) => {
            let at_home = home.is_some_and(|h| {
                let path = Path::new(s.as_str());
                !s.contains('\n') && path.starts_with(h) && path != Path::new("/")
            });
            let short = named.get(s.as_str()).cloned();
            if let Some(short) = short.or_else(|| at_home.then(|| last_part(s))) {
                more.insert(s.clone(), short.clone());
                *s = short;
            }
        }
        _ => {}
    }
}

struct Names<'a> {
    out: &'a dyn Fn(&str) -> bool,
    hash: &'a dyn Fn(&str) -> Option<Sha256>,
    named: BTreeMap<String, String>,
}

impl<'a> Names<'a> {
    fn new(out: &'a dyn Fn(&str) -> bool, hash: &'a dyn Fn(&str) -> Option<Sha256>) -> Self {
        Self {
            out,
            hash,
            named: BTreeMap::new(),
        }
    }

    fn nodes(&mut self, nodes: &mut NodeMap, specs: &dyn SpecSource) {
        // A text that is a path because of the input it goes to.
        let feeding: Vec<NodeId> = nodes
            .iter()
            .flat_map(|(_, n)| n.inputs.iter().map(move |(p, i)| (n, p, i)))
            .filter_map(|(n, port, input)| match input {
                Input::Link { from } => {
                    let spec = specs.spec(&n.ty)?;
                    (reads_path(&spec, port) || names_font(&spec, port)).then(|| from.node.clone())
                }
                Input::Const { .. } => None,
            })
            .collect();
        for_each_node_mut(nodes, |id, node| {
            let spec = specs.spec(&node.ty);
            for (port, input) in &mut node.inputs {
                let Input::Const { value } = input else {
                    continue;
                };
                let text = feeding.contains(id)
                    || spec
                        .as_ref()
                        .is_some_and(|s| reads_path(s, port) || names_font(s, port));
                self.shorten(value, text);
            }
        });
    }

    /// The subgraphs' own values and the files that assets bring along.
    fn rest(
        &mut self,
        subgraphs: &mut BTreeMap<SubgraphId, Subgraph>,
        assets: &mut BTreeMap<String, AssetBinding>,
    ) {
        for input in subgraphs.values_mut().flat_map(|s| &mut s.inputs) {
            if let Some(value) = &mut input.default {
                self.shorten(value, false);
            }
        }
        for file in assets.values_mut().flat_map(|a| &mut a.files) {
            if file.path.as_deref().is_some_and(self.out) {
                file.path = None;
            }
        }
    }

    /// Leaves of every path in the value that leads out its last part; `text`: a text is a path here.
    fn shorten(&mut self, value: &mut Value, text: bool) {
        match value {
            Value::Array(items) => items.iter_mut().for_each(|v| self.shorten(v, text)),
            Value::String(s)
                if text && font_path(s) && (s.starts_with('~') || (self.out)(s)) =>
            {
                let short = last_part(s);
                self.named.insert(std::mem::replace(s, short.clone()), short);
            }
            Value::Object(map) => {
                if let Some(Value::String(path)) = map.get("path")
                    && (self.out)(path)
                {
                    let (full, short) = (path.clone(), last_part(path));
                    if !map.contains_key("sha256")
                        && let Some(sha) = (self.hash)(&full)
                    {
                        map.insert("sha256".into(), sha.as_str().into());
                    }
                    map.insert("path".into(), short.clone().into());
                    self.named.insert(full, short);
                }
            }
            _ => {}
        }
    }
}

/// The last part of a path written on any platform.
pub fn last_part(path: &str) -> String {
    let path = FileRef::portable_path(path);
    let name = path.trim_end_matches('/').rsplit('/').next();
    name.unwrap_or_default().to_owned()
}
