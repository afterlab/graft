//! A workflow as short lines, one per node: `sampler: Sampler model=ckpt:model steps=20`. Values that are the node's
//! defaults are left out; an input that still needs something is `latent=?`. `get_graph` with `as: "lines"` and the
//! Assistant's own picture of a workflow are written here.

use crate::call::Call;
use graft_core::{
    NodeQuery,
    graph::{CutLink, GraphDoc, Input, InputValue, Node, Scope, ScopePlace, ValueFrom},
    types::{NodeId, NodeSpec, NodeTypeRef, PortName, PortSpec},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{Display, Write},
    sync::Arc,
};

/// More nodes than this are not written out unasked.
pub const LARGE: usize = 60;
/// Characters of one value; a long prompt is cut in the middle of a large graph, not in a small one.
pub(crate) const VALUE: usize = 1_200;

/// The node types of the installed plugins, and which of them a short name tells apart.
pub struct Types {
    specs: BTreeMap<String, Arc<NodeSpec>>,
    short: BTreeMap<String, usize>,
}

impl Types {
    pub fn new<'a>(
        latest: impl Iterator<Item = (&'a graft_core::types::PluginName, &'a Arc<NodeSpec>)>,
    ) -> Self {
        let (mut specs, mut short) = (BTreeMap::new(), BTreeMap::new());
        for (plugin, spec) in latest {
            specs.insert(format!("{plugin}/{}", spec.id), spec.clone());
            *short.entry(spec.id.to_lowercase()).or_default() += 1;
        }
        Self { specs, short }
    }

    /// The types of this workflow, asked of the engine.
    pub(crate) async fn of(c: &Call<'_>, doc: &GraphDoc) -> Self {
        let mut specs = BTreeMap::new();
        for scope in doc.scopes() {
            for node in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.values()) {
                let NodeTypeRef::Plugin { plugin, name, .. } = &node.ty else {
                    continue;
                };
                let key = format!("{plugin}/{name}");
                if !specs.contains_key(&key)
                    && let Ok(spec) = c.engine.describe_node(node.ty.clone()).await
                {
                    specs.insert(key, Arc::new(spec));
                }
            }
        }
        let all = c.engine.search_nodes(NodeQuery::default()).await;
        let mut short = BTreeMap::new();
        for ty in all.unwrap_or_default().iter().map(|n| n.ty.to_string()) {
            let name = ty.rsplit('/').next().unwrap_or_default().to_lowercase();
            *short.entry(name).or_default() += 1;
        }
        Self { specs, short }
    }

    fn spec(&self, ty: &NodeTypeRef) -> Option<&Arc<NodeSpec>> {
        let NodeTypeRef::Plugin { plugin, name, .. } = ty else {
            return None;
        };
        self.specs.get(&format!("{plugin}/{name}"))
    }

    /// `Sampler` when only one plugin has it, else `graft.core@1.3/Sampler`.
    pub fn name(&self, ty: &NodeTypeRef) -> String {
        match ty {
            NodeTypeRef::Plugin { name, .. }
                if self.short.get(&name.to_lowercase()) == Some(&1) =>
            {
                name.clone()
            }
            ty => ty.to_string(),
        }
    }
}

/// A node and the scope it is in: an id is there once in each scope.
pub type Place = (Scope, NodeId);

/// The nodes to write: all, these and what they are linked to, or only these.
pub enum Which<'a> {
    All,
    Near(&'a BTreeSet<Place>),
    Only(&'a BTreeSet<Place>),
}

/// The nodes with these ids, in every scope that has one.
pub fn places<'a>(doc: &GraphDoc, ids: impl IntoIterator<Item = &'a String>) -> BTreeSet<Place> {
    let ids: Vec<NodeId> = ids.into_iter().map(|id| NodeId::new(id.as_str())).collect();
    let of = |scope: Scope| {
        let here = ids.iter().filter(|id| doc.node(&scope, id).is_some());
        here.map(|id| (scope.clone(), id.clone()))
            .collect::<Vec<_>>()
    };
    doc.scopes().flat_map(of).collect()
}

pub fn count(doc: &GraphDoc) -> usize {
    let nodes = |s: Scope| doc.scope_nodes(&s).map_or(0, |n| n.len());
    doc.scopes().map(nodes).sum()
}

/// What a part of a workflow says beside its nodes ([`graft_core::graph::GraphPart`]).
#[derive(Default)]
pub struct Beside<'a> {
    pub values: BTreeMap<String, BTreeMap<NodeId, BTreeMap<PortName, InputValue>>>,
    pub places: &'a [ScopePlace],
    pub cut: &'a [CutLink],
    /// The tool that reads a value the lines cut, with its `text` ([`crate::texts::read`]); they name it there.
    pub whole: Option<&'a str>,
}

/// The lines of the workflow; those of a subgraph follow a line with its id and title.
pub fn lines(doc: &GraphDoc, types: &Types, which: &Which) -> String {
    lines_with(doc, types, which, &Beside::default())
}

/// [`lines`] of a part: also where its subgraphs are called, every value that was asked for, and the links that lead out.
pub fn lines_with(doc: &GraphDoc, types: &Types, which: &Which, beside: &Beside) -> String {
    let mut out = String::new();
    for scope in doc.scopes() {
        let Some(nodes) = doc.scope_nodes(&scope) else {
            continue;
        };
        let chosen = match which {
            Which::All => None,
            Which::Near(places) => Some(neighbours(nodes.iter(), &here(places, &scope))),
            Which::Only(places) => Some(here(places, &scope)),
        };
        let layout = doc.scope_layout(&scope);
        let mut body = String::new();
        for (id, node) in nodes.iter() {
            if chosen.as_ref().is_some_and(|n| !n.contains(id)) {
                continue;
            }
            // A frame's mode wins over the node's own, and is not changed with it.
            let frame = layout.and_then(|l| l.frame_mode_of(id)).map(|(_, m)| m);
            let mode = match frame {
                Some(m) => name_of(m).map(|m| format!("{m} by its frame")),
                None if node.mode.is_active() => None,
                None => name_of(node.mode),
            };
            let values = beside.values.get(&scope.to_string());
            let values = values.and_then(|v| v.get(id));
            let whole = Whole {
                tool: beside.whole,
                scope: &scope,
                node: id,
            };
            line(&mut body, id, node, mode.as_deref(), types, values, &whole);
        }
        if body.is_empty() {
            continue;
        }
        if let Scope::Subgraph(id) = &scope {
            let title = doc.subgraphs.get(id).map_or("", |s| s.title.as_str());
            let place = beside.places.iter().find(|p| p.scope == scope);
            let calls = place.into_iter().flat_map(|p| &p.called_by);
            let calls: Vec<String> = calls
                .map(|c| match &c.scope {
                    Scope::Root => c.node.to_string(),
                    inner => format!("{inner}/{}", c.node),
                })
                .collect();
            let calls = match calls.is_empty() {
                true => String::new(),
                false => format!(" (called by {})", calls.join(", ")),
            };
            let _ = writeln!(out, "inside subgraph {id} {}{calls}:", quoted(title));
        }
        out.push_str(&body);
    }
    if !beside.cut.is_empty() {
        let cut = beside.cut.iter().map(|c| match &c.scope {
            Scope::Root => format!("{} to {}", c.from, c.to),
            inner => format!("{} to {} in {inner}", c.from, c.to),
        });
        let _ = writeln!(
            out,
            "links that lead out: {}",
            cut.collect::<Vec<_>>().join("; ")
        );
    }
    out
}

/// The name a mode has in documents.
fn name_of(mode: impl serde::Serialize) -> Option<String> {
    let name = serde_json::to_value(mode).ok()?;
    name.as_str().map(str::to_owned)
}

/// These nodes and what they are linked to.
pub fn near(doc: &GraphDoc, of: &BTreeSet<Place>) -> BTreeSet<Place> {
    let around = |scope: Scope| {
        let nodes = doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter());
        let found = neighbours(nodes, &here(of, &scope));
        found.into_iter().map(move |id| (scope.clone(), id))
    };
    doc.scopes().flat_map(around).collect()
}

fn here(places: &BTreeSet<Place>, scope: &Scope) -> BTreeSet<NodeId> {
    let of = places.iter().filter(|(s, _)| s == scope);
    of.map(|(_, id)| id.clone()).collect()
}

fn neighbours<'a>(
    nodes: impl Iterator<Item = (&'a NodeId, &'a Node)>,
    ids: &BTreeSet<NodeId>,
) -> BTreeSet<NodeId> {
    let mut near = BTreeSet::new();
    for (id, node) in nodes {
        let own = ids.contains(id);
        if own {
            near.insert(id.clone());
        }
        for input in node.inputs.values() {
            let Input::Link { from } = input else {
                continue;
            };
            if own {
                near.insert(from.node.clone());
            } else if ids.contains(&from.node) {
                near.insert(id.clone());
            }
        }
    }
    near
}

/// How what was cut in a line is read whole.
struct Whole<'a> {
    tool: Option<&'a str>,
    scope: &'a Scope,
    node: &'a NodeId,
}

impl Whole<'_> {
    /// [`short_value`] of what stands at `port`.
    fn value(&self, value: &Value, port: impl Display) -> String {
        short(value, &|| {
            let Some(tool) = self.tool else {
                return String::new();
            };
            let scope = match self.scope {
                Scope::Root => String::new(),
                inner => format!(" scope={inner}"),
            };
            format!(": {tool} text={}:{port}{scope}", self.node)
        })
    }
}

fn line(
    out: &mut String,
    id: &NodeId,
    node: &Node,
    mode: Option<&str>,
    types: &Types,
    values: Option<&BTreeMap<PortName, InputValue>>,
    whole: &Whole,
) {
    let _ = write!(out, "{id}: {}", types.name(&node.ty));
    if let Some(title) = node.title.as_deref().filter(|t| !t.is_empty()) {
        let _ = write!(out, " {}", quoted(title));
    }
    if let Some(mode) = mode {
        let _ = write!(out, " ({mode})");
    }
    let spec = types.spec(&node.ty);
    let port = |name: &PortName| {
        let of = |p: &&PortSpec| p.name.as_str() == name.base();
        spec.and_then(|s| s.inputs.iter().find(of))
    };
    for (name, input) in &node.inputs {
        match input {
            Input::Link { from } => {
                let _ = write!(out, " {name}={from}");
                let known = values.and_then(|v| v.get(name)?.value.as_ref());
                if let Some(value) = known {
                    let _ = write!(out, "(={})", whole.value(value, name));
                }
            }
            Input::Const { value } => {
                let default = port(name).and_then(|p| p.default.as_ref());
                if values.is_some() || default != Some(value) {
                    let _ = write!(out, " {name}={}", whole.value(value, name));
                }
            }
        }
    }
    for p in spec.into_iter().flat_map(|s| &s.inputs) {
        let given = node.inputs.keys().any(|n| n.base() == p.name.as_str());
        let least = p.variadic.map_or(1, |v| v.min);
        let has_default = p.default.as_ref().is_some_and(|d| !d.is_null());
        if !given && !p.optional && !has_default && least > 0 {
            let _ = write!(out, " {}=?", p.name);
        }
    }
    let unset = values.into_iter().flatten();
    for (name, value) in unset.filter(|(_, v)| v.is == ValueFrom::Default) {
        if let Some(value) = value.value.as_ref().filter(|v| !v.is_null()) {
            let _ = write!(out, " {name}={}(default)", whole.value(value, name));
        }
    }
    for (name, value) in &node.props {
        let _ = write!(
            out,
            " [{name}={}]",
            whole.value(value, format_args!("props.{name}"))
        );
    }
    out.push('\n');
}

/// A model by its name, a seed by its number, anything else as JSON.
pub fn short_value(value: &Value) -> String {
    short(value, &String::new)
}

/// `rest`: how what is cut off is read.
fn short(value: &Value, rest: &dyn Fn() -> String) -> String {
    let text = |k: &str| value.get(k).and_then(Value::as_str);
    if let (Some(name), Some(_)) = (text("name"), text("kind")) {
        return quoted(name);
    }
    if let (Some(mode), Some(n)) = (text("mode"), value.get("value").and_then(Value::as_u64)) {
        return match mode {
            "random" => "random".into(),
            mode => format!("{mode}:{n}"),
        };
    }
    match value {
        Value::String(s) => as_data(cut(s, rest)),
        v => cut(&v.to_string(), rest),
    }
}

/// Text of a workflow or a file, as data: in quotes, on one line, and unable to end the block it stands in.
pub fn quoted(text: &str) -> String {
    as_data(cut(text, &String::new))
}

fn as_data(text: String) -> String {
    let quoted = Value::String(text).to_string();
    quoted.replace("</", "<\\/")
}

fn cut(text: &str, rest: &dyn Fn() -> String) -> String {
    let n = text.chars().count();
    if n <= VALUE {
        return text.to_owned();
    }
    let start: String = text.chars().take(VALUE).collect();
    format!("{start}… ({} more characters{})", n - VALUE, rest())
}
