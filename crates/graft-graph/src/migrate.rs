//! Bringing a document up to date with the installed nodes. A node written against an older major of its type
//! is rewritten with the ops the newer spec declares (`docs/contracts/plugin-manifest.md` §5), and every old
//! name of a node, port or choice (`aliases`) by its current one. No Python runs.

use crate::sources::NoModels;
use crate::typer::Typer;
use crate::{Diagnostic, GraphDoc, Input, Scope, Severity, SpecSource, for_each_node_mut};
use graft_types::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Every node settles in two or three rounds; migrations that retype in a circle stop here.
const MAX_ROUNDS: usize = 8;

/// A node that [`migrate_document`] rewrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Migrated {
    pub scope: Scope,
    pub node: NodeId,
    /// The type it had, and the one it has now.
    pub from: NodeTypeRef,
    pub to: NodeTypeRef,
    /// What became of its names and values: `length is now frames`.
    pub changes: Vec<String>,
    /// The inputs whose number counts from 1 now and counted from 0 in the file ([`crate::raise_given`]).
    pub raised: Vec<PortName>,
}

impl Migrated {
    pub fn message(&self) -> String {
        let Self { node, from, to, .. } = self;
        let changes = self.changes.join("; ");
        match (from == to, changes.is_empty()) {
            (true, _) => format!("{node} was brought up to date: {changes}"),
            (false, true) => format!("{node} was upgraded from {from} to {to}"),
            (false, false) => format!("{node} was upgraded from {from} to {to}: {changes}"),
        }
    }

    pub fn diagnostic(&self) -> Diagnostic {
        Diagnostic {
            severity: Severity::Info,
            code: "migration.applied".to_owned(),
            message: self.message(),
            scope: self.scope.clone(),
            node: Some(self.node.clone()),
            port: None,
            port_label: None,
            hint: None,
            fix: None,
            download: None,
            id: None,
        }
    }
}

/// Why a node could not be moved to a newer version.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum MigrateError {
    #[error("{target} is an older major than the node's {current}")]
    Downgrade {
        current: NodeTypeRef,
        target: NodeTypeRef,
    },
    #[error("migration retypes the node to {0:?}, which is not a node type")]
    BadRetype(String),
    #[error("node {0} does not exist")]
    MissingNode(NodeId),
}

/// The reference a spec is installed under.
pub fn spec_ref(plugin: &PluginName, spec: &NodeSpec) -> NodeTypeRef {
    NodeTypeRef::Plugin {
        plugin: plugin.clone(),
        version: spec.version,
        name: spec.id.clone(),
    }
}

/// Rewrites one node to `target`: runs every migration step from the node's major up to the target's
/// (ascending), then sets the node's type. A minor change only retypes. Returns the type it had.
pub(crate) fn upgrade_node(
    doc: &mut GraphDoc,
    scope: &Scope,
    id: &NodeId,
    plugin: &PluginName,
    target: &NodeSpec,
) -> Result<NodeTypeRef, MigrateError> {
    let before = doc
        .node(scope, id)
        .ok_or_else(|| MigrateError::MissingNode(id.clone()))?
        .ty
        .clone();
    let new_ref = spec_ref(plugin, target);
    let NodeTypeRef::Plugin { version, .. } = &before else {
        return Ok(before);
    };
    if version.major > target.version.major {
        return Err(MigrateError::Downgrade {
            current: before,
            target: new_ref,
        });
    }
    let mut steps: Vec<&Migration> = target
        .migrations
        .iter()
        .filter(|m| m.from >= version.major && m.from < target.version.major)
        .collect();
    steps.sort_by_key(|m| m.from);
    // Read first, so a migration that cannot finish changes nothing.
    let mut retyped = None;
    for op in steps.iter().flat_map(|m| &m.ops) {
        if let MigrationOp::Retype { to } = op {
            retyped = Some(
                to.parse::<NodeTypeRef>()
                    .map_err(|_| MigrateError::BadRetype(to.clone()))?,
            );
        }
    }
    for op in steps.iter().flat_map(|m| &m.ops) {
        match op {
            MigrationOp::RenameInput { from, to } => {
                rename_input(doc, scope, id, from, to);
            }
            MigrationOp::RenameOutput { from, to } => rename_output(doc, scope, id, from, to),
            MigrationOp::RemoveInput { name } => {
                move_inputs(doc, scope, id, &|p| {
                    (p.base() != name.as_str()).then(|| p.clone())
                });
            }
            MigrationOp::AddInput { name, value } => {
                if let Some(node) = doc.node_mut(scope, id) {
                    node.inputs
                        .entry(name.clone())
                        .or_insert_with(|| Input::Const {
                            value: value.clone(),
                        });
                }
            }
            MigrationOp::MapValue { input, map } => {
                let inputs = doc.node_mut(scope, id).map(|n| n.inputs.iter_mut());
                for (port, stored) in inputs.into_iter().flatten() {
                    if port.base() == input.as_str()
                        && let Input::Const { value } = stored
                        && let Some(new) = map.get(&value_key(value))
                    {
                        *value = new.clone();
                    }
                }
            }
            MigrationOp::Retype { .. } => {}
        }
    }
    if let Some(node) = doc.node_mut(scope, id) {
        node.ty = retyped.unwrap_or(new_ref);
    }
    Ok(before)
}

/// Gives every input of a node the name `moved` returns, with its value or wire, its reroutes, the height of
/// its row and the recipe fields bound to it; `None` drops it. An input that keeps its name wins over one that
/// moves there; the names that lost their value that way are returned.
pub(crate) fn move_inputs(
    doc: &mut GraphDoc,
    scope: &Scope,
    id: &NodeId,
    moved: &dyn Fn(&PortName) -> Option<PortName>,
) -> Vec<PortName> {
    let mut lost = Vec::new();
    if let Some(node) = doc.node_mut(scope, id) {
        crate::unknown::move_inputs(node, moved);
        let (kept, moving): (BTreeMap<_, _>, BTreeMap<_, _>) = std::mem::take(&mut node.inputs)
            .into_iter()
            .partition(|(k, _)| moved(k).as_ref() == Some(k));
        node.inputs = kept;
        for (old, input) in moving {
            match moved(&old) {
                Some(new) if node.inputs.contains_key(&new) => lost.push(old),
                Some(new) => {
                    node.inputs.insert(new, input);
                }
                None => {}
            }
        }
    }
    if let Some(layout) = doc.layout.0.get_mut(&scope.layout_key()) {
        if let Some(l) = layout.nodes.get_mut(id) {
            let (kept, moving): (BTreeMap<_, _>, BTreeMap<_, _>) = std::mem::take(&mut l.rows)
                .into_iter()
                .partition(|(k, _)| moved(k).as_ref() == Some(k));
            l.rows = kept;
            for (old, height) in moving {
                if let Some(new) = moved(&old) {
                    l.rows.entry(new).or_insert(height);
                }
            }
        }
        layout.routes = std::mem::take(&mut layout.routes)
            .into_iter()
            .filter_map(|(key, via)| match key.parse::<InPortRef>() {
                Ok(to) if to.node == *id => {
                    let port = moved(&to.port).filter(|_| !lost.contains(&to.port))?;
                    Some((InPortRef { port, ..to }.to_string(), via))
                }
                _ => Some((key, via)),
            })
            .collect();
    }
    if scope.is_root() {
        for field in &mut doc.interface.inputs {
            let mut seen = BTreeSet::new();
            field.bind = std::mem::take(&mut field.bind)
                .into_iter()
                .filter_map(|b| match &b.node == id {
                    true => Some(InPortRef {
                        port: moved(&b.port)?,
                        ..b
                    }),
                    false => Some(b),
                })
                .filter(|b| seen.insert(b.to_string()))
                .collect();
        }
    }
    lost
}

fn rename_input(
    doc: &mut GraphDoc,
    scope: &Scope,
    id: &NodeId,
    from: &PortName,
    to: &PortName,
) -> Vec<PortName> {
    move_inputs(doc, scope, id, &|p| {
        Some(match p.base() == from.as_str() {
            true => p.with_base(to),
            false => p.clone(),
        })
    })
}

/// Every installed version of a node or subgraph node.
fn installed(specs: &dyn SpecSource, plugin: &PluginName, name: &str) -> Vec<NodeVersion> {
    let nodes = specs.versions(plugin, name).into_iter().map(|s| s.version);
    let graphs = specs.subgraph_versions(plugin, name);
    nodes.chain(graphs.into_iter().map(|s| s.version)).collect()
}

/// The type `ty` is called now when its node has another id since (`aliases`): the installed minor of its
/// major, or its own version while only a newer major is there. Any other type stays as it is.
pub fn current_type(specs: &dyn SpecSource, ty: &NodeTypeRef) -> NodeTypeRef {
    let NodeTypeRef::Plugin {
        plugin,
        version,
        name,
    } = ty
    else {
        return ty.clone();
    };
    if !installed(specs, plugin, name).is_empty() {
        return ty.clone();
    }
    let Some(now) = specs.renamed(plugin, name) else {
        return ty.clone();
    };
    let versions = installed(specs, plugin, &now);
    if versions.iter().all(|v| v.major < version.major) {
        return ty.clone();
    }
    let same = versions
        .into_iter()
        .filter(|v| v.major == version.major && v.minor >= version.minor);
    NodeTypeRef::Plugin {
        plugin: plugin.clone(),
        version: same.max().unwrap_or(*version),
        name: now,
    }
}

/// The input `to` names, under its current name (a root node of the document).
pub fn current_input(doc: &GraphDoc, specs: &dyn SpecSource, to: &InPortRef) -> InPortRef {
    let typer = Typer::new(doc, specs, &NoModels);
    let port = typer
        .node_spec(&Scope::Root, &to.node)
        .ok()
        .and_then(|(_, spec)| spec.renamed_input(&to.port));
    InPortRef {
        node: to.node.clone(),
        port: port.unwrap_or_else(|| to.port.clone()),
    }
}

/// The next thing to do to one node.
enum Step {
    /// Run the migrations up to this newer major.
    Upgrade(PluginName, Arc<NodeSpec>),
    /// The node has another id now.
    Retype(NodeTypeRef),
    Names {
        /// The installed type that has these names (`None` for a call of the document's own subgraph).
        ty: Option<NodeTypeRef>,
        inputs: Vec<(PortName, PortName)>,
        outputs: Vec<(PortName, PortName)>,
        choices: Vec<(PortName, Value, Value)>,
    },
}

/// The port names of one scope that something other than a spec uses, per node.
#[derive(Default)]
struct UsedNames {
    inputs: BTreeMap<NodeId, BTreeSet<PortName>>,
    outputs: BTreeMap<NodeId, BTreeSet<PortName>>,
}

impl UsedNames {
    fn of(doc: &GraphDoc, scope: &Scope) -> Self {
        let mut used = Self::default();
        let input = |used: &mut Self, node: &NodeId, port: &PortName| {
            let base = PortName::new(port.base());
            used.inputs.entry(node.clone()).or_default().insert(base);
        };
        let mut sources: Vec<&OutPortRef> = Vec::new();
        for (id, node) in doc.scope_nodes(scope).into_iter().flat_map(|n| n.iter()) {
            for (port, value) in &node.inputs {
                input(&mut used, id, port);
                if let Input::Link { from } = value {
                    sources.push(from);
                }
            }
        }
        if let Some(layout) = doc.scope_layout(scope) {
            for (id, l) in &layout.nodes {
                l.rows.keys().for_each(|port| input(&mut used, id, port));
            }
            for to in layout.routes.keys().filter_map(|k| k.parse().ok()) {
                let to: InPortRef = to;
                input(&mut used, &to.node, &to.port);
            }
        }
        match scope {
            Scope::Root => {
                let binds = doc.interface.inputs.iter().flat_map(|i| &i.bind);
                binds.for_each(|b| input(&mut used, &b.node, &b.port));
                sources.extend(doc.interface.outputs.iter().map(|o| &o.from));
            }
            Scope::Subgraph(id) => {
                let outputs = doc.subgraphs.get(id).map(|s| s.outputs.iter());
                sources.extend(
                    outputs
                        .into_iter()
                        .flatten()
                        .filter_map(|o| o.from.as_ref()),
                );
            }
        }
        for from in sources {
            let ports = used.outputs.entry(from.node.clone()).or_default();
            ports.insert(from.port.clone());
        }
        used
    }
}

fn next_step(
    specs: &dyn SpecSource,
    typer: &Typer<'_>,
    node: &crate::Node,
    inputs: Option<&BTreeSet<PortName>>,
    outputs: Option<&BTreeSet<PortName>>,
) -> Option<Step> {
    let Some(spec) = typer.declared_spec(node) else {
        let now = current_type(specs, &node.ty);
        if now != node.ty {
            return Some(Step::Retype(now));
        }
        let NodeTypeRef::Plugin {
            plugin,
            version,
            name,
        } = &node.ty
        else {
            return None;
        };
        let newer = installed(specs, plugin, name).into_iter();
        let newest = NodeTypeRef::Plugin {
            plugin: plugin.clone(),
            version: newer.filter(|v| v.major > version.major).max()?,
            name: name.clone(),
        };
        return Some(Step::Upgrade(plugin.clone(), typer.spec(&newest)?));
    };
    let renamed = |used: Option<&BTreeSet<PortName>>,
                   now: &dyn Fn(&PortName) -> Option<PortName>|
     -> Vec<(PortName, PortName)> {
        let used = used.into_iter().flatten();
        used.filter_map(|p| Some((p.clone(), now(p)?))).collect()
    };
    let inputs = renamed(inputs, &|p| spec.renamed_input(p));
    let outputs = renamed(outputs, &|p| spec.renamed_output(p));
    let choices: Vec<_> = node
        .inputs
        .iter()
        .filter_map(|(port, input)| match input {
            Input::Const { value } => {
                let now = spec.input_port(port)?.constraints.current_choice(value)?;
                Some((port.clone(), value.clone(), now))
            }
            Input::Link { .. } => None,
        })
        .collect();
    if inputs.is_empty() && outputs.is_empty() && choices.is_empty() {
        return None;
    }
    let ty = match &node.ty {
        NodeTypeRef::Plugin { plugin, .. } => Some(spec_ref(plugin, &spec)),
        NodeTypeRef::Subgraph(_) => None,
    };
    Some(Step::Names {
        ty,
        inputs,
        outputs,
        choices,
    })
}

/// What became of the nodes so far: the type each had, and the changes.
type Log = BTreeMap<(Scope, NodeId), (NodeTypeRef, Vec<String>)>;

/// Does one step and says what changed; `None` when the node stayed as it was.
fn take_step(doc: &mut GraphDoc, scope: &Scope, id: &NodeId, step: Step) -> Option<Vec<String>> {
    let mut changes = Vec::new();
    match step {
        Step::Upgrade(plugin, spec) => {
            upgrade_node(doc, scope, id, &plugin, &spec).ok()?;
        }
        Step::Retype(ty) => doc.node_mut(scope, id)?.ty = ty,
        Step::Names {
            ty,
            inputs,
            outputs,
            choices,
        } => {
            for (port, old, new) in choices {
                changes.push(format!("{port}: {old} is now {new}"));
                let stored = &mut doc.node_mut(scope, id)?.inputs;
                stored.insert(port, Input::Const { value: new });
            }
            for (from, to) in inputs {
                for port in rename_input(doc, scope, id, &from, &to) {
                    let now = port.with_base(&to);
                    changes.push(format!("{port} was left out, because {now} is set too"));
                }
                changes.push(format!("{from} is now {to}"));
            }
            for (from, to) in outputs {
                rename_output(doc, scope, id, &from, &to);
                changes.push(format!("output {from} is now {to}"));
            }
            if let Some(ty) = ty {
                doc.node_mut(scope, id)?.ty = ty;
            }
        }
    }
    Some(changes)
}

/// Takes steps until none is left, for every node or the one named by `only`.
fn settle(
    doc: &mut GraphDoc,
    specs: &dyn SpecSource,
    only: Option<(&Scope, &NodeId)>,
    log: &mut Log,
) {
    for _ in 0..MAX_ROUNDS {
        let mut todo = Vec::new();
        {
            let typer = Typer::new(doc, specs, &NoModels);
            for scope in doc.scopes().filter(|s| only.is_none_or(|(o, _)| o == s)) {
                let used = UsedNames::of(doc, &scope);
                for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
                    let (ins, outs) = (used.inputs.get(id), used.outputs.get(id));
                    if only.is_none_or(|(_, o)| o == id)
                        && let Some(step) = next_step(specs, &typer, node, ins, outs)
                    {
                        todo.push((scope.clone(), id.clone(), node.ty.clone(), step));
                    }
                }
            }
        }
        let mut changed = false;
        for (scope, id, before, step) in todo {
            if let Some(changes) = take_step(doc, &scope, &id, step) {
                let entry = log.entry((scope, id)).or_insert((before, Vec::new()));
                entry.1.extend(changes);
                changed = true;
            }
        }
        if !changed {
            return;
        }
    }
}

/// Gives one node the current names of its type (after its version changed).
pub(crate) fn settle_node(doc: &mut GraphDoc, specs: &dyn SpecSource, scope: &Scope, id: &NodeId) {
    settle(doc, specs, Some((scope, id)), &mut Log::new());
}

/// Brings every node up to date: runs the migrations of a node whose type has no installed spec of its major
/// but a newer major, and rewrites old names (node ids, ports, choices, with the links, recipe fields, reroutes
/// and rows that use them) to the current ones. Returns each node rewritten.
pub fn migrate_document(doc: &mut GraphDoc, specs: &dyn SpecSource) -> Vec<Migrated> {
    migrate(doc, specs, false)
}

/// [`migrate_document`] for the document a plugin's subgraph node runs: the names and the meaning of its recipe fields
/// are those of the node's inputs, which workflows use.
pub fn migrate_node_document(doc: &mut GraphDoc, specs: &dyn SpecSource) -> Vec<Migrated> {
    migrate(doc, specs, true)
}

fn migrate(doc: &mut GraphDoc, specs: &dyn SpecSource, of_node: bool) -> Vec<Migrated> {
    let mut log = Log::new();
    settle(doc, specs, None, &mut log);
    text_encoder_families(doc, specs, &mut log);
    let mut raised = BTreeMap::<_, Vec<PortName>>::new();
    for c in crate::cfg_scale::raise(doc, specs, of_node) {
        let at = (c.scope, c.node);
        raised.entry(at.clone()).or_default().extend(c.raised);
        log.entry(at).or_insert((c.from, Vec::new())).1.push(c.note);
    }
    log.into_iter()
        .filter_map(|((scope, node), (from, changes))| {
            let to = doc.node(&scope, &node)?.ty.clone();
            let raised = raised.remove(&(scope.clone(), node.clone()));
            Some(Migrated {
                scope,
                node,
                from,
                to,
                changes,
                raised: raised.unwrap_or_default(),
            })
        })
        .collect()
}

/// Text encoder loaders whose `family` had a default before `auto` was it, at node version 1.0.
const FAMILY_DEFAULTS: &[(&str, &str)] = &[
    ("LoadTextEncoder", "anima"),
    ("LoadWanTextEncoder", "wan21"),
];

/// A text encoder loader saved before `auto` was the default of `family`, without a stored family, gets the default of
/// its time, so it loads what it loaded. That default was `krea2` in 0.1.0-alpha.3, at the same node version, and a
/// document does not say which app saved it: a loader whose wires do not take the later default, while exactly one
/// other family fits them all, gets that family. The type check refuses such a document otherwise.
fn text_encoder_families(doc: &mut GraphDoc, specs: &dyn SpecSource, log: &mut Log) {
    let family = PortName::new("family");
    let mut loaders = Vec::new();
    let mut old = Vec::new();
    for scope in doc.scopes() {
        for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            let NodeTypeRef::Plugin {
                plugin,
                name,
                version,
            } = &node.ty
            else {
                continue;
            };
            let default = FAMILY_DEFAULTS.iter().find(|(n, _)| n == name);
            let Some((_, default)) = default.filter(|_| plugin.as_str() == "graft.core") else {
                continue;
            };
            let now = specs.versions(plugin, name).into_iter().next_back();
            let Some(now) =
                now.filter(|s| (version.major, version.minor) == (1, 0) && s.version > *version)
            else {
                continue;
            };
            let unset = !node.inputs.contains_key(&family);
            old.push((
                scope.clone(),
                id.clone(),
                spec_ref(plugin, &now),
                unset.then_some(*default),
            ));
            let bound = InPortRef {
                node: id.clone(),
                port: family.clone(),
            };
            let field =
                scope.is_root() && doc.interface.inputs.iter().any(|i| i.bind.contains(&bound));
            if unset && !field {
                loaders.push((scope.clone(), id.clone()));
            }
        }
    }
    for (scope, id, ty, default) in old {
        let Some(node) = doc.node_mut(&scope, &id) else {
            continue;
        };
        node.ty = ty; // so an `auto` chosen from now on stays one
        if let Some(default) = default {
            let value = json!(default);
            node.inputs.insert(family.clone(), Input::Const { value });
        }
    }
    for (scope, id) in loaders {
        let refused = refused_links(doc, specs, &scope);
        if refused.is_empty() {
            continue;
        }
        let choices = Typer::new(doc, specs, &NoModels)
            .node_spec(&scope, &id)
            .ok()
            .and_then(|(_, s)| Some(s.input_port(&family)?.constraints.choices.clone()))
            .unwrap_or_default();
        let fits: Vec<String> = choices
            .into_iter()
            .filter(|choice| choice != BindRule::AUTO)
            .filter(|choice| {
                let mut tried = doc.clone();
                let value = json!(choice);
                if let Some(n) = tried.node_mut(&scope, &id) {
                    n.inputs.insert(family.clone(), Input::Const { value });
                }
                let left = refused_links(&tried, specs, &scope);
                left.len() < refused.len() && left.is_subset(&refused)
            })
            .collect();
        if let ([choice], Some(node)) = (fits.as_slice(), doc.node_mut(&scope, &id)) {
            let value = json!(choice);
            node.inputs.insert(family.clone(), Input::Const { value });
            let ty = node.ty.clone();
            let why =
                format!("family was not saved and is {choice} now, the only one its wires take");
            let entry = log.entry((scope, id)).or_insert((ty, Vec::new()));
            entry.1.push(why);
        }
    }
}

/// The links of a scope (destinations) whose value does not fit where it goes.
fn refused_links(doc: &GraphDoc, specs: &dyn SpecSource, scope: &Scope) -> BTreeSet<String> {
    let typer = Typer::new(doc, specs, &NoModels);
    let outputs = match scope {
        Scope::Subgraph(id) => doc.subgraphs.get(id).map(|s| s.outputs.as_slice()),
        Scope::Root => None,
    };
    let given = outputs.into_iter().flatten().filter_map(|o| {
        let to = InPortRef {
            node: NodeId::new(NodeId::SUBGRAPH_OUTPUTS),
            port: o.name.clone(),
        };
        Some((to, o.from.as_ref()?))
    });
    doc.links(scope)
        .chain(given)
        .filter(|(to, from)| matches!(typer.can_connect(scope, from, to), Ok(Connectable::No(_))))
        .map(|(to, _)| to.to_string())
        .collect()
}

/// The metadata key interim app builds kept node locks in: `{"<scope>": ["n_a", …]}`.
pub const LEGACY_LOCKS_KEY: &str = "locked_nodes";

/// Moves locks an interim build stored in `meta.locked_nodes` into `NodeLayout.locked` (a node
/// without a layout gets one at the origin). Unknown scopes and nodes are dropped. Returns whether the
/// document changed.
pub(crate) fn migrate_layout(doc: &mut GraphDoc) -> bool {
    let Some(legacy) = doc.meta.extra.remove(LEGACY_LOCKS_KEY) else {
        return false;
    };
    let Value::Object(scopes) = legacy else {
        return true;
    };
    for (key, ids) in scopes {
        let scope: Scope = key.parse().unwrap_or(Scope::Root);
        let ids: Vec<NodeId> = ids
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(NodeId::new)
            .collect();
        let present: Vec<NodeId> = ids
            .into_iter()
            .filter(|id| doc.node(&scope, id).is_some())
            .collect();
        for id in present {
            doc.scope_layout_mut(&scope)
                .nodes
                .entry(id)
                .or_default()
                .locked = true;
        }
    }
    true
}

/// Every reference to `node:from` in the scope (links, subgraph outputs, interface outputs) now
/// names `node:to`.
pub(crate) fn rename_output(
    doc: &mut GraphDoc,
    scope: &Scope,
    id: &NodeId,
    from: &PortName,
    to: &PortName,
) {
    let fix = |r: &mut OutPortRef| {
        if &r.node == id && &r.port == from {
            r.port = to.clone();
        }
    };
    if let Some(nodes) = doc.scope_nodes_mut(scope) {
        for_each_node_mut(nodes, |_, n| {
            n.inputs.values_mut().for_each(|i| {
                if let Input::Link { from } = i {
                    fix(from);
                }
            });
        });
    }
    match scope {
        Scope::Root => doc
            .interface
            .outputs
            .iter_mut()
            .for_each(|o| fix(&mut o.from)),
        Scope::Subgraph(sg) => {
            if let Some(sg) = doc.subgraphs.get_mut(sg) {
                sg.outputs
                    .iter_mut()
                    .filter_map(|o| o.from.as_mut())
                    .for_each(fix);
            }
        }
    }
}

#[cfg(test)]
#[path = "migrate_tests.rs"]
mod tests;

/// A `Value` as the key `map_value` looks up (strings as is, other JSON as its text).
pub(crate) fn value_key(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_owned)
}
