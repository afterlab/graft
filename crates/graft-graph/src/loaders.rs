//! Which node loads a model file, and which model family a text encoder is for.
//!
//! A loader says in its manifest what its model input takes (the picker's `arch` or `archs`), so both answers come from
//! the installed nodes, a plugin's included.

use crate::named::{self, NamedKind};
use crate::typer::Typer;
use crate::{EditOp, GraphDoc, Input, ModelTypes, Node, Scope, SpecSource, Transaction};
use graft_types::*;
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, VecDeque},
    sync::Arc,
};

/// The node that loads a file which the node it was given to does not.
#[derive(Clone, Debug)]
pub struct OtherLoader {
    pub ty: NodeTypeRef,
    /// "Load FLUX.2 model"
    pub title: String,
    /// "flux2-dev.safetensors is not for Load FLUX.1 model: Load FLUX.2 model loads it"
    pub message: String,
}

impl OtherLoader {
    /// The one-click fix: the other node in the place of `id`.
    pub fn fix(&self, scope: &Scope, id: &NodeId) -> Transaction {
        Transaction {
            label: Some(format!("Replace with {}", self.title)),
            ops: vec![EditOp::ReplaceNode {
                scope: scope.clone(),
                id: id.clone(),
                ty: self.ty.clone(),
            }],
            coalesce: None,
        }
    }
}

/// The kind of files a model input takes, with the constant in it.
fn file_kind(port: &PortSpec) -> Option<&ModelKind> {
    match port.ty.concrete()? {
        Type::ModelFile(k) | Type::ModelDir(k) => Some(k),
        _ => None,
    }
}

fn gives_model(spec: &NodeSpec) -> bool {
    spec.outputs.iter().any(|o| is_model(&o.ty))
}

fn is_model(ty: &TypeExpr) -> bool {
    match ty {
        TypeExpr::Concrete(t) => matches!(t, Type::Model(_)),
        TypeExpr::ArchVar { ctor, .. } => *ctor == ArchCtor::Model,
        _ => false,
    }
}

/// The family of the text encoder a port takes, when it takes one family's only.
fn encoder_of(spec: &NodeSpec, ty: &TypeExpr) -> Option<ArchId> {
    match ty {
        TypeExpr::Concrete(Type::Clip(a)) => Some(a.clone()),
        TypeExpr::ArchVar {
            ctor: ArchCtor::Clip,
            var,
            bound,
        } => bound.clone().or_else(|| {
            let param = spec.type_params.iter().find(|p| p.name == *var)?;
            match &param.kind {
                TypeParamKind::Arch { bound } => bound.clone(),
                TypeParamKind::Type { .. } => None,
            }
        }),
        _ => None,
    }
}

/// What a model input takes whatever its other inputs hold.
fn declared(port: &PortSpec) -> Vec<ArchId> {
    let hint = port.widget.as_ref();
    hint.map(|w| w.model_archs(|_| None)).unwrap_or_default()
}

/// The newest node that loads the network in a file of `kind`; `fits` says whether the file is of an architecture. Of
/// several the one that needs the fewest files, then the shortest name ("Load Wan model" for a Wan 2.1 I2V file, which
/// Load Wan InfiniteTalk model takes too).
pub fn loader_of(
    specs: &dyn SpecSource,
    kind: &ModelKind,
    fits: &dyn Fn(&ArchId) -> Option<bool>,
) -> Option<(PluginName, Arc<NodeSpec>, PortName)> {
    let files = |s: &NodeSpec| s.inputs.iter().filter(|p| file_kind(p).is_some()).count();
    specs
        .loaders(kind)
        .into_iter()
        .filter(|(_, s)| s.deprecated.is_none() && gives_model(s))
        .filter_map(|(plugin, s)| {
            let takes = |p: &&PortSpec| {
                file_kind(p) == Some(kind) && declared(p).iter().any(|a| fits(a) == Some(true))
            };
            let port = s.inputs.iter().find(takes)?.name.clone();
            Some((plugin, s, port))
        })
        .min_by_key(|(_, s, _)| (files(s), s.title.len(), s.id.clone()))
}

/// When `port` of a loader holds a file of another family than it takes, and an installed node loads that one: that node.
/// Only for files whose architecture is known, and only for the network itself (an encoder or a VAE serves several families).
pub fn other_loader(
    specs: &dyn SpecSource,
    spec: &NodeSpec,
    port: &PortSpec,
    name: &str,
    fits: &dyn Fn(&ArchId) -> Option<bool>,
) -> Option<OtherLoader> {
    let kind = file_kind(port)?;
    let takes = declared(port);
    if takes.is_empty() || !gives_model(spec) || takes.iter().any(|a| fits(a) != Some(false)) {
        return None;
    }
    let (plugin, other, _) = loader_of(specs, kind, fits)?;
    Some(OtherLoader {
        ty: NodeTypeRef::Plugin {
            plugin,
            version: other.version,
            name: other.id.clone(),
        },
        title: other.title.clone(),
        message: format!("{name} is not for {}: {} loads it", spec.title, other.title),
    })
}

/// What an input of a node holds: `None` unset, null when a link feeds it.
pub type Held<'a> = &'a dyn Fn(&PortName) -> Option<Value>;

fn held(node: &Node) -> impl Fn(&PortName) -> Option<Value> {
    |port| match node.inputs.get(port)? {
        Input::Const { value } => Some(value.clone()),
        Input::Link { .. } => Some(Value::Null),
    }
}

/// The input that chooses a text encoder's family and its file input, when the family is left to Graft (`auto`).
fn auto_family<'s>(spec: &'s NodeSpec, held: Held) -> Option<(&'s PortSpec, &'s PortSpec)> {
    let (input, file) = spec.type_params.iter().find_map(|t| match &t.bind {
        Some(BindRule::FromInputOrModelFile { input, file }) => Some((input, file)),
        _ => None,
    })?;
    let (input, file) = (spec.input_port(input)?, spec.input_port(file)?);
    let follows = matches!(&file.widget, Some(WidgetHint::Model { arch_from: Some(f), .. }) if f.input == input.name);
    let value = held(&input.name).or_else(|| input.default.clone())?;
    (follows && value.as_str() == Some(BindRule::AUTO)).then_some((input, file))
}

/// The families the file of an `auto` text encoder serves, all of them while it has no file that says.
fn served(input: &PortSpec, file: &PortSpec, held: Held, models: &dyn ModelTypes) -> Vec<ArchId> {
    let Some(WidgetHint::Model {
        arch_from: Some(from),
        ..
    }) = &file.widget
    else {
        return Vec::new();
    };
    let model = held(&file.name).and_then(|v| serde_json::from_value::<ModelRef>(v).ok());
    let reads = |encoder: &ArchId| {
        model.as_ref().is_none_or(|m| {
            let known = models.fits(m, encoder);
            known.unwrap_or_else(|| m.arch.as_ref().is_none_or(|a| a == encoder))
        })
    };
    let choices = input.constraints.choices.iter();
    let all: Vec<&String> = choices.filter(|c| *c != BindRule::AUTO).collect();
    let fitting: Vec<&String> = all
        .iter()
        .copied()
        .filter(|c| from.archs.get(*c).is_none_or(reads))
        .collect();
    let of = if fitting.is_empty() { all } else { fitting };
    of.into_iter().map(ArchId::new).collect()
}

/// Whether a node is a text encoder whose family is left to Graft: the file's own architecture is not its family then.
pub fn is_auto_family(spec: &NodeSpec, held: Held) -> bool {
    auto_family(spec, held).is_some()
}

impl Typer<'_> {
    pub(crate) fn is_auto_family(&self, spec: &NodeSpec, node: &Node) -> bool {
        auto_family(spec, &held(node)).is_some()
    }

    pub(crate) fn family_unknown(&self, spec: &NodeSpec, node: &Node) -> Option<String> {
        family_unknown(spec, &held(node), self.models()).map(|(_, why)| why)
    }

    /// The family an `auto` text encoder stands for: the one its file serves; of several, the one of the models that what
    /// it encodes meets. `None` when neither says.
    pub(crate) fn encoder_family(
        &self,
        scope: &Scope,
        id: &NodeId,
        node: &Node,
        spec: &NodeSpec,
    ) -> Option<ArchId> {
        let held = held(node);
        let (input, file) = auto_family(spec, &held)?;
        let families = served(input, file, &held, self.models());
        if let [only] = families.as_slice() {
            return Some(only.clone());
        }
        let met = self.models_met(scope, id);
        let mut found = families
            .iter()
            .filter(|f| met.iter().any(|m| m.is_within(f)));
        let one = found.next()?;
        found.next().is_none().then(|| one.clone())
    }

    /// The architectures that something of `id` meets inside its scope: of the models wired to a node it reaches, and of
    /// the nodes that take the text encoder of one family only.
    fn models_met(&self, scope: &Scope, id: &NodeId) -> BTreeSet<ArchId> {
        let mut met = BTreeSet::new();
        let mut seen = BTreeSet::from([id.clone()]);
        let mut queue = VecDeque::from([id.clone()]);
        let Some(nodes) = self.doc.scope_nodes(scope) else {
            return met;
        };
        let wires = named::ScopeWires::of(nodes);
        while let Some(at) = queue.pop_front() {
            let linked = self.doc.consumers(scope, &at).into_iter();
            let gets = nodes.keys().filter(|id| wires.set_of(id) == Some(&at));
            for next in linked.map(|(to, _)| to.node).chain(gets.cloned()) {
                if !seen.insert(next.clone()) {
                    continue;
                }
                queue.push_back(next.clone());
                let Ok((node, spec)) = self.node_spec(scope, &next) else {
                    continue;
                };
                for (port, stored) in &node.inputs {
                    let Input::Link { from } = stored else {
                        continue;
                    };
                    let Some(p) = spec.input_port(port) else {
                        continue;
                    };
                    if is_model(&p.ty) {
                        met.extend(self.loaded_arch(scope, from));
                    } else if from.node == at {
                        met.extend(encoder_of(&spec, &p.ty));
                    }
                }
            }
        }
        met
    }

    /// The architecture of the loader at the top of a chain of model wires.
    fn loaded_arch(&self, scope: &Scope, from: &OutPortRef) -> Option<ArchId> {
        let wires = named::ScopeWires::of(self.doc.scope_nodes(scope)?);
        let mut from = from.clone();
        // A chain longer than this is a cycle, which the validator reports.
        for _ in 0..256 {
            let (node, spec) = self.node_spec(scope, &from.node).ok()?;
            let value = PortName::new(named::VALUE);
            let set = match named::kind(&node.ty) {
                Some(NamedKind::Get) => self.doc.node(scope, wires.set_of(&from.node)?),
                Some(NamedKind::Set) => Some(node),
                None => None,
            };
            if let Some(set) = set {
                let Some(Input::Link { from: up }) = set.inputs.get(&value) else {
                    return None;
                };
                from = up.clone();
                continue;
            }
            let up = node.inputs.iter().find_map(|(port, stored)| match stored {
                Input::Link { from } if spec.input_port(port).is_some_and(|p| is_model(&p.ty)) => {
                    Some(from.clone())
                }
                _ => None,
            });
            if let Some(up) = up {
                from = up;
                continue;
            }
            let out = spec.outputs.iter().find(|o| o.name == from.port)?;
            return match &out.ty {
                TypeExpr::Concrete(Type::Model(a)) => Some(a.clone()),
                TypeExpr::ArchVar { var, .. } => {
                    self.bound_archs(scope, &from.node, &spec, node).remove(var)
                }
                _ => None,
            };
        }
        None
    }
}

/// Writes the family of every `auto` text encoder that has one into the document, so a run and its cache see it.
pub fn settle_encoder_families(
    doc: &mut GraphDoc,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
) {
    let mut found = Vec::new();
    {
        let typer = Typer::new(doc, specs, models);
        for scope in doc.scopes() {
            for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
                let Some(spec) = typer.spec(&node.ty) else {
                    continue;
                };
                if let Some((input, _)) = auto_family(&spec, &held(node))
                    && let Some(family) = typer.encoder_family(&scope, id, node, &spec)
                {
                    found.push((scope.clone(), id.clone(), input.name.clone(), family));
                }
            }
        }
    }
    for (scope, id, port, family) in found {
        if let Some(node) = doc.node_mut(&scope, &id) {
            let value = json!(family);
            node.inputs.insert(port, Input::Const { value });
        }
    }
}

/// Why an `auto` text encoder has no family: "umt5-xxl.safetensors serves wan21 and wan22: set family".
pub fn family_unknown(
    spec: &NodeSpec,
    held: Held,
    models: &dyn ModelTypes,
) -> Option<(PortName, String)> {
    let (input, file) = auto_family(spec, held)?;
    let value = held(&file.name)?; // no file yet: that is the message then
    let name = value.get("name")?.as_str()?;
    let families = served(input, file, held, models);
    let names: Vec<&str> = families.iter().map(ArchId::as_str).collect();
    let label = input.label.as_deref().unwrap_or(input.name.as_str());
    let message = match names.as_slice() {
        [] | [_] => return None,
        [a, b] => {
            format!("{name} serves {a} and {b}, and no model is wired to tell which: set {label}")
        }
        _ => format!(
            "{name} does not say which family it is for, and no model is wired to tell: set {label} to one of {}",
            names.join(", ")
        ),
    };
    Some((input.name.clone(), message))
}

/// [`other_loader`] for the model a document holds.
pub fn other_loader_for(
    specs: &dyn SpecSource,
    spec: &NodeSpec,
    port: &PortSpec,
    model: &ModelRef,
    models: &dyn ModelTypes,
) -> Option<OtherLoader> {
    let name = model.name.rsplit('/').next().unwrap_or(&model.name);
    other_loader(specs, spec, port, name, &|a| models.fits(model, a))
}
