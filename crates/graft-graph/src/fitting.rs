//! The Sampler settings that fit a model (#171). Each architecture says in its manifest what a Sampler fed by one of
//! its models samples with (`ArchSpec::sampling`), with the variants one family has (Z-Image Turbo and Base). When a
//! gesture of the app wires a model into a Sampler, the Sampler's steps, CFG, sampler and scheduler that are unset,
//! or still hold what fitted the model wired before, take the values of the new one, in the same undo step. A value
//! typed by hand or a linked input is never touched. The model is found through LoRA and patch nodes (their `model`
//! input) and named wires (Set and Get).
//!
//! The manifest defaults of the Sampler stay what they were: an unset input is not stored in a workflow, so a
//! workflow of 0.1.0 opens and runs with the values it had.

use crate::named::{self, NamedKind, ScopeWires};
use crate::typer::Typer;
use crate::*;
use graft_types::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// The node types whose settings fit the model wired into them (TiledUpscale keeps its own values on purpose).
const SAMPLERS: [&str; 2] = ["Sampler", "SamplerAdvanced"];
const CORE: &str = "graft.core";
/// The input that carries the model, on a Sampler and on the LoRA and patch nodes before it.
const MODEL: &str = "model";
/// The loader's input that names the variant; `auto` reads it from the file name.
const VARIANT: &str = "variant";
const AUTO: &str = "auto";
/// The inputs that are fitted, in this order.
pub const FITTED: [&str; 4] = ["steps", "cfg", "sampler", "scheduler"];

/// Steps, CFG, sampler and scheduler.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SamplingValues {
    pub steps: u32,
    pub cfg: f64,
    pub sampler: String,
    pub scheduler: String,
}

impl SamplingValues {
    fn of(s: &ArchSampling) -> Self {
        Self {
            steps: s.steps,
            cfg: s.cfg,
            sampler: s.sampler.clone(),
            scheduler: s.scheduler.clone(),
        }
    }

    fn of_variant(v: &SamplingVariant) -> Self {
        Self {
            steps: v.steps,
            cfg: v.cfg,
            sampler: v.sampler.clone(),
            scheduler: v.scheduler.clone(),
        }
    }

    /// The value of one of [`FITTED`].
    pub fn value(&self, port: &str) -> Value {
        match port {
            "steps" => json!(self.steps),
            "cfg" => json!(self.cfg),
            "sampler" => json!(self.sampler),
            _ => json!(self.scheduler),
        }
    }
}

/// The settings that fit the model wired into one Sampler (`Applied::fitting`, MCP `edit_graph`'s `fitting`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Fitting {
    pub scope: Scope,
    /// The Sampler.
    pub node: NodeId,
    /// The model's architecture (`zimage`).
    pub arch: ArchId,
    /// The variant the values are of (`turbo`), when the family has variants and one of them was found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(flatten)]
    pub values: SamplingValues,
    /// The `set_input` edits that give the Sampler these values: for its inputs that are unset or hold what fitted the
    /// model wired before (the menu's "Use the model's settings": every input that is not linked). Empty when it has them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ops: Vec<EditOp>,
}

/// The values for the model at `from` (a model output): its architecture's, or those of its variant.
struct Fit {
    arch: ArchId,
    variant: Option<String>,
    values: SamplingValues,
}

pub(crate) fn is_sampler(ty: &NodeTypeRef) -> bool {
    matches!(ty, NodeTypeRef::Plugin { plugin, name, .. } if plugin.as_str() == CORE && SAMPLERS.contains(&name.as_str()))
}

/// The settings that fit the model wired into a Sampler, with the edits that give it all of them (the node menu's
/// "Use the model's settings", also over values typed by hand). `None`: no Sampler, no model wired, or a family
/// that says nothing.
pub fn model_settings(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
    scope: &Scope,
    node: &NodeId,
) -> Option<Fitting> {
    let typer = Typer::new(doc, specs, models);
    fitting(&typer, scope, node, None, true)
}

/// For each Sampler that one of `links` (added from `before` to `after`) now feeds a model: the settings that fit it,
/// with the edits for its inputs that are unset or still hold what fitted the model wired before.
pub(crate) fn fittings(
    before: &GraphDoc,
    after: &GraphDoc,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
    links: &[(Scope, InPortRef, OutPortRef)],
) -> Vec<Fitting> {
    let now = Typer::new(after, specs, models);
    let mut samplers = BTreeSet::new();
    for (scope, to, from) in links {
        if is_model(now.output_type(scope, from).as_ref()) {
            reached(after, scope, to, &mut samplers);
        }
    }
    if samplers.is_empty() {
        return Vec::new();
    }
    let was = Typer::new(before, specs, models);
    samplers
        .into_iter()
        .filter_map(|(scope, id)| {
            let old = model_link(before, &scope, &id).and_then(|from| fit_of(&was, &scope, &from));
            fitting(&now, &scope, &id, Some(old), false)
        })
        .collect()
}

/// `old`: what fitted the model wired before (`Some(None)`: none did); `None` with `all`: every input not linked.
fn fitting(
    typer: &Typer,
    scope: &Scope,
    id: &NodeId,
    old: Option<Option<Fit>>,
    all: bool,
) -> Option<Fitting> {
    let node = typer.doc.node(scope, id)?;
    if !is_sampler(&node.ty) {
        return None;
    }
    let spec = typer.instance_spec(node)?;
    let fit = fit_of(typer, scope, &model_link(typer.doc, scope, id)?)?;
    let old = old.flatten();
    let mut ops = Vec::new();
    for port in FITTED {
        let Some(p) = spec.inputs.iter().find(|p| p.name.as_str() == port) else {
            continue;
        };
        let target = fit.values.value(port);
        let free = match node.inputs.get(&p.name) {
            None => true,
            Some(Input::Const { value }) if value.is_null() => true,
            Some(Input::Const { value }) => {
                all || old
                    .as_ref()
                    .is_some_and(|o| same(value, &o.values.value(port)))
            }
            Some(Input::Link { .. }) => false,
        };
        let now = match node.inputs.get(&p.name) {
            Some(Input::Const { value }) if !value.is_null() => Some(value),
            _ => p.default.as_ref(),
        };
        if !free
            || now.is_some_and(|v| same(v, &target))
            || check_const(p.ty.concrete(), p, &target).is_err()
        {
            continue;
        }
        ops.push(EditOp::SetInput {
            scope: scope.clone(),
            to: InPortRef {
                node: id.clone(),
                port: p.name.clone(),
            },
            value: target,
        });
    }
    Some(Fitting {
        scope: scope.clone(),
        node: id.clone(),
        arch: fit.arch,
        variant: fit.variant,
        values: fit.values,
        ops,
    })
}

fn model_link(doc: &GraphDoc, scope: &Scope, id: &NodeId) -> Option<OutPortRef> {
    match doc.node(scope, id)?.inputs.get(&PortName::new(MODEL))? {
        Input::Link { from } => Some(from.clone()),
        Input::Const { .. } => None,
    }
}

fn is_model(ty: Option<&Type>) -> bool {
    matches!(ty, Some(Type::Model(_)))
}

/// Numbers by value (`6` is `6.0`), the rest as written.
fn same(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => (x - y).abs() < 1e-9,
        _ => a == b,
    }
}

/// The Samplers whose model the link into `to` brings: `to` itself, or what the LoRA, patch or Set node it goes into feeds.
fn reached(doc: &GraphDoc, scope: &Scope, to: &InPortRef, out: &mut BTreeSet<(Scope, NodeId)>) {
    let Some(nodes) = doc.scope_nodes(scope) else {
        return;
    };
    let set = |n: &Node| named::kind(&n.ty) == Some(NamedKind::Set);
    let carries = |n: &Node, port: &PortName| {
        port.as_str() == MODEL || (set(n) && port.as_str() == named::VALUE)
    };
    if !nodes.get(&to.node).is_some_and(|n| carries(n, &to.port)) {
        return;
    }
    let wires = ScopeWires::of(nodes);
    let mut seen = BTreeSet::new();
    let mut queue = vec![to.node.clone()];
    while let Some(id) = queue.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let Some(node) = nodes.get(&id) else { continue };
        if is_sampler(&node.ty) {
            out.insert((scope.clone(), id));
            continue;
        }
        if set(node) {
            let name = named::name_of(node).unwrap_or_default();
            queue.extend(wires.gets_of(&name).cloned());
        }
        for (cid, child) in nodes.iter() {
            let fed = child.inputs.iter().any(|(port, input)| {
                matches!(input, Input::Link { from } if from.node == id) && carries(child, port)
            });
            if fed {
                queue.push(cid.clone());
            }
        }
    }
}

/// The values for the model at `from`: its architecture's (from its type), or those of the variant the loader at the
/// start of the chain is set to or whose file name says it.
fn fit_of(typer: &Typer, scope: &Scope, from: &OutPortRef) -> Option<Fit> {
    let Some(Type::Model(arch)) = typer.output_type(scope, from) else {
        return None;
    };
    let block = typer.specs().sampling(&arch)?;
    let loader = loader_of(typer, scope, from);
    let variant = loader.and_then(|n| variant_of(typer, n, &block));
    let values = variant.map_or_else(|| SamplingValues::of(&block), SamplingValues::of_variant);
    Some(Fit {
        arch,
        variant: variant.map(|v| v.name.clone()),
        values,
    })
}

/// The node at the start of the model chain that ends at `from`: back through every `model` input and named wire.
fn loader_of<'d>(typer: &Typer<'d>, scope: &Scope, from: &OutPortRef) -> Option<&'d Node> {
    let doc = typer.doc;
    let wires = ScopeWires::of(doc.scope_nodes(scope)?);
    let mut at = from.node.clone();
    // A chain longer than this is a cycle the typer refuses anyway.
    for _ in 0..64 {
        let node = doc.node(scope, &at)?;
        let back = if named::kind(&node.ty) == Some(NamedKind::Get) {
            doc.node(scope, wires.set_of(&at)?)?
                .inputs
                .get(&PortName::new(named::VALUE))
        } else {
            node.inputs.get(&PortName::new(MODEL))
        };
        match back {
            Some(Input::Link { from }) if is_model(typer.output_type(scope, from).as_ref()) => {
                at = from.node.clone()
            }
            _ => return Some(node),
        }
    }
    None
}

/// The variant a loader gives: the one its `variant` input names, else (`auto`) the first whose words or pattern its
/// file name has. A named variant the list does not have (or none found) is the family's main values.
fn variant_of<'b>(
    typer: &Typer,
    loader: &Node,
    block: &'b ArchSampling,
) -> Option<&'b SamplingVariant> {
    if block.variants.is_empty() {
        return None;
    }
    let spec = typer.instance_spec(loader)?;
    let port = PortName::new(VARIANT);
    let chosen = match loader.inputs.get(&port) {
        Some(Input::Const { value }) if !value.is_null() => value.as_str().map(str::to_owned),
        _ => spec
            .input_port(&port)
            .and_then(|p| p.default.as_ref()?.as_str().map(str::to_owned)),
    };
    if let Some(name) = chosen.filter(|c| c != AUTO) {
        return block.variants.iter().find(|v| v.name == name);
    }
    let file = spec
        .inputs
        .iter()
        .find_map(|p| match loader.inputs.get(&p.name)? {
            Input::Const { value } => serde_json::from_value::<ModelRef>(value.clone()).ok(),
            Input::Link { .. } => None,
        })?;
    variant_by_name(block, &file.name)
}

/// The first variant whose words or pattern the file name has (lower case, `-` read as `_`, without the extension).
pub fn variant_by_name<'b>(block: &'b ArchSampling, name: &str) -> Option<&'b SamplingVariant> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem = base.rsplit_once('.').map_or(base, |(s, _)| s);
    let stem = stem.to_lowercase().replace('-', "_");
    block.variants.iter().find(|v| {
        let words = v.words.iter().any(|w| {
            let mut all = w.split_whitespace().peekable();
            all.peek().is_some() && all.all(|part| stem.contains(&part.to_lowercase()))
        });
        words
            || v.pattern
                .as_deref()
                .and_then(|p| regex::Regex::new(p).ok())
                .is_some_and(|re| re.is_match(&stem))
    })
}
