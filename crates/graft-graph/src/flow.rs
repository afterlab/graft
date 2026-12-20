//! Ports of the structured control-flow nodes (`graft.flow`: Map, Loop, If, Retry), derived from
//! their body subgraphs (`ports_from` in the spec; `docs/contracts/graph-format.md` §4). The UI typer
//! and the compiler both call [`flow_ports`], so a flow node shows the ports it is compiled with.

use crate::{InterfacePort, Subgraph, SubgraphOutput};
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The flow node kinds, by spec id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowKind {
    Map,
    Loop,
    If,
    Retry,
}

impl FlowKind {
    pub fn of(spec: &NodeSpec) -> Option<Self> {
        spec.ports_from.as_ref()?;
        Some(match spec.id.as_str() {
            "Map" => Self::Map,
            "Loop" => Self::Loop,
            "If" => Self::If,
            "Retry" => Self::Retry,
            _ => return None,
        })
    }
    /// The kind of a flow node by its type (`graft.flow`), without its spec.
    pub fn of_type(ty: &NodeTypeRef) -> Option<Self> {
        let NodeTypeRef::Plugin { plugin, name, .. } = ty else {
            return None;
        };
        if plugin.as_str() != "graft.flow" {
            return None;
        }
        Some(match name.as_str() {
            "Map" => Self::Map,
            "Loop" => Self::Loop,
            "If" => Self::If,
            "Retry" => Self::Retry,
            _ => return None,
        })
    }
    /// The inputs the node has itself: a body input of the same name does not become a port.
    pub fn own_inputs(self) -> &'static [&'static str] {
        match self {
            Self::Map => &["continue_on_error"],
            Self::Loop => &["count"],
            Self::If => &["cond"],
            Self::Retry => &["max_attempts", "seed", "attempt"],
        }
    }
    /// The outputs that are the node's own business: not the body's (`attempts`) or read by the node
    /// itself (`accept`).
    pub fn own_outputs(self) -> &'static [&'static str] {
        match self {
            Self::Retry => &["attempts", "accept"],
            _ => &[],
        }
    }
    /// Why a body socket must stay as it is, when the node cannot work without it.
    pub fn needs_socket(self, input: bool, name: &str) -> Option<&'static str> {
        match (self, input, name) {
            (Self::Retry, true, "attempt") => {
                Some("Retry hands the number of the attempt to this input")
            }
            (Self::Retry, true, "seed") => Some("Retry gives every attempt its own seed here"),
            (Self::Retry, false, "accept") => {
                Some("Retry reads this output to decide whether to try again")
            }
            _ => None,
        }
    }
    /// The props naming body subgraphs.
    pub fn body_props(self) -> &'static [&'static str] {
        match self {
            Self::If => &["then", "else"],
            _ => &["body"],
        }
    }
}

/// The body subgraph a flow node names in `prop`.
pub fn flow_body<'a>(
    props: &BTreeMap<String, Value>,
    prop: &str,
    subgraphs: &'a BTreeMap<SubgraphId, Subgraph>,
) -> Result<(SubgraphId, &'a Subgraph), String> {
    let id = props
        .get(prop)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("needs a subgraph in its `{prop}` prop"))?;
    let id = SubgraphId::new(id);
    let sg = subgraphs
        .get(&id)
        .ok_or_else(|| format!("its `{prop}` prop names {id}, which does not exist"))?;
    Ok((id, sg))
}

/// The `over` prop of a `Map` node: the body inputs mapped element-wise.
pub fn map_over(props: &BTreeMap<String, Value>) -> Vec<PortName> {
    props
        .get("over")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(PortName::new)
        .collect()
}

/// The per-instance spec of a flow node: its own ports (`count`, `cond`, `max_attempts`, `seed`,
/// `attempts`) plus the ports its body interface implies. Errors are one sentence for `flow.interface`.
pub fn flow_ports(
    spec: &NodeSpec,
    props: &BTreeMap<String, Value>,
    subgraphs: &BTreeMap<SubgraphId, Subgraph>,
) -> Result<NodeSpec, String> {
    let kind = FlowKind::of(spec).ok_or_else(|| format!("{} is not a known flow node", spec.id))?;
    let (_, body) = flow_body(props, kind.body_props()[0], subgraphs)?;
    let mut out = spec.clone();
    let own = |name: &str| spec.inputs.iter().any(|p| p.name.as_str() == name);
    match kind {
        FlowKind::Map => {
            let over = map_over(props);
            if over.is_empty() {
                return Err("a Map needs at least one body input in its `over` prop".into());
            }
            if let Some(p) = over
                .iter()
                .find(|p| !body.inputs.iter().any(|i| &i.name == *p))
            {
                return Err(format!(
                    "`over` names {p}, which is not an input of the body"
                ));
            }
            for i in &body.inputs {
                let ty = if over.contains(&i.name) {
                    list_of(&i.ty)
                } else {
                    i.ty.clone()
                };
                out.inputs.push(port(i, ty));
            }
            out.outputs
                .extend(body.outputs.iter().map(|o| out_port(o, list_of(&o.ty))));
        }
        FlowKind::Loop => {
            out.inputs.extend(
                body.inputs
                    .iter()
                    .filter(|i| !own(i.name.as_str()))
                    .map(|i| port(i, i.ty.clone())),
            );
            for o in &body.outputs {
                let ty = match o.name.as_str() {
                    n if n.starts_with("state_") => o.ty.clone(),
                    n if n.starts_with("collect_") => list_of(&o.ty),
                    n => {
                        return Err(format!(
                            "Loop body output {n} must be named state_* or collect_*"
                        ));
                    }
                };
                out.outputs.push(out_port(o, ty));
            }
        }
        FlowKind::If => {
            let (_, other) = flow_body(props, "else", subgraphs)?;
            let sig = |sg: &Subgraph| {
                let ins: Vec<_> = sg
                    .inputs
                    .iter()
                    .map(|i| (i.name.clone(), i.ty.to_string()))
                    .collect();
                let outs: Vec<_> = sg
                    .outputs
                    .iter()
                    .map(|o| (o.name.clone(), o.ty.to_string()))
                    .collect();
                (ins, outs)
            };
            if sig(body) != sig(other) {
                return Err(
                    "the `then` and `else` bodies must have the same inputs and outputs".into(),
                );
            }
            out.inputs.extend(
                body.inputs
                    .iter()
                    .filter(|i| !own(i.name.as_str()))
                    .map(|i| port(i, i.ty.clone())),
            );
            out.outputs
                .extend(body.outputs.iter().map(|o| out_port(o, o.ty.clone())));
        }
        FlowKind::Retry => {
            let has = |name: &str, ty: &str| {
                body.inputs
                    .iter()
                    .any(|i| i.name.as_str() == name && i.ty.to_string() == ty)
            };
            if !has("attempt", "Int") || !has("seed", "Seed") {
                return Err("a Retry body needs the inputs attempt: Int and seed: Seed".into());
            }
            if !body
                .outputs
                .iter()
                .any(|o| o.name.as_str() == "accept" && o.ty.to_string() == "Bool")
            {
                return Err("a Retry body needs the output accept: Bool".into());
            }
            let carried = |n: &str| !matches!(n, "attempt" | "seed") && !own(n);
            out.inputs.extend(
                body.inputs
                    .iter()
                    .filter(|i| carried(i.name.as_str()))
                    .map(|i| port(i, i.ty.clone())),
            );
            let own_outputs = std::mem::take(&mut out.outputs);
            out.outputs.extend(
                body.outputs
                    .iter()
                    .filter(|o| o.name.as_str() != "accept")
                    .map(|o| out_port(o, o.ty.clone())),
            );
            out.outputs.extend(own_outputs);
        }
    }
    Ok(out)
}

/// `List<…>` of a type expression.
pub(crate) fn list_of(ty: &TypeExpr) -> TypeExpr {
    match ty {
        TypeExpr::Concrete(t) => TypeExpr::Concrete(Type::List(Box::new(t.clone()))),
        e => TypeExpr::List(Box::new(e.clone())),
    }
}

/// A node input port from an interface port (its default makes it optional).
pub fn port(i: &InterfacePort, ty: TypeExpr) -> PortSpec {
    serde_json::from_value(
        json!({"name": i.name, "ty": ty, "label": i.label, "default": i.default,
        "optional": i.default.is_some(), "constraints": i.constraints, "widget": i.widget,
        "aliases": i.aliases}),
    )
    .expect("an interface port is always a valid port spec")
}

/// A node output port from a subgraph output.
pub fn out_port(o: &SubgraphOutput, ty: TypeExpr) -> OutPortSpec {
    OutPortSpec {
        name: o.name.clone(),
        ty,
        label: o.label.clone(),
        description: None,
        caps_from: None,
        aliases: Vec::new(),
        when: BTreeMap::new(),
    }
}
