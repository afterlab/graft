//! Typing one node instance: bind its variables from the linked inputs, detect implicit maps and
//! compute the output types. Shared by session port types (drawing, snapping), validation and the
//! compiler, so all three agree.

use crate::{assignable, substitute, ArchId, Bindings, Coercion, Mismatch, NodeSpec, PortName, PortSpec, Type, VarName};
use std::collections::BTreeMap;

/// The typing of one node instance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeTyping {
    pub bindings: Bindings,
    /// Per linked input: the coercion against the final bindings, or why the link does not fit.
    pub links: BTreeMap<PortName, Result<Coercion, Mismatch>>,
    /// Some input is an implicit map (`List<T>` into `T`): the node runs per element and every
    /// output becomes `List<…>`.
    pub mapped: bool,
    /// Declared input types with the bindings substituted (`None` while a variable is unbound).
    pub inputs: Vec<(PortName, Option<Type>)>,
    /// Output types; `List<…>` when `mapped`.
    pub outputs: Vec<(PortName, Option<Type>)>,
    /// Arch variables bound by a `TypeParam.bind` rule that violate the variable's bound.
    pub bind_errors: Vec<(VarName, Mismatch)>,
}

impl NodeSpec {
    /// The input port spec for a port name; a variadic instance `values.2` resolves to `values`.
    pub fn input_port(&self, port: &PortName) -> Option<&PortSpec> {
        let base = port.base();
        self.inputs.iter().find(|p| p.name.as_str() == base && (p.variadic.is_some() || base == port.as_str()))
    }

    /// The `require_any` groups none of whose ports is set; `is_set` answers for one port name.
    pub fn unmet_groups<'a>(&'a self, is_set: impl Fn(&str) -> bool + 'a) -> impl Iterator<Item = &'a [PortName]> + 'a {
        self.require_any.iter().filter(move |g| !g.iter().any(|p| is_set(p.as_str()))).map(Vec::as_slice)
    }
}

/// Types one node instance.
///
/// `links` maps each linked input (variadic instances by their `name.N`) to its source type;
/// `bound` holds arch variables already fixed by `TypeParam.bind` rules (a constant
/// `EmptyLatent.arch`, or the registry's detected arch of a chosen model file). Inputs are checked in
/// spec port order, then every link is re-checked against the final bindings, so the result does not
/// depend on the order in which wires were made.
pub fn type_node(spec: &NodeSpec, links: &BTreeMap<PortName, Type>, bound: &BTreeMap<VarName, ArchId>) -> NodeTyping {
    let mut env = Bindings::for_spec(spec);
    let mut bind_errors = Vec::new();
    for (var, arch) in bound {
        match env.arch_bounds.get(var).filter(|b| !arch.is_within(b)) {
            Some(b) => bind_errors.push((var.clone(), Mismatch::Arch { expected: b.to_string(), found: arch.to_string() })),
            None => {
                env.archs.insert(var.clone(), arch.clone());
            }
        }
    }

    let order = |p: &PortName| spec.inputs.iter().position(|s| s.name.as_str() == p.base()).unwrap_or(usize::MAX);
    let mut ordered: Vec<(&PortName, &Type)> = links.iter().collect();
    ordered.sort_by_key(|(p, _)| (order(p), p.variadic_index()));

    let mut first = BTreeMap::new();
    for (port, src) in &ordered {
        let r = match spec.input_port(port) {
            Some(ps) => assignable(src, &ps.ty, &mut env),
            None => Err(Mismatch::Kind { expected: format!("an input of {}", spec.id), found: format!("port {port}") }),
        };
        first.insert((*port).clone(), r);
    }
    // Second pass against the final bindings: an earlier `Int` may now coerce into a widened `Float`.
    let links: BTreeMap<_, _> = first
        .into_iter()
        .map(|(port, r)| {
            let r = match (r, spec.input_port(&port)) {
                (Ok(_), Some(ps)) => assignable(&links[&port], &ps.ty, &mut env.clone()),
                (r, _) => r,
            };
            (port, r)
        })
        .collect();

    let mapped = links.values().any(|r| matches!(r, Ok(Coercion::ImplicitMap)));
    let inputs = spec.inputs.iter().map(|p| (p.name.clone(), substitute(&p.ty, &env))).collect();
    let outputs = spec
        .outputs
        .iter()
        .map(|p| {
            let t = substitute(&p.ty, &env);
            (p.name.clone(), if mapped { t.map(|t| Type::List(Box::new(t))) } else { t })
        })
        .collect();
    NodeTyping { bindings: env, links, mapped, inputs, outputs, bind_errors }
}
