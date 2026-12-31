//! Typing one node instance: bind its variables from the linked inputs, detect implicit maps and
//! compute the output types. Shared by session port types (drawing, snapping), validation and the
//! compiler, so all three agree.

use crate::spec::TypeParamKind;
use crate::{
    ArchId, Bindings, Coercion, Mismatch, NodeSpec, PortName, PortSpec, Type, TypeExpr, VarName,
    assignable, substitute,
};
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
        self.inputs
            .iter()
            .find(|p| p.name.as_str() == base && (p.variadic.is_some() || base == port.as_str()))
    }

    /// The `require_any` groups none of whose ports is set; `is_set` answers for one port name.
    pub fn unmet_groups<'a>(
        &'a self,
        is_set: impl Fn(&str) -> bool + 'a,
    ) -> impl Iterator<Item = &'a [PortName]> + 'a {
        self.require_any
            .iter()
            .filter(move |g| !g.iter().any(|p| is_set(p.as_str())))
            .map(Vec::as_slice)
    }
}

/// Types one node instance.
///
/// `links` maps each linked input (variadic instances by their `name.N`) to its source type;
/// `bound` holds arch variables already fixed by `TypeParam.bind` rules (a constant
/// `EmptyLatent.arch`, or the registry's detected arch of a chosen model file). Inputs are checked in
/// spec port order, then every link is re-checked against the final bindings, so the result does not
/// depend on the order in which wires were made.
pub fn type_node(
    spec: &NodeSpec,
    links: &BTreeMap<PortName, Type>,
    bound: &BTreeMap<VarName, ArchId>,
) -> NodeTyping {
    let mut env = Bindings::for_spec(spec);
    let mut bind_errors = Vec::new();
    for (var, arch) in bound {
        match env.arch_bounds.get(var).filter(|b| !arch.is_within(b)) {
            Some(b) => bind_errors.push((
                var.clone(),
                Mismatch::Arch {
                    expected: b.to_string(),
                    found: arch.to_string(),
                },
            )),
            None => {
                env.archs.insert(var.clone(), arch.clone());
            }
        }
    }

    // A variable that only outputs name, with a bound and no bind rule (`g.arch(bound=...)`), is its bound: nothing else
    // could ever bind it.
    for tp in spec.type_params.iter().filter(|tp| tp.bind.is_none()) {
        if let TypeParamKind::Arch { bound: Some(b) } = &tp.kind
            && !spec.inputs.iter().any(|i| i.ty.names(&tp.name))
        {
            env.archs
                .entry(tp.name.clone())
                .or_insert_with(|| b.clone());
        }
    }

    let order = |p: &PortName| {
        spec.inputs
            .iter()
            .position(|s| s.name.as_str() == p.base())
            .unwrap_or(usize::MAX)
    };
    let mut ordered: Vec<(&PortName, &Type)> = links.iter().collect();
    ordered.sort_by_key(|(p, _)| (order(p), p.variadic_index()));

    let mut first = BTreeMap::new();
    for (port, src) in &ordered {
        let r = match spec.input_port(port) {
            Some(ps) => assignable(src, &ps.ty, &mut env),
            None => Err(Mismatch::Kind {
                expected: format!("an input of {}", spec.id),
                found: format!("port {port}"),
            }),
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

    let mapped = links
        .values()
        .any(|r| matches!(r, Ok(Coercion::ImplicitMap)));
    let inputs = spec
        .inputs
        .iter()
        .map(|p| (p.name.clone(), substitute(&p.ty, &env)))
        .collect();
    let outputs = spec
        .outputs
        .iter()
        .map(|p| {
            let t = substitute(&p.ty, &env);
            (
                p.name.clone(),
                if mapped {
                    t.map(|t| Type::List(Box::new(t)))
                } else {
                    t
                },
            )
        })
        .collect();
    NodeTyping {
        bindings: env,
        links,
        mapped,
        inputs,
        outputs,
        bind_errors,
    }
}

/// The type a scalar JSON constant has on a port declared as a bare whole-type variable: `3` `Int`,
/// `2.5` `Float`, text `String`, `true` `Bool`. `None` for null, lists and objects (they never bind).
pub(crate) fn scalar_const_type(v: &serde_json::Value) -> Option<Type> {
    match v {
        serde_json::Value::Bool(_) => Some(Type::Bool),
        serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => Some(Type::Int),
        serde_json::Value::Number(_) => Some(Type::Float),
        serde_json::Value::String(_) => Some(Type::String),
        _ => None,
    }
}

/// [`type_node`] for a node instance that also has constants (`consts`: the constant inputs). A
/// whole-type variable no link binds takes the type of a scalar constant on a port declared as that
/// bare variable (`Echo.value = 3` binds `T = Int`), within the variable's `one_of`, so the outputs it
/// feeds are typed. The constants never appear in `links`.
pub fn type_node_consts(
    spec: &NodeSpec,
    links: &BTreeMap<PortName, Type>,
    consts: &BTreeMap<PortName, serde_json::Value>,
    bound: &BTreeMap<VarName, ArchId>,
) -> NodeTyping {
    let first = type_node(spec, links, bound);
    let mut env = first.bindings.clone();
    let mut extra = BTreeMap::new();
    for (port, value) in consts {
        let Some(TypeExpr::Var(var)) = spec.input_port(port).map(|p| &p.ty) else {
            continue;
        };
        if links.contains_key(port) || first.bindings.types.contains_key(var) {
            continue;
        }
        if let Some(ty) = scalar_const_type(value)
            && assignable(&ty, &TypeExpr::Var(var.clone()), &mut env).is_ok()
        {
            extra.insert(port.clone(), ty);
        }
    }
    if extra.is_empty() {
        return first;
    }
    let mut all = links.clone();
    all.extend(extra.iter().map(|(p, t)| (p.clone(), t.clone())));
    let mut typed = type_node(spec, &all, bound);
    typed.links.retain(|p, _| !extra.contains_key(p));
    typed
}
