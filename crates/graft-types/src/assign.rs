//! Assignability and unification (contract C1, `docs/contracts/types.md` §3).
//!
//! [`assignable`] is the one rule behind wire snapping, the `Connect` edit op, validation and the
//! compiler; [`connectable`] ranks its answer for the canvas. Architecture compatibility follows the
//! dotted ancestor chain (`flux1.dev` fits `flux1`), which [`crate::ArchRegistry`] keeps consistent
//! with the parents plugins declare.

use crate::{ArchCtor, ArchId, NodeSpec, Type, TypeExpr, TypeParamKind, VarName};
use std::collections::BTreeMap;

/// How a source type was made to fit a destination.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Coercion {
    None,
    IntToFloat,
    SeedToInt,
    IntToSeed,
    /// `List<T>` into a `T` port: the node is mapped over the list (zip; length 1 broadcasts).
    ImplicitMap,
}

/// Why a link is refused. Display text is shown in the UI and returned verbatim over MCP.
#[derive(
    Clone,
    Debug,
    PartialEq,
    Eq,
    thiserror::Error,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Mismatch {
    #[error("architecture mismatch: expected {expected}, found {found}")]
    Arch { expected: String, found: String },
    #[error("type mismatch: expected {expected}, found {found}")]
    Kind { expected: String, found: String },
    #[error("{var} is already bound to {bound}, cannot also be {found}")]
    Binding {
        var: String,
        bound: String,
        found: String,
    },
    #[error("unbound type variable {var}")]
    Unbound { var: String },
    #[error("{var} must be one of {allowed}, found {found}")]
    Bound {
        var: String,
        allowed: String,
        found: String,
    },
    /// The wire would feed a node from its own output, directly or through other nodes.
    #[error("the link would create a cycle")]
    Cycle,
    /// The wire names a node or port that does not exist, or a port that cannot take a link.
    #[error("{reason}")]
    Port { reason: String },
}

/// Per-node-instance variable bindings built while type checking.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bindings {
    pub archs: BTreeMap<VarName, ArchId>,
    pub types: BTreeMap<VarName, Type>,
    /// `one_of` bounds of whole-type variables, seeded from the node's `type_params` before checking.
    pub type_bounds: BTreeMap<VarName, Vec<Type>>,
    /// Bounds of arch variables declared in `type_params` (in addition to a bound written in the
    /// port type itself, `Model<A: flux1>`).
    pub arch_bounds: BTreeMap<VarName, ArchId>,
}

impl Bindings {
    /// Empty bindings with the bounds a node spec declares in `type_params`.
    pub fn for_spec(spec: &NodeSpec) -> Self {
        let mut env = Self::default();
        for p in &spec.type_params {
            match &p.kind {
                TypeParamKind::Type { one_of } if !one_of.is_empty() => {
                    env.type_bounds.insert(p.name.clone(), one_of.clone());
                }
                TypeParamKind::Arch { bound: Some(b) } => {
                    env.arch_bounds.insert(p.name.clone(), b.clone());
                }
                _ => {}
            }
        }
        env
    }
}

/// The ranked answer used by wire snapping and by `Connect` (same function, so the preview never
/// disagrees with the commit). Lower [`Connectable::rank`] is a better snap candidate.
#[derive(Clone, Debug, PartialEq)]
pub enum Connectable {
    Exact,
    Coerces(Coercion),
    Maps,
    No(Mismatch),
}

impl Connectable {
    /// 0 exact, 1 coercion, 2 implicit map, 3 refused.
    pub fn rank(&self) -> u8 {
        match self {
            Self::Exact => 0,
            Self::Coerces(_) => 1,
            Self::Maps => 2,
            Self::No(_) => 3,
        }
    }
    pub fn is_allowed(&self) -> bool {
        !matches!(self, Self::No(_))
    }
}

impl From<Result<Coercion, Mismatch>> for Connectable {
    fn from(r: Result<Coercion, Mismatch>) -> Self {
        match r {
            Ok(Coercion::None) => Self::Exact,
            Ok(Coercion::ImplicitMap) => Self::Maps,
            Ok(c) => Self::Coerces(c),
            Err(m) => Self::No(m),
        }
    }
}

/// [`assignable`] without committing bindings: what a wire from `src` into `dst` would do, given
/// the bindings the target node already has from its other inputs.
pub fn connectable(src: &Type, dst: &TypeExpr, env: &Bindings) -> Connectable {
    assignable(src, dst, &mut env.clone()).into()
}

/// Can `src` feed `dst`? Binds variables in `env` on success and leaves it untouched on failure.
///
/// A direct fit (equal, coercion, variable binding) wins over an implicit map. A `List<T>` maps into
/// a non-list port when its element fits exactly (`Coercion::None`, possibly binding a variable);
/// an element that would itself need a coercion is refused, so the runtime never has to coerce
/// inside a mapped element.
pub fn assignable(src: &Type, dst: &TypeExpr, env: &mut Bindings) -> Result<Coercion, Mismatch> {
    let mut trial = env.clone();
    let direct_err = match direct(src, dst, &mut trial) {
        Ok(c) => {
            *env = trial;
            return Ok(c);
        }
        Err(e) => e,
    };
    let Type::List(elem) = src else {
        return Err(direct_err);
    };
    if dst.is_list() {
        return Err(direct_err);
    }
    let mut trial = env.clone();
    match direct(elem, dst, &mut trial) {
        Ok(Coercion::None) => {
            *env = trial;
            Ok(Coercion::ImplicitMap)
        }
        // The element error names the element type, which reads better than `List<…>`.
        Ok(_) => Err(kind(dst, src)),
        Err(e) => Err(e),
    }
}

/// Substitute bindings into an expression; `None` while a variable is unbound.
pub fn substitute(expr: &TypeExpr, env: &Bindings) -> Option<Type> {
    match expr {
        TypeExpr::Concrete(t) => Some(t.clone()),
        TypeExpr::ArchVar { ctor, var, .. } => env.archs.get(var).map(|a| ctor.apply(a.clone())),
        TypeExpr::Var(v) => env.types.get(v).cloned(),
        TypeExpr::List(e) => substitute(e, env).map(|t| Type::List(Box::new(t))),
    }
}

fn kind(expected: impl ToString, found: &Type) -> Mismatch {
    Mismatch::Kind {
        expected: expected.to_string(),
        found: found.to_string(),
    }
}

/// One fit without implicit mapping at this level.
fn direct(src: &Type, dst: &TypeExpr, env: &mut Bindings) -> Result<Coercion, Mismatch> {
    match dst {
        TypeExpr::Concrete(d) => concrete(src, d),
        TypeExpr::List(e) => match src {
            Type::List(s) => match direct(s, e, env)? {
                Coercion::ImplicitMap => Err(kind(dst, src)),
                c => Ok(c),
            },
            _ => Err(kind(dst, src)),
        },
        TypeExpr::ArchVar { ctor, var, bound } => arch_var(src, *ctor, var, bound.as_ref(), env),
        TypeExpr::Var(v) => type_var(src, v, env),
    }
}

/// Concrete to concrete. `List<a>` into `List<b>` applies the element coercion to every element.
fn concrete(src: &Type, dst: &Type) -> Result<Coercion, Mismatch> {
    use Type as T;
    if src == dst {
        return Ok(Coercion::None);
    }
    match (src, dst) {
        (T::Int, T::Float) => Ok(Coercion::IntToFloat),
        (T::Seed, T::Int) => Ok(Coercion::SeedToInt),
        (T::Int, T::Seed) => Ok(Coercion::IntToSeed),
        (T::File(m), T::File(p)) if m.matches(p) => Ok(Coercion::None),
        (T::List(s), T::List(d)) => concrete(s, d).map_err(|_| kind(dst, src)),
        _ => match (src.arch_parts(), dst.arch_parts()) {
            (Some((sc, a)), Some((dc, b))) if sc == dc => {
                if a.is_within(b) {
                    Ok(Coercion::None)
                } else {
                    Err(Mismatch::Arch {
                        expected: dst.to_string(),
                        found: src.to_string(),
                    })
                }
            }
            _ => Err(kind(dst, src)),
        },
    }
}

/// `X<a>` into `X<V: bound>`: `a` must be within the bound and on one ancestor chain with `V`'s
/// current binding; `V` binds to the more specific of the two.
fn arch_var(
    src: &Type,
    ctor: ArchCtor,
    var: &VarName,
    bound: Option<&ArchId>,
    env: &mut Bindings,
) -> Result<Coercion, Mismatch> {
    let shown = |b: &ArchId| ctor.apply(b.clone()).to_string();
    let a = match src.arch_parts() {
        Some((c, a)) if c == ctor => a,
        _ => {
            let expected = match bound {
                Some(b) => format!("{}<{var}: {b}>", ctor.name()),
                None => format!("{}<{var}>", ctor.name()),
            };
            return Err(kind(expected, src));
        }
    };
    for b in bound.into_iter().chain(env.arch_bounds.get(var)) {
        if !a.is_within(b) {
            return Err(Mismatch::Arch {
                expected: shown(b),
                found: src.to_string(),
            });
        }
    }
    let next = match env.archs.get(var) {
        None => a.clone(),
        Some(cur) => match a.more_specific(cur) {
            Some(m) => m.clone(),
            None => {
                return Err(Mismatch::Arch {
                    expected: shown(cur),
                    found: src.to_string(),
                });
            }
        },
    };
    env.archs.insert(var.clone(), next);
    Ok(Coercion::None)
}

/// `T` into a whole-type variable: bind, or check the existing binding. A bounded variable refuses
/// types outside its `one_of` unless the type coerces into a member (`Seed` into `Int`). An
/// `Int` meeting a `Float` binding keeps `Float`; a `Float` meeting an `Int` binding widens it to
/// `Float` (the earlier `Int` input then coerces; node typing re-checks every input against the
/// final bindings, see [`crate::type_node`]).
fn type_var(src: &Type, var: &VarName, env: &mut Bindings) -> Result<Coercion, Mismatch> {
    // A Secret fits Secret inputs only: no type variable takes it (Preview value, Switch, Make list), so
    // it never reaches a text, preview, save or prompt input through one.
    if src.is_secret() {
        return Err(kind(
            format!("{var} (a Secret fits Secret inputs only)"),
            src,
        ));
    }
    let bounds = env.type_bounds.get(var).cloned().unwrap_or_default();
    let allowed = |t: &Type| bounds.is_empty() || bounds.contains(t);
    if let Some(cur) = env.types.get(var).cloned() {
        if let Ok(c) = concrete(src, &cur) {
            return Ok(c);
        }
        if matches!((&cur, src), (Type::Int, Type::Float)) && allowed(src) {
            env.types.insert(var.clone(), Type::Float);
            return Ok(Coercion::None);
        }
        return Err(Mismatch::Binding {
            var: var.to_string(),
            bound: cur.to_string(),
            found: src.to_string(),
        });
    }
    if allowed(src) {
        env.types.insert(var.clone(), src.clone());
        return Ok(Coercion::None);
    }
    if let Some((b, c)) = bounds
        .iter()
        .find_map(|b| concrete(src, b).ok().map(|c| (b, c)))
    {
        env.types.insert(var.clone(), b.clone());
        return Ok(c);
    }
    let allowed = bounds
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Err(Mismatch::Bound {
        var: var.to_string(),
        allowed,
        found: src.to_string(),
    })
}

#[cfg(test)]
mod secret_tests {
    use super::*;

    fn expr(s: &str) -> TypeExpr {
        s.parse().unwrap()
    }

    #[test]
    fn a_secret_fits_only_a_secret_input() {
        let secret = Type::secret();
        let env = Bindings::default();
        assert_eq!(secret.to_string(), "Opaque<graft.secret>");
        assert!(connectable(&secret, &expr("Opaque<graft.secret>"), &env).is_allowed());
        for dst in ["String", "T", "List<T>", "File<*/*>", "Opaque<graft.other>"] {
            assert!(
                !connectable(&secret, &expr(dst), &env).is_allowed(),
                "a Secret must not fit {dst}"
            );
        }
        let list = Type::List(Box::new(Type::secret()));
        assert!(!connectable(&list, &expr("List<T>"), &env).is_allowed());
        assert!(!connectable(&list, &expr("T"), &env).is_allowed());
        assert!(!connectable(&Type::String, &expr("Opaque<graft.secret>"), &env).is_allowed());
    }
}
