//! Step 6: seeds and `auto` constants. `fixed` keeps its value, `increment` asks the seed state
//! (+ `run_index`), `random` draws from the OS RNG in [0, 2^53). Ports with `arch_defaults` whose
//! constant is `"auto"` take the value for the architecture their outputs reach. Both are written into
//! the flat graph (so cache keys see them) and recorded for the resolved document.

use crate::check::Typed;
use crate::flat::{FIn, Flat, Idx};
use crate::interp::conform;
use crate::{Ctx, Edit, NodePath, State};
use graft_graph::{Scope, value_place};
use graft_types::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Drawn seeds stay exact in every JSON reader.
const SEED_LIMIT: u64 = 1 << 53;

pub(crate) fn resolve(cx: &Ctx<'_>, st: &mut State, flat: &mut Flat, t: &Typed) {
    let consumers = flat.consumers();
    for &i in &t.order {
        if flat.nodes[i].alive {
            seeds_of(cx, st, flat, t, i);
            autos_of(st, flat, t, i, &consumers);
        }
    }
}

fn seeds_of(cx: &Ctx<'_>, st: &mut State, flat: &mut Flat, t: &Typed, i: Idx) {
    let spec = flat.nodes[i].spec.clone();
    let ports: Vec<&PortName> = spec
        .inputs
        .iter()
        .filter(|p| p.variadic.is_none() && t.input_type(i, &p.name) == Some(&Type::Seed))
        .map(|p| &p.name)
        .collect();
    for port in &ports {
        let Some(value) = flat.constant(i, port) else {
            continue;
        };
        let Ok(seed) = serde_json::from_value::<SeedSpec>(value.clone()) else {
            continue;
        };
        let node = &flat.nodes[i];
        let key = if ports.len() == 1 {
            node.path.clone()
        } else {
            NodePath(format!("{}:{port}", node.path))
        };
        let again = cx.opts.seeds.given().get(&key).copied();
        let v = again.unwrap_or_else(|| match seed.mode {
            SeedMode::Fixed => seed.value,
            SeedMode::Increment => {
                cx.opts
                    .seeds
                    .next(&cx.doc.id, &key, seed.value)
                    .wrapping_add(u64::from(cx.opts.run_index))
                    & SeedSpec::MAX
            }
            SeedMode::Random => os_random() % SEED_LIMIT,
        });
        if seed.mode != SeedMode::Fixed && again.is_none() {
            flat.varying.insert(i);
        }
        let fixed = json!({"mode": "fixed", "value": v});
        let node = &flat.nodes[i];
        let own = |(scope, to): &(Scope, InPortRef)| {
            *scope == node.origin.scope && to.node == node.origin.node && to.port == **port
        };
        let place = value_place(&cx.doc, cx.specs, &node.path.0, port);
        let place = place.filter(|p| !own(p));
        record(st, flat, i, port, &fixed, place);
        st.seeds.insert(key, v);
    }
}

fn os_random() -> u64 {
    use rand::TryRngCore;
    rand::rngs::OsRng
        .try_next_u64()
        .unwrap_or_else(|_| rand::random())
}

/// Writes a resolved constant into the flat node and, for nodes of the user document, the resolved graph. `place`: the
/// input of a call it is read from.
fn record(
    st: &mut State,
    flat: &mut Flat,
    i: Idx,
    port: &PortName,
    value: &Value,
    place: Option<(Scope, InPortRef)>,
) {
    let node = &mut flat.nodes[i];
    node.inputs.insert(port.clone(), FIn::Const(value.clone()));
    if node.origin.exact {
        st.edits.push(Edit {
            scope: node.origin.scope.clone(),
            node: node.origin.node.clone(),
            port: port.clone(),
            value: value.clone(),
            place,
        });
    }
}

fn autos_of(
    st: &mut State,
    flat: &mut Flat,
    t: &Typed,
    i: Idx,
    consumers: &[Vec<(Idx, PortName, PortName)>],
) {
    let spec = flat.nodes[i].spec.clone();
    for p in spec.inputs.iter().filter(|p| !p.arch_defaults.is_empty()) {
        if flat.constant(i, &p.name).and_then(Value::as_str) != Some("auto") {
            continue;
        }
        let reached = reached_archs(flat, t, i, consumers);
        let own = t.outs[i].values().find_map(|ty| ty.arch().cloned());
        let node = &flat.nodes[i];
        let Some(value) = choose(&p.arch_defaults, &reached, own.as_ref()) else {
            let msg = format!(
                "{}: no value for \"auto\" fits the architectures it reaches",
                p.name
            );
            st.diags
                .error("input.choice", msg, &node.origin, &node.path, Some(&p.name));
            continue;
        };
        let value = conform(t.input_type(i, &p.name), &value);
        record(st, flat, i, &p.name, &value, None);
    }
}

/// The architectures this node's arch-typed outputs reach: following links downstream until a node
/// binds the receiving port's variable to a specific variant (`Sampler` with `A = flux1.schnell`).
/// Family-level bindings are passed through (`ConditioningCombine`, `FluxGuidance`).
fn reached_archs(
    flat: &Flat,
    t: &Typed,
    start: Idx,
    consumers: &[Vec<(Idx, PortName, PortName)>],
) -> BTreeSet<ArchId> {
    let mut reached = BTreeSet::new();
    let mut seen = BTreeSet::from([start]);
    let mut queue = vec![start];
    while let Some(n) = queue.pop() {
        for (c, port, out) in &consumers[n] {
            if t.outs[n].get(out).and_then(Type::arch).is_none() || !flat.nodes[*c].alive {
                continue;
            }
            let var = match flat.nodes[*c].spec.input_port(port).map(|ps| &ps.ty) {
                Some(TypeExpr::ArchVar { var, .. }) => Some(var),
                _ => None,
            };
            let bound = var
                .and_then(|v| t.typing[*c].as_ref()?.bindings.archs.get(v))
                .filter(|a| a.depth() > 1);
            match bound {
                Some(a) => {
                    reached.insert(a.clone());
                }
                None => {
                    if seen.insert(*c) {
                        queue.push(*c);
                    }
                }
            }
        }
    }
    reached
}

/// One reached variant: the most specific key it is within. Otherwise (none, or several that disagree)
/// the family key.
fn choose(
    defaults: &BTreeMap<String, Value>,
    reached: &BTreeSet<ArchId>,
    own: Option<&ArchId>,
) -> Option<Value> {
    if reached.len() == 1 {
        let arch = reached.first()?;
        let best = defaults
            .iter()
            .filter(|(k, _)| arch.is_within(&ArchId::new(k.as_str())))
            .max_by_key(|(k, _)| ArchId::new(k.as_str()).depth());
        if let Some((_, v)) = best {
            return Some(v.clone());
        }
    }
    let family = own.or(reached.first()).map(|a| a.family().to_owned());
    match family {
        Some(f) => defaults.get(&f).cloned(),
        None => defaults
            .iter()
            .find(|(k, _)| !k.contains('.'))
            .map(|(_, v)| v.clone()),
    }
}
