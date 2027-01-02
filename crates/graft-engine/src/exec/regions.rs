//! Control-flow regions (`docs/contracts/graph-format.md` §4): `Map` runs its body per element (zip,
//! a one-element list broadcasts; elements run concurrently), `Loop` runs it `count` times carrying the
//! `state_*` values and gathering `collect_*`, `If` runs one branch, `Retry` runs attempts with
//! `seed + k` until `accept` is true and lets side effects run only in the accepted attempt.

use super::{
    Fail, Instance, Outs,
    body::{RKind, RegionData, RegionKeys, link_of},
};
use crate::value::{Ident, Value, digest, run_ident, sub_ident};
use futures::FutureExt;
use graft_compile::{Exhausted, PlanNode};
use graft_types::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

fn int(ins: &BTreeMap<PortName, Value>, port: &str, default: i64) -> i64 {
    match ins.get(&PortName::new(port)).and_then(Value::as_const) {
        Some(ConstValue::Int(i)) => *i,
        Some(ConstValue::Float(f)) => *f as i64,
        Some(ConstValue::Seed(s)) => s.value as i64,
        _ => default,
    }
}

fn boolean(v: &Value) -> Option<bool> {
    match v.as_const() {
        Some(ConstValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

/// What made the values this region is given ([`RegionKeys::behind`]). A value that tells its content needs none of it,
/// so that a change which leads to the same values changes nothing here.
fn behind(
    inst: &Instance,
    n: &PlanNode,
    r: &RegionData,
    params: &BTreeMap<PortName, Value>,
) -> Ident {
    // From the second round on a Loop's values come out of its own body.
    if matches!(r.kind, RKind::Loop) {
        return digest(&[&inst.behind, &n.hash.0]);
    }
    let made = params.iter().filter(|(_, v)| !v.tells_its_content());
    let hashes = made.filter_map(|(p, _)| Some(&r.sources.get(p)?.0[..]));
    let parts: Vec<&[u8]> = std::iter::once(&inst.behind[..]).chain(hashes).collect();
    digest(&parts)
}

pub(crate) async fn run(
    inst: &Arc<Instance>,
    n: &PlanNode,
    r: &Arc<RegionData>,
    path: &str,
) -> Result<Outs, Fail> {
    let mut ins = BTreeMap::new();
    for (port, pi) in &n.inputs {
        ins.insert(port.clone(), inst.coerced(n, port, pi).await?);
    }
    let ident = run_ident(&n.ty.to_string(), &ins, false);
    let params: BTreeMap<PortName, Value> = r
        .bindings
        .keys()
        .filter_map(|p| Some((p.clone(), ins.get(p)?.clone())))
        .collect();
    let cx = Cx {
        inst,
        n,
        r,
        path,
        keys: RegionKeys {
            key: inst.key_of(n),
            behind: behind(inst, n, r, &params),
        },
        ident,
    };
    match &r.kind {
        RKind::Map { over } => {
            let keep_going = ins
                .get(&PortName::new("continue_on_error"))
                .and_then(boolean)
                .unwrap_or(false);
            cx.map(over, params, keep_going).await
        }
        RKind::Loop => cx.repeat(int(&ins, "count", 1).max(0) as u64, params).await,
        RKind::If { chosen } => {
            let cond = match chosen {
                Some(c) => *c,
                None => ins
                    .get(&PortName::new("cond"))
                    .and_then(boolean)
                    .ok_or_else(|| {
                        Fail::error(path, "invalid_input", "If needs a Bool condition")
                    })?,
            };
            cx.branch(cond, params).await
        }
        RKind::Retry { on_exhausted } => {
            let max = int(&ins, "max_attempts", 3).max(1) as u64;
            let seed = int(&ins, "seed", 0).max(0) as u64;
            cx.retry(max, seed, *on_exhausted, params).await
        }
    }
}

/// Runs a region instance and lets go of what it made and does not pass out.
async fn run_child(child: &Arc<Instance>) -> Result<BTreeMap<PortName, Value>, Fail> {
    let outs = child.run_body().await;
    child.finish();
    outs
}

struct Cx<'a> {
    inst: &'a Arc<Instance>,
    n: &'a PlanNode,
    r: &'a Arc<RegionData>,
    path: &'a str,
    keys: RegionKeys,
    ident: Ident,
}

impl Cx<'_> {
    fn child(
        &self,
        body: &Arc<super::BodyData>,
        params: BTreeMap<PortName, Value>,
        index: u64,
        tag: &str,
    ) -> Arc<Instance> {
        self.inst.child(
            body.clone(),
            params,
            self.keys,
            index,
            &self.n.path.0,
            self.path,
            tag,
        )
    }

    fn fail(&self, kind: &str, message: String) -> Fail {
        Fail::error(self.path, kind, message)
    }

    fn list(&self, port: &PortName, items: Vec<Value>) -> Value {
        Value::from_items(items, sub_ident(&self.ident, port.as_str(), 0))
    }

    async fn map(
        &self,
        over: &[PortName],
        params: BTreeMap<PortName, Value>,
        keep_going: bool,
    ) -> Result<Outs, Fail> {
        let mut lists = BTreeMap::new();
        for p in over {
            let v = params.get(p).ok_or_else(|| {
                self.fail(
                    "invalid_input",
                    format!("Map input {} is not connected", p.as_str()),
                )
            })?;
            let items = v.items().ok_or_else(|| {
                self.fail(
                    "invalid_input",
                    format!("Map input {} is not a list", p.as_str()),
                )
            })?;
            lists.insert(p.clone(), items);
        }
        let len = lists.values().map(Vec::len).max().unwrap_or(0);
        if let Some((p, l)) = lists.iter().find(|(_, l)| l.len() != len && l.len() != 1) {
            return Err(self.fail(
                "list.length",
                format!(
                    "Map lists differ in length: {} has {} items, another has {len}",
                    p.as_str(),
                    l.len()
                ),
            ));
        }
        let children: Vec<Arc<Instance>> = (0..len)
            .map(|e| {
                let mut ps = params.clone();
                for (p, items) in &lists {
                    ps.insert(
                        p.clone(),
                        items[if items.len() == 1 { 0 } else { e }].clone(),
                    );
                }
                self.child(&self.r.body, ps, e as u64, &format!("[{e}]"))
            })
            .collect();
        // Each element's output nodes run after the previous element ended, so the files they number
        // follow the list order; everything else of the elements still runs concurrently.
        let mut ends = Vec::with_capacity(len);
        let mut prev: Option<tokio::sync::oneshot::Receiver<()>> = None;
        for child in &children {
            let (end, ended) = tokio::sync::oneshot::channel::<()>();
            if let Some(p) = prev.take() {
                child.order_after(p.map(|_| ()).boxed().shared());
            }
            prev = Some(ended);
            ends.push(end);
        }
        let results =
            futures::future::join_all(children.iter().zip(ends).map(|(child, end)| async move {
                let r = run_child(child).await;
                drop(end); // the next element's output nodes may run now
                r
            }))
            .await;
        let mut per: Vec<BTreeMap<PortName, Value>> = Vec::with_capacity(len);
        for (e, r) in results.into_iter().enumerate() {
            match r {
                Ok(outs) => per.push(outs),
                // continue_on_error: a failed element is logged and left out of the result lists.
                Err(Fail::Error { message, .. }) if keep_going => self.inst.job.log(
                    "warn",
                    self.path,
                    format!("Map element {e} failed and was skipped: {message}"),
                ),
                Err(fail) => return Err(fail),
            }
        }
        Ok(self
            .n
            .output_types
            .keys()
            .filter(|port| per.iter().all(|o| !self.lacks(o, port)))
            .map(|port| {
                let items = per.iter().filter_map(|o| o.get(port).cloned()).collect();
                (port.clone(), self.list(port, items))
            })
            .collect())
    }

    /// A held run made no value for this output: whoever reads it does not run, rather than run with a shorter list or
    /// with the value of an earlier round.
    fn lacks(&self, outs: &BTreeMap<PortName, Value>, port: &PortName) -> bool {
        !self.inst.job.holding.is_none() && !outs.contains_key(port)
    }

    async fn repeat(&self, count: u64, mut state: BTreeMap<PortName, Value>) -> Result<Outs, Fail> {
        let mut collected: BTreeMap<PortName, Vec<Value>> = BTreeMap::new();
        let mut held: BTreeSet<PortName> = BTreeSet::new();
        for k in 0..count {
            let outs =
                run_child(&self.child(&self.r.body, state.clone(), k, &format!("[{k}]"))).await?;
            for o in self.r.body.names() {
                if self.lacks(&outs, o) {
                    state.remove(o);
                    held.insert(o.clone());
                }
            }
            for (name, v) in outs {
                if name.as_str().starts_with("state_") {
                    state.insert(name, v);
                } else if name.as_str().starts_with("collect_") {
                    collected.entry(name).or_default().push(v);
                }
            }
        }
        Ok(self
            .n
            .output_types
            .keys()
            .filter(|port| !held.contains(*port))
            .filter_map(|port| {
                if port.as_str().starts_with("collect_") {
                    Some((
                        port.clone(),
                        self.list(port, collected.remove(port).unwrap_or_default()),
                    ))
                } else {
                    state.get(port).map(|v| (port.clone(), v.clone()))
                }
            })
            .collect())
    }

    async fn branch(&self, cond: bool, params: BTreeMap<PortName, Value>) -> Result<Outs, Fail> {
        let body = if cond {
            Some(&self.r.body)
        } else {
            self.r.otherwise.as_ref()
        };
        let body = body
            .ok_or_else(|| self.fail("internal", "the chosen If branch was not compiled".into()))?;
        let outs = run_child(&self.child(body, params, u64::from(!cond), "")).await?;
        Ok(self
            .n
            .output_types
            .keys()
            .filter_map(|p| Some((p.clone(), outs.get(p)?.clone())))
            .collect())
    }

    async fn retry(
        &self,
        max: u64,
        seed: u64,
        on_exhausted: Exhausted,
        params: BTreeMap<PortName, Value>,
    ) -> Result<Outs, Fail> {
        let accept = self.r.body.output("accept").ok_or_else(|| {
            self.fail(
                "flow.interface",
                "the Retry body has no accept output".into(),
            )
        })?;
        let job = &self.inst.job;
        for k in 0..max {
            let mut ps = params.clone();
            ps.insert(
                PortName::new("attempt"),
                Value::constant(ConstValue::Int(k as i64)),
            );
            ps.insert(
                PortName::new("seed"),
                Value::constant(ConstValue::Seed(SeedSpec {
                    mode: SeedMode::Fixed,
                    value: seed + k,
                })),
            );
            let child = self.child(&self.r.body, ps, k, &format!("[{k}]"));
            let accepted = async {
                child.settle(link_of(&accept)).await?;
                let v = child.input(&accept).await?;
                boolean(&v).ok_or_else(|| {
                    self.fail(
                        "invalid_input",
                        "the Retry body's accept output is not a Bool".into(),
                    )
                })
            };
            let ok = match accepted.await {
                Ok(ok) => ok,
                Err(e) => {
                    child.finish();
                    return Err(e);
                }
            };
            let last = k + 1 == max;
            job.log(
                "info",
                self.path,
                format!("retry attempt {k} (seed {}): accept = {ok}", seed + k),
            );
            if ok || (last && on_exhausted == Exhausted::Last) {
                if !ok {
                    job.log(
                        "info",
                        self.path,
                        "no attempt accepted; returning the last one (on_exhausted: last)",
                    );
                }
                let mut outs = run_child(&child).await?;
                outs.remove(&PortName::new("accept"));
                outs.insert(
                    PortName::new("attempts"),
                    Value::constant(ConstValue::Int(k as i64 + 1)),
                );
                return Ok(self
                    .n
                    .output_types
                    .keys()
                    .filter_map(|p| Some((p.clone(), outs.get(p)?.clone())))
                    .collect());
            }
            // A rejected attempt: nothing it made leaves it.
            child.finish();
        }
        Err(self.fail(
            "retry.exhausted",
            format!("no attempt was accepted after {max} attempts"),
        ))
    }
}
