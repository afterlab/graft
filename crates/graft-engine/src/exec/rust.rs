//! Rust nodes (`graft.std` and any registered extension) on the blocking pool. Values that live in a
//! worker cross as opaque handles, so a `Switch` or `ListIndex` routes them without their bytes.

use super::{Fail, Instance, Outs};
use crate::{
    jobs::NodeRunState,
    value::{Ident, Val, Value, sub_ident},
};
use graft_compile::{PlanInput, PlanNode};
use graft_std::{HandleId, NodeError, RValue, RustCtx};
use graft_types::PortName;
use std::{collections::BTreeMap, sync::Arc};

fn to_rvalue(v: &Value, table: &mut Vec<Value>) -> RValue {
    match &v.v {
        Val::Const(c) => RValue::from_const(c),
        Val::List(items) => RValue::List(items.iter().map(|i| to_rvalue(i, table)).collect()),
        Val::Worker { .. } | Val::Host(_) => {
            let ty = v.ty().unwrap_or(graft_types::Type::String);
            table.push(v.clone());
            RValue::Handle {
                id: HandleId(table.len() as u64 - 1),
                ty,
            }
        }
    }
}

fn from_rvalue(r: RValue, table: &[Value], id: Ident) -> Value {
    match r {
        RValue::Const(c) => Value {
            v: Val::Const(c),
            id,
        },
        RValue::Handle { id: h, .. } => table.get(h.0 as usize).cloned().unwrap_or(Value {
            v: Val::Const(graft_types::ConstValue::Null),
            id,
        }),
        RValue::List(items) => {
            let items = items
                .into_iter()
                .enumerate()
                .map(|(i, r)| from_rvalue(r, table, sub_ident(&id, "item", i as u64)))
                .collect();
            Value {
                v: Val::List(items),
                id,
            }
        }
    }
}

/// The `ValueMeta` JSON of a worker or host value (nothing for constants).
fn value_meta(v: &Value) -> Option<serde_json::Value> {
    match &v.v {
        Val::Worker { desc, .. } => serde_json::to_value(&desc.meta).ok(),
        Val::Host(h) => serde_json::to_value(&h.meta).ok(),
        Val::Const(_) | Val::List(_) => None,
    }
}

pub(crate) async fn run(
    inst: &Arc<Instance>,
    n: &PlanNode,
    entry: &str,
    mut inputs: BTreeMap<PortName, Value>,
    path: &str,
    ident: Ident,
) -> Result<Outs, Fail> {
    let job = inst.job.clone();
    let node = job.rt.rust_node(entry).ok_or_else(|| {
        Fail::error(
            path,
            "unsupported",
            format!("no Rust implementation for {entry}"),
        )
    })?;
    job.set_node(
        path,
        NodeRunState::Running {
            step: 0,
            total: 1,
            activity: String::new(),
        },
    );
    let lazy: Vec<&PortName> = n
        .inputs
        .iter()
        .filter(|(_, pi)| matches!(pi, PlanInput::Lazy(_)))
        .map(|(p, _)| p)
        .collect();
    if !lazy.is_empty() {
        let mut table = Vec::new();
        let eager: BTreeMap<PortName, RValue> = inputs
            .iter()
            .map(|(p, v)| (p.clone(), to_rvalue(v, &mut table)))
            .collect();
        for p in node.want(&eager) {
            if let Some(pi) = n.inputs.get(&p) {
                inputs.insert(p.clone(), inst.coerced(n, &p, pi).await?);
            }
        }
    }
    let mut table = Vec::new();
    let rin: BTreeMap<PortName, RValue> = inputs
        .iter()
        .map(|(p, v)| (p.clone(), to_rvalue(v, &mut table)))
        .collect();
    let (job2, path2, handles) = (job.clone(), path.to_owned(), table.clone());
    let res = tokio::task::spawn_blocking(move || {
        let st = job2.state.clone();
        let cancelled = move || st.cancel.is_set();
        let describe = move |h: HandleId| handles.get(h.0 as usize).and_then(value_meta);
        let temp = job2.temp_dir();
        let mut ctx = RustCtx::new(&path2, &job2.banks, &cancelled);
        ctx.temp_dir = Some(&temp);
        ctx.describe = Some(&describe);
        node.run(&ctx, rin)
    })
    .await
    .map_err(|e| Fail::error(path, "internal", format!("Rust node panicked: {e}")))?;
    match res {
        Ok(outs) => Ok(outs
            .into_iter()
            .map(|(p, r)| {
                let id = sub_ident(&ident, p.as_str(), 0);
                (p, from_rvalue(r, &table, id))
            })
            .collect()),
        Err(NodeError::Cancelled) => Err(Fail::Cancelled),
        Err(NodeError::Invalid(m)) => Err(Fail::error(path, "invalid_input", m)),
        Err(e) => Err(Fail::error(path, "internal", e.to_string())),
    }
}
