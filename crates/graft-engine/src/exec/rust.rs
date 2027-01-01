//! Rust nodes (`graft.std` and any registered extension) on the blocking pool. Values that live in a
//! worker cross as opaque handles, so a `Switch` or `ListIndex` routes them without their bytes.

use super::{Fail, Instance, Outs};
use crate::{
    jobs::NodeRunState,
    value::{Ident, Val, Value, sub_ident},
};
use graft_compile::{PlanInput, PlanNode};
use graft_protocol::ValueRepr;
use graft_std::{HandleId, NodeError, RValue, RustCtx};
use graft_types::{PortName, Type};
use std::{collections::BTreeMap, sync::Arc};

/// A `File` input as a host node reads it: a path relative to the document's folder made absolute, and a
/// file a worker wrote (an inline `{path, sha256}` descriptor) as a plain `File` constant. Only on ports that
/// declare a `File` type, so routing nodes (`T`) keep passing worker values on untouched.
pub(super) fn host_file(v: Value, input_dir: Option<&std::path::Path>) -> Value {
    use graft_types::{ConstValue, FileRef};
    let id = v.id;
    match v.v {
        Val::Const(ConstValue::File(f)) => {
            let path = match input_dir {
                Some(dir) => f.resolve_in(dir).to_string_lossy().into_owned(),
                None => f.path.clone(),
            };
            Value {
                v: Val::Const(ConstValue::File(FileRef { path, ..f })),
                id,
            }
        }
        Val::Const(ConstValue::List(items)) => Value {
            v: Val::List(
                items
                    .into_iter()
                    .enumerate()
                    .map(|(i, c)| {
                        host_file(
                            Value {
                                v: Val::Const(c),
                                id: sub_ident(&id, "item", i as u64),
                            },
                            input_dir,
                        )
                    })
                    .collect(),
            ),
            id,
        },
        Val::List(items) => Value {
            v: Val::List(items.into_iter().map(|i| host_file(i, input_dir)).collect()),
            id,
        },
        Val::Worker { ref desc, .. } => match &desc.repr {
            graft_protocol::ValueRepr::Inline { value }
                if matches!(desc.ty, graft_types::Type::File(_)) =>
            {
                match serde_json::from_value::<FileRef>(value.clone()) {
                    Ok(f) => Value {
                        v: Val::Const(ConstValue::File(f)),
                        id,
                    },
                    Err(_) => v,
                }
            }
            _ => v,
        },
        _ => v,
    }
}

fn is_file_port(spec: &graft_types::NodeSpec, port: &PortName) -> bool {
    fn file(t: &graft_types::Type) -> bool {
        match t {
            graft_types::Type::File(_) => true,
            graft_types::Type::List(e) => file(e),
            _ => false,
        }
    }
    spec.inputs
        .iter()
        .find(|p| p.name.base() == port.base())
        .and_then(|p| p.ty.concrete())
        .is_some_and(file)
}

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
        // Of a file the place is what there is to know.
        Val::Worker { desc, .. } if let ValueRepr::File { path, .. } = &desc.repr => {
            let kind = match &desc.ty {
                Type::File(mime) => Some(mime.as_str()),
                _ => None,
            };
            Some(serde_json::json!({"path": path, "mime": kind}))
        }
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
    let input_dir = job.input_dir.clone();
    let rin: BTreeMap<PortName, RValue> = inputs
        .into_iter()
        .map(|(p, v)| {
            let v = if is_file_port(&n.spec, &p) {
                host_file(v, input_dir.as_deref())
            } else {
                v
            };
            let r = to_rvalue(&v, &mut table);
            (p, r)
        })
        .collect();
    let (job2, path2, handles) = (job.clone(), path.to_owned(), table.clone());
    let res = tokio::task::spawn_blocking(move || {
        let st = job2.state.clone();
        let cancelled = move || st.cancel.is_set();
        let describe = move |h: HandleId| handles.get(h.0 as usize).and_then(value_meta);
        let temp = job2.temp_dir();
        let (job3, path3) = (job2.clone(), path2.clone());
        let activity = move |what: &str| {
            job3.set_node(
                &path3,
                NodeRunState::Running {
                    step: 0,
                    total: 1,
                    activity: what.to_owned(),
                },
            )
        };
        let mut ctx = RustCtx::new(&path2, &job2.banks, &cancelled);
        ctx.temp_dir = Some(&temp);
        ctx.describe = Some(&describe);
        ctx.activity = Some(&activity);
        node.run(&ctx, rin)
    })
    .await
    .map_err(|e| Fail::error(path, "internal", format!("Rust node panicked: {e}")))?;
    match res {
        // A never-cached node's constant outputs are identified by their content (a Variable's text, an
        // answer), not by its run: the same value is the same input downstream in every run, so the effects
        // ledger recognises an upload that already succeeded.
        Ok(outs) => Ok(outs
            .into_iter()
            .map(|(p, r)| match r {
                RValue::Const(c) if n.spec.cache == graft_types::CachePolicy::None => {
                    (p, Value::constant(c))
                }
                r => {
                    let id = sub_ident(&ident, p.as_str(), 0);
                    (p, from_rvalue(r, &table, id))
                }
            })
            .collect()),
        Err(NodeError::Cancelled) => Err(Fail::Cancelled),
        Err(NodeError::Invalid(m)) => Err(Fail::error(path, "invalid_input", m)),
        Err(e) => Err(Fail::error(path, "internal", e.to_string())),
    }
}
