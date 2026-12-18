//! Values on their way into a worker: constants become inline descriptors (model files with their
//! host path, input files with an absolute path), values from another environment are exported and
//! imported, and disk-cache hits are imported into the worker that reads them.

use super::{Fail, JobCtx};
use crate::hold::{Hold, Holder};
use crate::value::{Val, Value, const_type};
use graft_protocol::{ValueDesc, ValueMeta, ValueRepr};
use graft_types::*;
use graft_workers::{EnvId, HostData, WorkerHandle};
use serde_json::json;
use std::{path::Path, sync::Arc};

/// The declared type of an input port, when it has no type variables.
pub(crate) fn port_type(spec: &NodeSpec, port: &PortName) -> Option<Type> {
    spec.inputs
        .iter()
        .find(|p| p.name.base() == port.base())
        .and_then(|p| p.ty.concrete().cloned())
}

fn inline(ty: Type, value: serde_json::Value) -> ValueDesc {
    ValueDesc {
        ty,
        repr: ValueRepr::Inline { value },
        meta: ValueMeta::None,
    }
}

fn constant(job: &JobCtx, c: &ConstValue, ty: Option<Type>, path: &str) -> Result<ValueDesc, Fail> {
    let ty = ty.or_else(|| const_type(c)).unwrap_or(Type::String);
    Ok(match c {
        ConstValue::Seed(s) => inline(Type::Seed, json!(s.value)),
        ConstValue::ModelFile(m) => {
            let what = if m.folder || matches!(ty, Type::ModelDir(_)) {
                "model folder"
            } else {
                "model file"
            };
            let entry = job.rt.models.resolve(m).ok_or_else(|| {
                // A pattern (`*`) an example left open names no file: say which model it wants.
                let message = if m.name.contains('*') {
                    let arch = m
                        .arch
                        .as_ref()
                        .map(|a| format!(", architecture {}", a.as_str()))
                        .unwrap_or_default();
                    format!(
                        "no installed {what} fits (kind {}{arch}): download one in Models",
                        m.kind.as_str()
                    )
                } else {
                    format!("{what} {} is not installed", m.name)
                };
                Fail::error(path, "model_load", message)
            })?;
            let sha = m.sha256.clone().or(entry.sha256.clone());
            let folder = entry.is_folder();
            // Host-translated (long-path safe on Windows); never written into a manifest or graph.
            let body = json!({"path": graft_workers::worker_path(&entry.path), "sha256": sha, "name": m.name, "kind": m.kind, "arch": m.arch.clone().or(entry.detected.arch.clone()), "folder": folder});
            inline(
                if folder {
                    Type::ModelDir(m.kind.clone())
                } else {
                    Type::ModelFile(m.kind.clone())
                },
                body,
            )
        }
        ConstValue::File(f) => {
            let abs = match &job.input_dir {
                Some(dir) => f.resolve_in(dir),
                None => Path::new(&f.path).to_path_buf(),
            };
            let ty = if matches!(ty, Type::File(_)) {
                ty
            } else {
                Type::File(Mime::new("application/octet-stream"))
            };
            inline(
                ty,
                json!({"path": graft_workers::worker_path(&abs), "sha256": f.sha256}),
            )
        }
        ConstValue::List(items) => {
            let elem = match &ty {
                Type::List(e) => Some((**e).clone()),
                _ => None,
            };
            let items = items
                .iter()
                .map(|i| constant(job, i, elem.clone(), path))
                .collect::<Result<Vec<_>, _>>()?;
            ValueDesc {
                ty,
                repr: ValueRepr::List { items },
                meta: ValueMeta::None,
            }
        }
        other => inline(ty, serde_json::to_value(other).unwrap_or_default()),
    })
}

/// Describes `v` for a task on `handle` (the worker of `env`). What has to be imported for it is kept by
/// `imported`, which the task's caller holds until the task ends.
pub(crate) async fn to_desc(
    job: &JobCtx,
    imported: &mut Vec<Arc<Hold>>,
    v: &Value,
    ty: Option<Type>,
    env: &EnvId,
    handle: &WorkerHandle,
    path: &str,
) -> Result<ValueDesc, Fail> {
    let transfer = |e: graft_workers::WorkerError| {
        Fail::error(
            path,
            "internal",
            format!("moving a value into the worker failed: {e}"),
        )
    };
    let keep = |vid| Holder::new(&job.rt, env, handle.worker_id(), Vec::new()).hold(vid);
    match &v.v {
        Val::Const(c) => constant(job, c, ty, path),
        Val::Worker {
            env: from, desc, ..
        } if from == env => Ok((**desc).clone()),
        Val::Worker {
            env: from, desc, ..
        } => match &desc.repr {
            ValueRepr::Resident {
                id,
                worker,
                descriptor: None,
            } => {
                let src = job.rt.live_handle(from).filter(|h| h.worker_id() == worker).ok_or_else(|| {
                    Fail::error(path, "internal", format!("a value from environment {from} is no longer resident (its worker stopped)"))
                })?;
                let (host, mode) = src.export_auto(*id).await.map_err(transfer)?;
                let (vid, _) = handle.import_auto(&host).await.map_err(transfer)?;
                imported.push(keep(vid));
                job.log(
                    "info",
                    path,
                    format!("moved a value from environment {from} to {env} ({mode:?})"),
                );
                Ok(ValueDesc {
                    ty: host.ty.clone(),
                    repr: ValueRepr::Resident {
                        id: vid,
                        worker: handle.worker_id().to_owned(),
                        descriptor: None,
                    },
                    meta: host.meta.clone(),
                })
            }
            _ => Ok((**desc).clone()),
        },
        Val::Host(h) => match &h.data {
            HostData::Plain(repr) => Ok(ValueDesc {
                ty: h.ty.clone(),
                repr: repr.clone(),
                meta: h.meta.clone(),
            }),
            HostData::Bundle(_) => {
                let (vid, mode) = handle.import_auto(h).await.map_err(transfer)?;
                imported.push(keep(vid));
                job.log(
                    "debug",
                    path,
                    format!("imported a disk-cached value ({mode:?})"),
                );
                Ok(ValueDesc {
                    ty: h.ty.clone(),
                    repr: ValueRepr::Resident {
                        id: vid,
                        worker: handle.worker_id().to_owned(),
                        descriptor: None,
                    },
                    meta: h.meta.clone(),
                })
            }
        },
        Val::List(items) => {
            let elem = match &ty {
                Some(Type::List(e)) => Some((**e).clone()),
                _ => None,
            };
            let mut descs = Vec::with_capacity(items.len());
            for i in items {
                descs.push(
                    Box::pin(to_desc(job, imported, i, elem.clone(), env, handle, path)).await?,
                );
            }
            let ty = ty
                .or_else(|| v.ty())
                .unwrap_or(Type::List(Box::new(Type::String)));
            Ok(ValueDesc {
                ty,
                repr: ValueRepr::List { items: descs },
                meta: ValueMeta::None,
            })
        }
    }
}
