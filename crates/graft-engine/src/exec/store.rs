//! Cache lookups and stores for one node. A memory hit is used only while every worker value in it is
//! still readable (resident in the live worker, or rebuildable from its descriptor); `cache: disk`
//! nodes also go to the disk cache, their tensors exported to the host and written bit-exact.

use super::{JobCtx, Outs};
use crate::{
    cache::Item,
    value::{Val, Value},
};
use graft_compile::{CacheKey, PlanNode};
use graft_protocol::ValueRepr;
use graft_types::CachePolicy;
use std::sync::Arc;

pub(crate) fn lookup(job: &JobCtx, key: &CacheKey, disk: bool, path: &str) -> Option<Arc<Outs>> {
    let rt = &job.rt;
    // No file goes between the look and the job's use of it: from here on its key is one a running job needs.
    let _files = rt.storage.gate.read().unwrap_or_else(|e| e.into_inner());
    if let Some(hit) = rt.memory.get(key) {
        if rt.readable(&hit) {
            return Some(hit);
        }
        rt.memory.remove(key);
        job.log(
            "debug",
            path,
            "memory cache entry dropped: its worker values or files are gone",
        );
    }
    if disk
        && let Some(outs) = rt
            .disk
            .load(key)
            .filter(|o| o.values().all(|v| v.files_present()))
    {
        job.log(
            "info",
            path,
            format!("disk cache hit {}", crate::short(key)),
        );
        let outs = Arc::new(outs);
        rt.restore_warnings(key);
        rt.remember(key, outs.clone());
        return Some(outs);
    }
    None
}

pub(crate) fn save(job: &Arc<JobCtx>, key: CacheKey, n: &PlanNode, outs: Arc<Outs>, path: &str) {
    job.rt.remember(&key, outs.clone());
    if n.spec.cache != CachePolicy::Disk || job.rt.disk.load(&key).is_some() {
        return;
    }
    let (j, path) = (job.clone(), path.to_owned());
    let task = tokio::spawn(async move {
        let job = j;
        let mut ports = Vec::new();
        for (port, v) in outs.iter() {
            match prepare(&job, v).await {
                Ok(item) => ports.push((port.clone(), item, v.id)),
                Err(e) => {
                    job.log("warning", &path, format!("not disk-cached: {e}"));
                    return;
                }
            }
        }
        let disk = job.rt.clone();
        let said = crate::lock(&disk.warned)
            .get(&key)
            .cloned()
            .unwrap_or_default();
        let stored = tokio::task::spawn_blocking(move || disk.store(&key, ports, said)).await;
        match stored {
            Ok(Ok(0)) => job.log(
                "debug",
                &path,
                "not disk-cached: the cache may not be that large",
            ),
            Ok(Ok(bytes)) => job.log(
                "info",
                &path,
                format!("disk cache stored {} ({bytes} bytes)", crate::short(&key)),
            ),
            Ok(Err(e)) => job.log("warning", &path, format!("disk cache write failed: {e}")),
            Err(e) => job.log("warning", &path, format!("disk cache write failed: {e}")),
        }
    });
    job.track(task);
}

/// A value as the disk cache stores it: worker tensors are exported (shm, then chunked, then file).
fn prepare<'a>(
    job: &'a JobCtx,
    v: &'a Value,
) -> futures::future::BoxFuture<'a, Result<Item, String>> {
    Box::pin(async move {
        Ok(match &v.v {
            Val::Const(c) => Item::Const(c.clone()),
            Val::Host(h) => Item::Bundle(h.clone()),
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for i in items {
                    out.push((prepare(job, i).await?, i.id));
                }
                Item::List(out)
            }
            Val::Worker { env, desc, .. } => match &desc.repr {
                ValueRepr::Resident {
                    id,
                    worker,
                    descriptor: None,
                } => {
                    let h = job
                        .rt
                        .live_handle(env)
                        .filter(|h| h.worker_id() == worker)
                        .ok_or("its worker stopped")?;
                    let (host, mode) = h.export_auto(*id).await.map_err(|e| e.to_string())?;
                    job.log(
                        "debug",
                        "cache",
                        format!("exported a value for the disk cache ({mode:?})"),
                    );
                    Item::Bundle(Arc::new(host))
                }
                _ => Item::Desc(env.clone(), (**desc).clone()),
            },
        })
    })
}
