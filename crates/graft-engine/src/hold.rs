//! Who still needs a worker's value. Every resident value the engine knows carries a [`Hold`]: the running
//! job's inputs and outputs and the result cache share it, and when the last of them lets go the value is
//! released in its worker. So a value of a cancelled or failed job goes as soon as nothing reads it, and one
//! that two results share stays until both are gone.

use crate::runtime::Inner;
use graft_protocol::{MemPart, ValueId, ValueSize};
use graft_workers::EnvId;
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, Weak},
};
use tokio::sync::mpsc;

/// A value to release: environment, worker, value.
pub(crate) type Gone = (EnvId, Arc<str>, ValueId);

pub(crate) struct Hold {
    pub env: EnvId,
    pub worker: Arc<str>,
    pub id: ValueId,
    /// The memory it holds, as its worker measured it (nothing for a model handle).
    parts: Mutex<Vec<MemPart>>,
    /// Temporary files its worker still reads from it (a clip that stays in its file).
    files: Mutex<Vec<String>>,
    gone: mpsc::UnboundedSender<Gone>,
}

impl std::fmt::Debug for Hold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Hold({} of {})", self.id, self.worker)
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        // The runtime may be gone already, and its workers with it.
        let _ = self
            .gone
            .send((self.env.clone(), self.worker.clone(), self.id));
    }
}

impl Hold {
    pub fn parts(&self) -> Vec<MemPart> {
        crate::lock(&self.parts).clone()
    }

    pub fn files(&self) -> Vec<String> {
        crate::lock(&self.files).clone()
    }

    /// Its worker measured it again.
    pub fn measured(&self, size: &ValueSize) {
        *crate::lock(&self.parts) = size.parts.clone();
        *crate::lock(&self.files) = size.files.clone();
    }
}

/// Makes the holds of one worker's values, with the sizes the worker reported beside them.
pub(crate) struct Holder {
    pub env: EnvId,
    pub worker: Arc<str>,
    pub sizes: HashMap<ValueId, ValueSize>,
    pub gone: mpsc::UnboundedSender<Gone>,
}

impl Holder {
    pub fn new(inner: &Inner, env: &EnvId, worker: &str, sizes: Vec<ValueSize>) -> Self {
        Self {
            env: env.clone(),
            worker: worker.into(),
            sizes: sizes.into_iter().map(|s| (s.id, s)).collect(),
            gone: inner.gone.clone(),
        }
    }

    pub fn hold(&self, id: ValueId) -> Arc<Hold> {
        let hold = Hold {
            env: self.env.clone(),
            worker: self.worker.clone(),
            id,
            parts: Mutex::default(),
            files: Mutex::default(),
            gone: self.gone.clone(),
        };
        if let Some(size) = self.sizes.get(&id) {
            hold.measured(size);
        }
        Arc::new(hold)
    }
}

/// Releases what nothing holds any more, as many values per message as have gathered.
pub(crate) async fn release(inner: Weak<Inner>, mut gone: mpsc::UnboundedReceiver<Gone>) {
    while let Some(first) = gone.recv().await {
        let mut by_worker: BTreeMap<(EnvId, Arc<str>), Vec<ValueId>> = BTreeMap::new();
        let mut next = Some(first);
        while let Some((env, worker, id)) = next {
            by_worker.entry((env, worker)).or_default().push(id);
            next = gone.try_recv().ok();
        }
        let Some(inner) = inner.upgrade() else { break };
        for ((env, worker), ids) in by_worker {
            // A worker that stopped took its values with it.
            let Some(h) = inner.pool.live(&env).filter(|h| h.worker_id() == &*worker) else {
                continue;
            };
            inner.log(
                "debug",
                "release",
                format!("released {} value(s) in env {env}", ids.len()),
            );
            h.release(ids).await;
        }
    }
}
