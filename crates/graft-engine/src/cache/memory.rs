//! The in-memory cache: node outputs by cache key, least recently used evicted first. Evicted
//! worker-resident values are handed back so the runtime can release them in their worker.

use crate::exec::Outs;
use graft_compile::CacheKey;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

pub(crate) struct MemoryCache {
    capacity: usize,
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    map: HashMap<[u8; 32], (Arc<Outs>, u64)>,
    tick: u64,
}

impl MemoryCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            inner: Mutex::default(),
        }
    }

    pub fn get(&self, key: &CacheKey) -> Option<Arc<Outs>> {
        let mut g = crate::lock(&self.inner);
        g.tick += 1;
        let tick = g.tick;
        g.map.get_mut(&key.0).map(|(outs, used)| {
            *used = tick;
            outs.clone()
        })
    }

    /// Stores outputs; returns the entries evicted to stay within capacity.
    pub fn put(&self, key: &CacheKey, outs: Arc<Outs>) -> Vec<Arc<Outs>> {
        let mut g = crate::lock(&self.inner);
        g.tick += 1;
        let tick = g.tick;
        let mut evicted: Vec<Arc<Outs>> = g
            .map
            .insert(key.0, (outs, tick))
            .map(|(o, _)| o)
            .into_iter()
            .collect();
        while g.map.len() > self.capacity {
            let Some(oldest) = g.map.iter().min_by_key(|(_, (_, t))| *t).map(|(k, _)| *k) else {
                break;
            };
            if let Some((o, _)) = g.map.remove(&oldest) {
                evicted.push(o);
            }
        }
        evicted
    }

    pub fn remove(&self, key: &CacheKey) -> Option<Arc<Outs>> {
        crate::lock(&self.inner).map.remove(&key.0).map(|(o, _)| o)
    }

    pub fn len(&self) -> usize {
        crate::lock(&self.inner).map.len()
    }
}
