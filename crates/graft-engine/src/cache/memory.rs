//! The in-memory cache: node outputs by cache key, bounded by entries and by the bytes they hold, RAM and
//! accelerator memory apart. What is over goes least recently used first; an entry a running job still needs
//! stays. The bytes are the workers' own measurements, and storage that several results share counts once.

use crate::{
    exec::Outs,
    hold::Hold,
    limits::ResultLimits,
    value::{Held, Value},
};
use graft_compile::CacheKey;
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

type Key = [u8; 32];

/// What the cached results hold, or what a removal let go.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    pub entries: usize,
    pub ram: u64,
    pub vram: u64,
}

impl Usage {
    fn minus(self, after: Usage) -> Usage {
        Usage {
            entries: self.entries.saturating_sub(after.entries),
            ram: self.ram.saturating_sub(after.ram),
            vram: self.vram.saturating_sub(after.vram),
        }
    }
}

pub(crate) struct MemoryCache {
    limits: Mutex<ResultLimits>,
    /// The accelerator's size once a worker has reported it (0: not known).
    card: AtomicU64,
    inner: Mutex<Inner>,
}

/// One storage: a worker's (by the number it gave it) or a bundle on the host.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Block {
    Worker(Arc<str>, u64),
    Host(usize),
}

#[derive(Clone, Copy, Debug)]
struct Size {
    bytes: u64,
    vram: bool,
    /// Entries that hold it.
    users: usize,
}

struct Entry {
    outs: Arc<Outs>,
    used: u64,
    blocks: Vec<Block>,
}

#[derive(Default)]
struct Inner {
    map: HashMap<Key, Entry>,
    tick: u64,
    blocks: HashMap<Block, Size>,
    /// How often the entries refer to each hold or host bundle (by address): more references than these
    /// mean that something outside the cache uses it.
    refs: HashMap<usize, usize>,
    /// References of entries taken out by the change under way, which still exist until it is over.
    leaving: HashMap<usize, usize>,
    /// Keys of the nodes of running jobs.
    pinned: HashMap<Key, usize>,
    ram: u64,
    vram: u64,
}

fn address(h: &Held<'_>) -> usize {
    match h {
        Held::Worker(h) => Arc::as_ptr(h) as usize,
        Held::Host(h) => Arc::as_ptr(h) as usize,
    }
}

fn held(outs: &Outs, f: &mut dyn FnMut(Held<'_>)) {
    outs.values().for_each(|v: &Value| v.held(f));
}

/// The storages of some outputs, each once.
fn measure(outs: &Outs) -> HashMap<Block, (u64, bool)> {
    let mut found = HashMap::new();
    held(outs, &mut |h| match &h {
        Held::Worker(hold) => {
            for p in hold.parts() {
                found.insert(
                    Block::Worker(hold.worker.clone(), p.storage),
                    (p.bytes, p.vram),
                );
            }
        }
        Held::Host(host) => {
            let bytes = host.bundle().map_or(0, |b| b.data_len());
            if bytes > 0 {
                found.insert(Block::Host(address(&h)), (bytes, false));
            }
        }
    });
    found
}

impl Inner {
    fn usage(&self) -> Usage {
        Usage {
            entries: self.map.len(),
            ram: self.ram,
            vram: self.vram,
        }
    }

    fn total(&mut self, vram: bool) -> &mut u64 {
        if vram { &mut self.vram } else { &mut self.ram }
    }

    fn count(&mut self, outs: &Outs) -> Vec<Block> {
        let found = measure(outs);
        for (block, &(bytes, vram)) in &found {
            let users = match self.blocks.get(block).copied() {
                Some(old) => {
                    *self.total(old.vram) -= old.bytes;
                    old.users
                }
                None => 0,
            };
            *self.total(vram) += bytes;
            let size = Size {
                bytes,
                vram,
                users: users + 1,
            };
            self.blocks.insert(block.clone(), size);
        }
        found.into_keys().collect()
    }

    fn uncount(&mut self, blocks: &[Block]) {
        for b in blocks {
            let Some(size) = self.blocks.get_mut(b) else {
                continue;
            };
            size.users -= 1;
            if size.users == 0 {
                let size = *size;
                *self.total(size.vram) -= size.bytes;
                self.blocks.remove(b);
            }
        }
    }

    fn insert(&mut self, key: Key, outs: Arc<Outs>) {
        held(&outs, &mut |h| {
            *self.refs.entry(address(&h)).or_default() += 1;
        });
        let blocks = self.count(&outs);
        let used = self.tick;
        self.map.insert(key, Entry { outs, used, blocks });
    }

    fn take(&mut self, key: &Key) -> Option<Arc<Outs>> {
        let e = self.map.remove(key)?;
        self.uncount(&e.blocks);
        held(&e.outs, &mut |h| {
            let at = address(&h);
            if let Some(n) = self.refs.get_mut(&at) {
                *n -= 1;
                if *n == 0 {
                    self.refs.remove(&at);
                }
            }
            *self.leaving.entry(at).or_default() += 1;
        });
        Some(e.outs)
    }

    /// A running job needs the entry: its plan names it, or something outside the cache holds its values.
    fn busy(&self, key: &Key, e: &Entry) -> bool {
        if self.pinned.contains_key(key) || Arc::strong_count(&e.outs) > 1 {
            return true;
        }
        let mut used = false;
        held(&e.outs, &mut |h| {
            let count = match &h {
                Held::Worker(h) => Arc::strong_count(h),
                Held::Host(h) => Arc::strong_count(h),
            };
            let at = address(&h);
            let ours = |m: &HashMap<usize, usize>| m.get(&at).copied().unwrap_or(0);
            used |= count > ours(&self.refs) + ours(&self.leaving);
        });
        used
    }

    fn holds(&self, e: &Entry, vram: bool) -> bool {
        e.blocks
            .iter()
            .any(|b| self.blocks.get(b).is_some_and(|s| s.vram == vram))
    }

    /// Takes out entries no job needs and `helps` accepts, least recently used first, until `done`.
    fn drop_oldest(
        &mut self,
        helps: impl Fn(&Self, &Entry) -> bool,
        done: impl Fn(&Self) -> bool,
        out: &mut Vec<Arc<Outs>>,
    ) {
        if done(self) {
            return;
        }
        let mut order: Vec<(u64, Key)> = self
            .map
            .iter()
            .filter(|(_, e)| helps(self, e))
            .map(|(k, e)| (e.used, *k))
            .collect();
        order.sort_unstable();
        for (_, key) in order {
            if done(self) {
                break;
            }
            if self.map.get(&key).is_some_and(|e| !self.busy(&key, e)) {
                out.extend(self.take(&key));
            }
        }
    }
}

fn at_least_one(limits: ResultLimits) -> ResultLimits {
    ResultLimits {
        entries: limits.entries.max(1),
        ..limits
    }
}

impl MemoryCache {
    pub fn new(limits: ResultLimits) -> Self {
        Self {
            limits: Mutex::new(at_least_one(limits)),
            card: AtomicU64::new(0),
            inner: Mutex::default(),
        }
    }

    pub fn limits(&self) -> ResultLimits {
        *crate::lock(&self.limits)
    }

    /// New bounds, which hold at once.
    pub fn set_limits(&self, limits: ResultLimits) -> Usage {
        *crate::lock(&self.limits) = at_least_one(limits);
        self.enforce()
    }

    /// The accelerator's size, from a worker's report.
    pub fn set_card(&self, total: u64) {
        self.card.store(total, Ordering::Relaxed);
    }

    pub fn vram_limit(&self) -> u64 {
        let card = self.card.load(Ordering::Relaxed);
        self.limits().vram_limit((card > 0).then_some(card))
    }

    pub fn get(&self, key: &CacheKey) -> Option<Arc<Outs>> {
        let mut g = crate::lock(&self.inner);
        g.tick += 1;
        let tick = g.tick;
        g.map.get_mut(&key.0).map(|e| {
            e.used = tick;
            e.outs.clone()
        })
    }

    /// Stores outputs and drops what is over the limits now.
    pub fn put(&self, key: &CacheKey, outs: Arc<Outs>) {
        let old = {
            let mut g = crate::lock(&self.inner);
            g.tick += 1;
            let old = g.take(&key.0);
            g.insert(key.0, outs);
            old
        };
        drop(old);
        self.enforce();
    }

    pub fn remove(&self, key: &CacheKey) {
        let old = crate::lock(&self.inner).take(&key.0);
        drop(old);
    }

    pub fn usage(&self) -> Usage {
        crate::lock(&self.inner).usage()
    }

    /// Every entry, with whether a running job needs it.
    pub fn visit(&self, f: &mut dyn FnMut(bool, &Outs)) {
        let g = crate::lock(&self.inner);
        for (key, e) in &g.map {
            f(g.busy(key, e), &e.outs);
        }
    }

    fn change(&self, f: impl FnOnce(&mut Inner, &mut Vec<Arc<Outs>>)) -> Usage {
        let mut out = Vec::new();
        let mut g = crate::lock(&self.inner);
        g.leaving.clear();
        let before = g.usage();
        f(&mut g, &mut out);
        let after = g.usage();
        drop(g);
        let mut host = false;
        for outs in &out {
            held(outs, &mut |h| host |= matches!(h, Held::Host(_)));
        }
        drop(out); // outside the lock: this is where values are let go
        if host {
            graft_workers::host::give_back();
        }
        before.minus(after)
    }

    /// Back within the limits, as far as running jobs allow.
    pub fn enforce(&self) -> Usage {
        let (l, vram) = (self.limits(), self.vram_limit());
        self.change(|g, out| {
            g.drop_oldest(|_, _| true, |g| g.map.len() <= l.entries, out);
            g.drop_oldest(|g, e| g.holds(e, false), |g| g.ram <= l.ram, out);
            g.drop_oldest(|g, e| g.holds(e, true), |g| g.vram <= vram, out);
        })
    }

    /// Lets go of the oldest results that hold RAM until `bytes` of it are free.
    pub fn relieve(&self, bytes: u64) -> Usage {
        self.change(|g, out| {
            let goal = g.ram.saturating_sub(bytes);
            g.drop_oldest(|g, e| g.holds(e, false), |g| g.ram <= goal, out);
        })
    }

    /// Drops every result no running job needs.
    pub fn clear(&self) -> Usage {
        self.change(|g, out| g.drop_oldest(|_, _| true, |_| false, out))
    }

    /// Drops the entries `dead` accepts (their worker stopped).
    pub fn forget(&self, dead: impl Fn(&Outs) -> bool) -> Usage {
        self.change(|g, out| {
            let keys: Vec<Key> = g
                .map
                .iter()
                .filter(|(_, e)| dead(&e.outs))
                .map(|(k, _)| *k)
                .collect();
            out.extend(keys.iter().filter_map(|k| g.take(k)));
        })
    }

    /// A node changed what one of its inputs holds: counts the entries with that value again.
    pub fn resized(&self, hold: &Arc<Hold>) {
        let at = Arc::as_ptr(hold) as usize;
        let mut g = crate::lock(&self.inner);
        let keys: Vec<Key> = g
            .map
            .iter()
            .filter(|(_, e)| {
                let mut has = false;
                held(&e.outs, &mut |h| has |= address(&h) == at);
                has
            })
            .map(|(k, _)| *k)
            .collect();
        for key in keys {
            let Some(mut e) = g.map.remove(&key) else {
                continue;
            };
            let blocks = g.count(&e.outs);
            g.uncount(&e.blocks);
            e.blocks = blocks;
            g.map.insert(key, e);
        }
    }

    /// Keeps the entries of these keys (present now or stored later) until the pin is dropped, and marks the
    /// present ones used: the steps before a cached one are never read, yet they belong to the same work.
    pub fn pin(self: &Arc<Self>, keys: Vec<CacheKey>) -> Pins {
        let mut g = crate::lock(&self.inner);
        for k in &keys {
            *g.pinned.entry(k.0).or_default() += 1;
            g.tick += 1;
            let tick = g.tick;
            if let Some(e) = g.map.get_mut(&k.0) {
                e.used = tick;
            }
        }
        Pins {
            cache: self.clone(),
            keys,
        }
    }
}

/// See [`MemoryCache::pin`]. Dropping it brings the cache back within its limits.
pub(crate) struct Pins {
    cache: Arc<MemoryCache>,
    keys: Vec<CacheKey>,
}

impl Drop for Pins {
    fn drop(&mut self) {
        {
            let mut g = crate::lock(&self.cache.inner);
            for k in &self.keys {
                if let Some(n) = g.pinned.get_mut(&k.0) {
                    *n -= 1;
                    if *n == 0 {
                        g.pinned.remove(&k.0);
                    }
                }
            }
        }
        self.cache.enforce();
    }
}

#[cfg(test)]
#[path = "memory_tests.rs"]
mod tests;
